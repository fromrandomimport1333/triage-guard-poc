"""Unit tests for the emergency notification module. No broker and no paho-mqtt needed.

They check the privacy allowlist, the only-when-eligible rule, idempotent event ids,
the on-disk queue across a restart, the backoff schedule and duplicate suppression.
They say nothing about delivery over a real network (see test_notification_integration.py).
"""
import json
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTIF = os.path.join(ROOT, "experimental", "notification")
sys.path.insert(0, NOTIF)
sys.path.insert(0, ROOT)

from alert import (ALLOWED_KEYS, Position, StaticPositionProvider, build_alert, encode,  # noqa: E402
                   should_notify, validate_alert)
from config import ensure_outside_repo  # noqa: E402
from dashboard import AlertBook, Dashboard  # noqa: E402
from notifier import Notifier, classify_error  # noqa: E402
from store import AlertStore, backoff_delay  # noqa: E402
from timing import latencies  # noqa: E402
from config import TLSFiles  # noqa: E402
from src.triage_guard_cr01 import all_cases, decide  # noqa: E402

CASES = {o.case_id: o for o in all_cases()}


def dec(case_id):
    return decide(CASES[case_id])


@pytest.fixture
def notifier(tmp_path):
    n = Notifier("ego-01", str(tmp_path / "q.sqlite"), TLSFiles("unused-ca.crt"),
                 log_path=str(tmp_path / "t.jsonl"))
    yield n
    n.stop()


# ------------------------------------------------------------------ payload / privacy
def test_payload_has_only_allowlisted_fields_for_every_eligible_case():
    n = 0
    for cid, o in CASES.items():
        d = decide(o)
        if not should_notify(d)[0]:
            continue
        p = build_alert(d, (36.8, 10.18), o.time_ms, "ego-01", f"id-{n}")
        assert set(p) == ALLOWED_KEYS
        assert p["event_label"] == d.medical and p["capacity_state"] == d.capacity
        text = encode(p).decode().lower()
        for word in ("ecg", "video", "audio", "score", "quality", "rationale", "wav"):
            assert word not in text, (cid, word)
        n += 1
    assert n >= 15


def test_extra_attributes_on_decision_never_leak():
    d = SimpleNamespace(medical="cardiac_rhythm", capacity="corroborated_unresponsive",
                        contact_submission_eligible=True, ems_submission_eligible=False,
                        raw_ecg=[0.7316458, -0.2948113], video_frame=b"\xff\xd8", audio=b"RIFF", rationale="x",
                        notification_status="simulation_eligible_no_transmission_or_ack")
    p = build_alert(d, (0.0, 0.0), 1, "ego-01", "e1")
    assert set(p) == ALLOWED_KEYS and p["recipients"] == ["trusted_contact"]
    # distinctive sentinels: a short value like "0.1" can occur inside the timestamp by chance
    text = encode(p).decode()
    assert b"RIFF" not in encode(p) and "7316458" not in text and "2948113" not in text


def test_unknown_label_is_not_passed_through():
    d = SimpleNamespace(medical="ventricular_tachycardia_hr_212", capacity="corroborated_unresponsive",
                        contact_submission_eligible=True, ems_submission_eligible=True)
    assert build_alert(d, None, 1, "v", "e")["event_label"] == "unknown"


@pytest.mark.parametrize("bad", [{"ecg_raw": [1, 2]}, {"audio": "x"}, {"video_url": "x"}])
def test_validator_rejects_forbidden_or_extra_fields(bad):
    p = build_alert(dec("C1"), (1.0, 2.0), 1, "v", "e")
    p.update(bad)
    with pytest.raises(ValueError):
        validate_alert(p)


def test_validator_rejects_nested_forbidden_field():
    p = build_alert(dec("C1"), (1.0, 2.0), 1, "v", "e")
    p["position"] = {"kind": "geo", "lat": 1, "lon": 2, "ecg": [1]}
    with pytest.raises(ValueError):
        validate_alert(p)


def test_position_forms():
    assert Position.from_value((36.8, 10.2)).to_payload()["kind"] == "geo"
    xy = Position.from_value((-412.5, 233.0)).to_payload()  # out of lat/lon range -> CARLA map metres
    assert xy == {"kind": "xy", "ref": "carla_map", "x": -412.5, "y": 233.0}
    assert Position.from_value({"x": 1, "y": 2}).kind == "xy"
    assert Position.from_value({"lat": 1, "lon": 2}).kind == "geo"
    assert StaticPositionProvider((1.0, 2.0)).current_position() == Position("geo", 1.0, 2.0)
    with pytest.raises(ValueError):
        Position.from_value("nowhere")


# ------------------------------------------------------------------ only when eligible
@pytest.mark.parametrize("cid", ["N1", "S3", "S6", "X3_CAPACITY_STALE", "X4_NO_NETWORK", "X8_HMI_UNVERIFIED"])
def test_not_eligible_does_nothing_and_says_why(notifier, cid):
    assert notifier.notify(dec(cid), (1.0, 2.0), 1) is None
    assert notifier.last_reason.startswith("not_eligible:")
    assert notifier.store.all() == []


def test_recipients_follow_consent_and_authorization():
    assert build_alert(dec("X5_NO_CONTACT_CONSENT"), None, 1, "v", "e")["recipients"] == ["ems"]
    assert build_alert(dec("X6_NO_EMS_AUTHORIZATION"), None, 1, "v", "e")["recipients"] == ["trusted_contact"]
    with pytest.raises(ValueError):
        build_alert(dec("N1"), None, 1, "v", "e")
    assert should_notify(None) == (False, "no_decision")


# ------------------------------------------------------------------ idempotence
def test_same_event_same_id_not_resent(notifier):
    ids = {notifier.notify(dec("C1"), (1.0, 2.0), 1000 + i) for i in range(10)}
    assert len(ids) == 1 and len(notifier.store.all()) == 1
    assert notifier.last_reason == "duplicate_request_same_event"


def test_event_key_controls_identity(notifier):
    a = notifier.notify(dec("C1"), None, 1, event_key="k1")
    assert notifier.notify(dec("C1"), None, 2, event_key="k1") == a
    assert notifier.notify(dec("C1"), None, 3, event_key="k2") != a


def test_new_event_after_driver_responds(notifier):
    a = notifier.notify(dec("C1"), None, 1)
    assert notifier.notify(dec("X3_CAPACITY_STALE"), None, 2) is None   # flapping evidence keeps the event
    assert notifier.notify(dec("C1"), None, 3) == a
    assert notifier.notify(dec("N1"), None, 4) is None                  # driver answered: event closed
    b = notifier.notify(dec("C1"), None, 5)
    assert b != a and len(notifier.store.all()) == 2


def test_event_ids_are_uuid4(notifier):
    import uuid
    eid = notifier.notify(dec("C1"), None, 1)
    assert uuid.UUID(eid).version == 4


# ------------------------------------------------------------------ store-and-forward
def test_queue_survives_restart(tmp_path):
    path = str(tmp_path / "q.sqlite")
    n1 = Notifier("ego-01", path, TLSFiles("ca"))
    eid = n1.notify(dec("C1"), (1.0, 2.0), 1)
    n1.stop()                                    # process ends before any broker was reached
    n2 = Notifier("ego-01", path, TLSFiles("ca"))
    pending = n2.store.pending()
    assert [e.event_id for e in pending] == [eid] and pending[0].state == "queued"
    assert pending[0].payload["event_id"] == eid
    assert n2.notify(dec("C1"), (1.0, 2.0), 9) == eid   # still the same open event after restart
    n2.stop()


def test_backoff_schedule():
    assert [backoff_delay(i, 2.0, 2.0, 60.0) for i in range(0, 8)] == [0, 2, 4, 8, 16, 32, 60, 60]


def test_store_retry_timing_and_ack(tmp_path):
    s = AlertStore(str(tmp_path / "s.sqlite"))
    eid, created = s.get_or_create("k", "v", lambda e: {"event_id": e}, now=100.0)
    assert created and [e.event_id for e in s.due(100.0)] == [eid]
    assert s.mark_published(eid, 100.0, ack_timeout_s=2.0) == 1
    assert s.due(101.9) == [] and len(s.due(102.0)) == 1          # retry after 2 s
    assert s.mark_published(eid, 102.0, ack_timeout_s=2.0) == 2
    assert s.due(105.9) == [] and len(s.due(106.0)) == 1          # then after 4 s
    s.make_all_due(103.0)
    assert len(s.due(103.0)) == 1                                  # reconnect flushes at once
    s.mark_error("tls_refused: x")
    assert s.get(eid).last_error == "tls_refused: x"
    assert s.mark_acked(eid) is True and s.mark_acked(eid) is False
    assert s.due(10_000.0) == [] and s.pending() == []
    s.close()


def test_ack_message_marks_delivered_once(notifier):
    eid = notifier.notify(dec("C1"), None, 1)
    msg = SimpleNamespace(topic="triage/acks/ego-01", payload=json.dumps({"event_id": eid}).encode())
    notifier._on_message(None, None, msg)
    notifier._on_message(None, None, msg)
    notifier._on_message(None, None, SimpleNamespace(topic="t", payload=b"not json"))
    st = notifier.status(eid)
    assert st["state"] == "acked" and st["delivered"] is True
    stages = [json.loads(l)["stage"] for l in open(notifier.timing.path)]
    assert stages.count("ack_received") == 1 and stages[:2] == ["request", "queued"]


# ------------------------------------------------------------------ dashboard duplicates
class FakeClient:
    def __init__(self):
        self.sent = []

    def publish(self, topic, payload, qos=0):
        self.sent.append((topic, json.loads(payload), qos))


def test_dashboard_shows_duplicate_once_but_acks_each_copy():
    d = Dashboard(TLSFiles("ca"), "localhost", 1)
    p = build_alert(dec("C1"), (1.0, 2.0), 1, "ego-01", "e-1")
    c = FakeClient()
    for _ in range(3):
        d._on_message(c, None, SimpleNamespace(topic="triage/alerts/ego-01", payload=encode(p)))
    rows = d.book.rows()
    assert len(rows) == 1 and rows[0]["copies"] == 3 and rows[0]["acks_sent"] == 3
    assert all(t == "triage/acks/ego-01" and m["event_id"] == "e-1" and q == 1 for t, m, q in c.sent)


def test_dashboard_rejects_alert_with_forbidden_data_and_wrong_vehicle():
    d = Dashboard(TLSFiles("ca"), "localhost", 1)
    c = FakeClient()
    p = build_alert(dec("C1"), None, 1, "ego-01", "e-2")
    bad = dict(p, raw_ecg=[1, 2, 3])
    d._on_message(c, None, SimpleNamespace(topic="triage/alerts/ego-01", payload=json.dumps(bad).encode()))
    d._on_message(c, None, SimpleNamespace(topic="triage/alerts/other", payload=encode(p)))
    assert d.book.rows() == [] and d.book.rejected == 2 and c.sent == []


def test_alert_book_versions():
    b = AlertBook()
    v0 = b.version
    b.add({"event_id": "x"})
    assert b.wait_change(v0, 0.01) > v0


# ------------------------------------------------------------------ timing, errors, config
def test_latency_from_log_records():
    recs = [{"stage": "request", "event_id": "e", "mono_ns": 0},
            {"stage": "published", "event_id": "e", "mono_ns": 2_000_000},
            {"stage": "published", "event_id": "e", "mono_ns": 10_000_000},
            {"stage": "ack_received", "event_id": "e", "mono_ns": 11_000_000}]
    r = latencies(recs)[0]
    assert r["request_to_published_ms"] == 2.0 and r["published_to_ack_ms"] == 1.0
    assert r["request_to_ack_ms"] == 11.0 and r["attempts"] == 2


def test_error_classification():
    import ssl
    assert classify_error(ConnectionRefusedError()).startswith("broker_unreachable")
    e = ssl.SSLCertVerificationError("x")
    e.verify_message = "self-signed certificate in certificate chain"
    assert classify_error(e).startswith("tls_refused: server certificate not trusted")
    assert classify_error(ssl.SSLEOFError()).startswith("link_down")


def test_keys_stay_outside_repo_and_are_gitignored():
    with pytest.raises(SystemExit):
        ensure_outside_repo(os.path.join(NOTIF, "certs"))
    ensure_outside_repo(os.path.expanduser("~/.triage-guard/certs"))
    ignore = open(os.path.join(NOTIF, ".gitignore")).read().split()
    assert "*.key" in ignore and "*.pem" in ignore
    for dirpath, _, files in os.walk(NOTIF):
        assert not [f for f in files if f.endswith((".key", ".pem"))], dirpath


def test_broker_config_is_tls_only():
    lines = [l.split() for l in open(os.path.join(NOTIF, "mosquitto.conf")) if l.strip() and not l.lstrip().startswith("#")]
    listeners = [l for l in lines if l[0] == "listener"]
    assert listeners == [["listener", "@PORT@", "127.0.0.1"]]
    opts = {l[0]: l[1:] for l in lines}
    assert opts["allow_anonymous"] == ["false"] and opts["require_certificate"] == ["true"]
    assert {"cafile", "certfile", "keyfile"} <= set(opts)
