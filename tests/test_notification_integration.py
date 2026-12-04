"""Integration tests: real Mosquitto with mutual TLS on a temporary port.

Skipped cleanly when paho-mqtt, openssl or a broker backend (docker image
eclipse-mosquitto:2, or a usable mosquitto binary) is missing.
Certificates are generated per test session under ~/.triage-guard/test-runs/
(outside the repo; docker must be able to mount the path) and deleted afterwards.

Run: <venv>/bin/python -m pytest -q tests/test_notification_integration.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTIF = os.path.join(ROOT, "experimental", "notification")
sys.path.insert(0, NOTIF)
sys.path.insert(0, ROOT)

mqtt = pytest.importorskip("paho.mqtt.client", reason="paho-mqtt not installed")

from alert import ALLOWED_KEYS, build_alert, encode  # noqa: E402
from broker import Broker, CuttableProxy, backend_available, free_port  # noqa: E402
from config import TLSFiles  # noqa: E402
from dashboard import Dashboard  # noqa: E402
from notifier import Notifier  # noqa: E402
from src.triage_guard_cr01 import all_cases, decide  # noqa: E402

pytestmark = pytest.mark.skipif(not (shutil.which("openssl") and backend_available()),
                                reason="needs openssl and docker eclipse-mosquitto:2 or mosquitto")

DECISION = decide({o.case_id: o for o in all_cases()}["C1"])


def wait_for(pred, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


@pytest.fixture(scope="module")
def env():
    base = os.path.expanduser("~/.triage-guard/test-runs")
    os.makedirs(base, exist_ok=True)
    d = tempfile.mkdtemp(prefix="notif-", dir=base)
    certs, state = os.path.join(d, "certs"), os.path.join(d, "state")
    os.makedirs(state)
    subprocess.run([os.path.join(NOTIF, "make_certs.sh")], check=True, capture_output=True,
                   env=dict(os.environ, TRIAGE_CERT_DIR=certs))
    port = free_port()
    broker = Broker(port=port, certs=certs, out_dir=state).start()
    dash = Dashboard(TLSFiles.for_client("dashboard", certs), "localhost", port).start()
    assert wait_for(lambda: dash.connected, 10), dash.last_error
    yield {"dir": d, "certs": certs, "state": state, "port": port, "broker": broker, "dash": dash}
    dash.stop()
    broker.stop()
    shutil.rmtree(d, ignore_errors=True)


def make_notifier(env, name, tls=None, port=None):
    return Notifier("ego-01", os.path.join(env["state"], f"{name}.sqlite"),
                    tls or TLSFiles.for_client("vehicle", env["certs"]), "localhost", port or env["port"],
                    log_path=os.path.join(env["state"], f"{name}.jsonl"),
                    ack_timeout_s=0.5, reconnect_min_s=0.2, reconnect_max_s=0.5).start()


def test_alert_delivered_acked_and_minimal(env):
    n = make_notifier(env, "e2e")
    try:
        eid = n.notify(DECISION, (36.8, 10.18), 1234)
        assert n.wait_acked(eid, 15), n.status(eid)
        rows = [r for r in env["dash"].book.rows() if r["event_id"] == eid]
        assert len(rows) == 1 and set(rows[0]["alert"]) == ALLOWED_KEYS
        assert rows[0]["topic"] == "triage/alerts/ego-01"
        stages = [json.loads(l)["stage"] for l in open(n.timing.path)]
        assert {"request", "published", "ack_received"} <= set(stages)
    finally:
        n.stop()


def test_broker_outage_then_delivery(env):
    n = make_notifier(env, "outage")
    b = env["broker"]
    try:
        assert wait_for(lambda: n.link_state == "connected", 10)
        b.stop()
        eid = n.notify(DECISION, None, 1)
        time.sleep(1.5)
        st = n.status(eid)
        assert not st["delivered"] and "broker_unreachable" in (st["last_error"] or "")
        b.start()
        assert wait_for(lambda: env["dash"].connected, 15)
        assert n.wait_acked(eid, 20), n.status(eid)
    finally:
        if not b.running:
            b.start()
        n.stop()


def test_queue_survives_process_restart(env):
    path_tls = TLSFiles.for_client("vehicle", env["certs"])
    n1 = Notifier("ego-01", os.path.join(env["state"], "restart.sqlite"), path_tls, "localhost",
                  free_port())  # nothing listens there: stays queued
    n1.start()
    eid = n1.notify(DECISION, None, 1)
    time.sleep(0.5)
    n1.stop()
    n2 = make_notifier(env, "restart")
    try:
        assert n2.wait_acked(eid, 15), n2.status(eid)
    finally:
        n2.stop()


def test_wrong_ca_is_refused_and_stays_queued(env):
    c = env["certs"]
    bad = TLSFiles(os.path.join(c, "rogue-ca.crt"), os.path.join(c, "vehicle.crt"), os.path.join(c, "vehicle.key"))
    n = make_notifier(env, "wrongca", bad)
    try:
        eid = n.notify(DECISION, None, 1)
        assert wait_for(lambda: "tls_refused" in (n.status(eid)["last_error"] or ""), 5)
        time.sleep(0.5)
        st = n.status(eid)
        assert st["state"] == "queued" and st["attempts"] == 0 and not st["delivered"]
    finally:
        n.stop()


def test_rogue_client_certificate_is_refused(env):
    c = env["certs"]
    bad = TLSFiles(os.path.join(c, "ca.crt"), os.path.join(c, "rogue-client.crt"), os.path.join(c, "rogue-client.key"))
    n = make_notifier(env, "rogue", bad)
    try:
        eid = n.notify(DECISION, None, 1)
        time.sleep(2)
        st = n.status(eid)
        assert not st["delivered"] and st["attempts"] == 0 and st["last_error"]
        assert eid not in {r["event_id"] for r in env["dash"].book.rows()}
    finally:
        n.stop()


def test_plaintext_client_is_refused(env):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="plain")
    got = {}
    c.on_connect = lambda cl, u, f, rc, p: got.setdefault("rc", rc)
    try:
        c.connect("localhost", env["port"], 5)
        for _ in range(30):
            if c.loop(0.1) != mqtt.MQTT_ERR_SUCCESS:
                break
    except OSError:
        pass
    assert "rc" not in got or got["rc"].is_failure


def test_network_cut_then_delivery(env):
    proxy = CuttableProxy(free_port(), env["port"]).start()
    n = make_notifier(env, "netcut", port=proxy.listen_port)
    try:
        assert wait_for(lambda: n.link_state == "connected", 10)
        proxy.cut()
        eid = n.notify(DECISION, None, 1)
        time.sleep(1.5)
        assert not n.status(eid)["delivered"]
        proxy.restore()
        assert n.wait_acked(eid, 20), n.status(eid)
    finally:
        n.stop()
        proxy.stop()


def test_duplicate_publish_shown_once(env):
    c = env["certs"]
    import ssl
    ctx = ssl.create_default_context(cafile=os.path.join(c, "ca.crt"))
    ctx.load_cert_chain(os.path.join(c, "vehicle.crt"), os.path.join(c, "vehicle.key"))
    cl = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="dup-test")
    cl.tls_set_context(ctx)
    cl.connect("localhost", env["port"], 10)
    cl.loop_start()
    try:
        p = encode(build_alert(DECISION, None, 1, "ego-01", "dup-event-1"))
        for _ in range(3):
            cl.publish("triage/alerts/ego-01", p, qos=1).wait_for_publish(5)
        book = env["dash"].book
        assert wait_for(lambda: any(r["event_id"] == "dup-event-1" and r["copies"] == 3 for r in book.rows()), 5)
        assert [r["event_id"] for r in book.rows()].count("dup-event-1") == 1
    finally:
        cl.disconnect()
        cl.loop_stop()


def test_acl_blocks_dashboard_from_faking_alerts(env):
    c = env["certs"]
    import ssl
    ctx = ssl.create_default_context(cafile=os.path.join(c, "ca.crt"))
    ctx.load_cert_chain(os.path.join(c, "dashboard.crt"), os.path.join(c, "dashboard.key"))
    cl = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="acl-test")
    cl.tls_set_context(ctx)
    cl.connect("localhost", env["port"], 10)
    cl.loop_start()
    try:
        p = encode(build_alert(DECISION, None, 1, "ego-01", "acl-fake-1"))
        cl.publish("triage/alerts/ego-01", p, qos=1).wait_for_publish(5)
        time.sleep(1)
        assert "acl-fake-1" not in {r["event_id"] for r in env["dash"].book.rows()}
    finally:
        cl.disconnect()
        cl.loop_stop()
