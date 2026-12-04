"""Emergency notifier: gate decision -> one MQTT alert over TLS, retried until acked.

Usage (gate side, once per event):
    n = Notifier.from_env()          # or Notifier(vehicle_id=..., store_path=..., tls=...)
    n.start()
    event_id = n.notify(decision, position=(lat, lon), at_ms=now_ms)   # None + n.last_reason if not eligible
    n.status(event_id)               # {'state': 'acked' | 'published' | 'queued', 'delivered': bool, ...}

Idempotent: while one event is open, more calls return the same event_id and
send nothing new. The event closes when the driver is responsive again or when
the caller calls close_event(). An explicit event_key also works (same key ->
same event_id, even after a restart, because the mapping is in the SQLite store).

One worker thread owns the MQTT client: connect (TLS), publish due events at
QoS 1, read acks, reconnect with backoff. notify() only writes to the store, so
it never blocks on the network.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import ssl
import threading
import time
import uuid
from typing import Any

from alert import (ACK_TOPIC, ALERT_TOPIC, Position, StaticPositionProvider, build_alert, encode,
                   should_notify)
from config import TLSFiles, mqtt_host, mqtt_port, state_dir, vehicle_id as env_vehicle_id
from store import DEFAULT_ACK_TIMEOUT_S, DEFAULT_BACKOFF_CAP_S, AlertStore, backoff_delay
from timing import TimingLog

log = logging.getLogger("triage.notifier")

OPEN_EPISODE = "open_episode"


def classify_error(exc: BaseException) -> str:
    if isinstance(exc, ssl.SSLEOFError) or "UNEXPECTED_EOF" in str(exc):
        return "link_down: connection closed during TLS handshake (network cut or peer refused)"
    if isinstance(exc, ssl.SSLCertVerificationError):
        return f"tls_refused: server certificate not trusted ({exc.verify_message})"
    if isinstance(exc, ssl.SSLError):
        return f"tls_refused: {exc.reason or exc}"
    if isinstance(exc, ConnectionRefusedError):
        return "broker_unreachable: connection refused"
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "broker_unreachable: timeout"
    if isinstance(exc, ConnectionResetError):
        return "connection_reset (TLS handshake or client certificate rejected?)"
    if isinstance(exc, OSError):
        return f"network_error: {exc.strerror or exc}"
    return f"error: {exc!r}"


def _nodelay(client, userdata, sock) -> None:
    """Disable Nagle on the MQTT socket: alerts and acks are tiny and latency matters."""
    import socket as _s
    try:
        raw = getattr(sock, "fileno", None) and _s.socket(fileno=sock.fileno())
        if raw:
            raw.setsockopt(_s.IPPROTO_TCP, _s.TCP_NODELAY, 1)
            raw.detach()
    except OSError:
        pass


class Notifier:
    def __init__(self, vehicle_id: str, store_path: str, tls: TLSFiles, host: str = "localhost",
                 port: int = 8884, log_path: str | None = None, position_provider=None,
                 ack_timeout_s: float = DEFAULT_ACK_TIMEOUT_S, backoff_cap_s: float = DEFAULT_BACKOFF_CAP_S,
                 reconnect_min_s: float = 0.5, reconnect_max_s: float = 5.0, client_id: str | None = None):
        self.vehicle_id = vehicle_id
        self.alert_topic = ALERT_TOPIC.format(vehicle_id=vehicle_id)
        self.ack_topic = ACK_TOPIC.format(vehicle_id=vehicle_id)
        self.store = AlertStore(store_path)
        self.tls = tls
        self.host, self.port = host, port
        self.timing = TimingLog(log_path)
        self.positions = position_provider or StaticPositionProvider()
        self.ack_timeout_s, self.backoff_cap_s = ack_timeout_s, backoff_cap_s
        self.reconnect_min_s, self.reconnect_max_s = reconnect_min_s, reconnect_max_s
        self.client_id = client_id or f"triage-notifier-{vehicle_id}-{uuid.uuid4().hex[:6]}"
        self.last_reason: str | None = None
        self.link_state = "disconnected"   # disconnected | connecting | connected
        self.last_error: str | None = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._acked = threading.Condition()
        self._thread: threading.Thread | None = None
        self._client = None

    @classmethod
    def from_env(cls, **kw) -> "Notifier":
        sd = state_dir()
        os.makedirs(sd, exist_ok=True)
        kw.setdefault("vehicle_id", env_vehicle_id())
        kw.setdefault("store_path", os.path.join(sd, "alerts.sqlite"))
        kw.setdefault("log_path", os.path.join(sd, "timing.jsonl"))
        kw.setdefault("tls", TLSFiles.for_client("vehicle"))
        kw.setdefault("host", mqtt_host())
        kw.setdefault("port", mqtt_port())
        return cls(**kw)

    # ------------------------------------------------------------------ gate-facing API
    def notify(self, decision: Any, position: Any = None, at_ms: int | None = None,
               event_key: str | None = None) -> str | None:
        """Queue one alert for this event and return its event_id; None if not eligible."""
        t_request = time.monotonic_ns()
        ok, reason = should_notify(decision)
        self.last_reason = reason
        if getattr(decision, "capacity", None) == "responsive":
            self.close_event()  # driver answered: the next eligible decision is a new event
        if not ok:
            self.timing.write("skipped", None, t_request, reason=reason)
            log.info("notify skipped: %s", reason)
            return None
        at_ms = int(time.time() * 1000) if at_ms is None else int(at_ms)
        if position is None:
            p = self.positions.current_position()
            position = p if p is not None else None
        position = Position.from_value(position) if position is not None else None

        key = event_key
        if key is None:
            key = self.store.get_meta(OPEN_EPISODE)
            if key is None:
                key = f"episode:{uuid.uuid4()}"
                self.store.set_meta(OPEN_EPISODE, key)

        event_id, created = self.store.get_or_create(
            key, self.vehicle_id,
            lambda eid: build_alert(decision, position, at_ms, self.vehicle_id, eid))
        if created:
            self.timing.write("request", event_id, t_request, reason=reason)
            self.timing.write("queued", event_id)
            self._wake.set()
        else:
            self.last_reason = "duplicate_request_same_event"
            self.timing.write("duplicate_request", event_id, t_request)
        return event_id

    def close_event(self) -> None:
        self.store.set_meta(OPEN_EPISODE, None)

    def status(self, event_id: str) -> dict:
        ev = self.store.get(event_id)
        if ev is None:
            return {"event_id": event_id, "state": "unknown", "delivered": False}
        return {"event_id": event_id, "state": ev.state, "delivered": ev.state == "acked",
                "attempts": ev.attempts, "last_error": ev.last_error or (None if ev.state == "acked" else self.last_error),
                "link": self.link_state}

    def wait_acked(self, event_id: str, timeout: float) -> bool:
        end = time.monotonic() + timeout
        with self._acked:
            while True:
                ev = self.store.get(event_id)
                if ev and ev.state == "acked":
                    return True
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._acked.wait(min(left, 0.2))

    # ------------------------------------------------------------------ worker
    def start(self) -> "Notifier":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="notifier", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        self.store.close()

    def _make_client(self):
        import paho.mqtt.client as mqtt  # imported here so unit tests run without paho
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=self.client_id,
                        protocol=mqtt.MQTTv311, clean_session=True)
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=self.tls.ca)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        if self.tls.cert:
            ctx.load_cert_chain(self.tls.cert, self.tls.key)
        c.tls_set_context(ctx)  # verifies the chain and the host name (localhost / 127.0.0.1)
        c.on_socket_open = _nodelay
        c.on_connect = self._on_connect
        c.on_disconnect = self._on_disconnect
        c.on_message = self._on_message
        c.on_publish = self._on_publish
        return c

    def _set_error(self, err: str) -> None:
        if err != self.last_error:
            log.warning("not delivered: %s", err)
        self.last_error = err
        self.store.mark_error(err)

    def _run(self) -> None:
        import paho.mqtt.client as mqtt
        delay = self.reconnect_min_s
        sock_open = False
        next_try = 0.0
        while not self._stop.is_set():
            if not sock_open:
                if time.monotonic() < next_try:
                    self._wake.wait(min(0.2, next_try - time.monotonic()))
                    self._wake.clear()
                    continue
                try:
                    self.link_state = "connecting"
                    self._client = self._make_client()
                    self._client.connect(self.host, self.port, keepalive=10)
                    sock_open = True
                except Exception as exc:  # TLS refused, broker down, bad files...
                    err = classify_error(exc)
                    self.link_state = "disconnected"
                    self._set_error(err)
                    self.timing.write("connect_failed", None, error=err)
                    next_try = time.monotonic() + delay
                    delay = min(self.reconnect_max_s, delay * 2)
                    continue
            rc = self._client.loop(timeout=0.01)  # short: a new alert waits at most ~10 ms
            if rc != mqtt.MQTT_ERR_SUCCESS:
                sock_open = False
                if self.link_state == "connected":
                    self.timing.write("disconnected", None, rc=int(rc))
                elif self.link_state == "connecting":
                    self._set_error(f"connection closed before CONNACK (rc={int(rc)}; "
                                    "client certificate rejected or broker went away)")
                self.link_state = "disconnected"
                try:
                    self._client.socket() and self._client.socket().close()
                except Exception:
                    pass
                next_try = time.monotonic() + delay
                delay = min(self.reconnect_max_s, delay * 2)
                continue
            if self.link_state == "connected":
                delay = self.reconnect_min_s
                self._publish_due()
        if self._client is not None:
            try:
                self._client.disconnect()
                self._client.loop(timeout=0.1)
            except Exception:
                pass

    def _publish_due(self) -> None:
        import paho.mqtt.client as mqtt
        now = time.time()
        for ev in self.store.due(now):
            info = self._client.publish(self.alert_topic, encode(ev.payload), qos=1)
            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                self._set_error(f"publish failed rc={info.rc}")
                return
            attempt = self.store.mark_published(ev.event_id, now, self.ack_timeout_s, self.backoff_cap_s)
            self.timing.write("published", ev.event_id, attempt=attempt, mid=info.mid,
                              next_retry_s=backoff_delay(attempt, self.ack_timeout_s, 2.0, self.backoff_cap_s))
            log.info("published %s attempt %d", ev.event_id, attempt)

    # ------------------------------------------------------------------ paho callbacks (worker thread)
    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            self._set_error(f"connack refused: {reason_code}")
            return
        self.link_state = "connected"
        self.last_error = None
        client.subscribe(self.ack_topic, qos=1)
        self.store.make_all_due()          # flush the store-and-forward queue right away
        self.timing.write("connected", None, host=self.host, port=self.port,
                          pending=len(self.store.pending()))

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        if self.link_state == "connected":
            self.link_state = "disconnected"
            self.timing.write("disconnected", None, reason=str(reason_code))

    def _on_publish(self, client, userdata, mid, reason_code, properties):
        self.timing.write("puback", None, mid=mid)

    def _on_message(self, client, userdata, msg):
        t = time.monotonic_ns()
        try:
            data = json.loads(msg.payload.decode("utf-8"))
            event_id = str(data["event_id"])
        except Exception:
            log.warning("ignored malformed ack on %s", msg.topic)
            return
        if self.store.mark_acked(event_id):
            self.timing.write("ack_received", event_id, t, by=str(data.get("by", ""))[:64])
            log.info("ack received for %s", event_id)
            with self._acked:
                self._acked.notify_all()


def main(argv=None) -> int:
    """Send one alert from a gate scenario and watch it until acked (used for the iptables test)."""
    import argparse
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(os.path.dirname(here)))
    from src.triage_guard_cr01 import all_cases, decide

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--case", default="C1", help="gate scenario id (default C1)")
    ap.add_argument("--lat", type=float, default=36.8065)
    ap.add_argument("--lon", type=float, default=10.1815)
    ap.add_argument("--wait", type=float, default=120, help="seconds to wait for the ack")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s notifier %(message)s")
    n = Notifier.from_env().start()
    try:
        d = decide({o.case_id: o for o in all_cases()}[args.case])
        eid = n.notify(d, (args.lat, args.lon), event_key=f"cli-{uuid.uuid4()}")
        if eid is None:
            print(f"not sent: {n.last_reason}")
            return 2
        end = time.monotonic() + args.wait
        while time.monotonic() < end:
            if n.wait_acked(eid, 2):
                break
            print(json.dumps(n.status(eid)), flush=True)
        st = n.status(eid)
        print(json.dumps(st), flush=True)
        print("DELIVERED (acked)" if st["delivered"] else "NOT DELIVERED: still queued in " + n.store.path)
        return 0 if st["delivered"] else 1
    finally:
        n.stop()


if __name__ == "__main__":
    raise SystemExit(main())
