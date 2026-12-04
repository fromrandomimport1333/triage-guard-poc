"""Mock emergency dashboard: MQTT (TLS) subscriber + small local web page.

- subscribes to triage/alerts/+ (QoS 1), checks each alert against the allowlist
- shows each event_id once (duplicates only bump a counter)
- acks every copy it receives on triage/acks/<vehicle_id> (a lost ack is repaired by the next retry)
- serves http://127.0.0.1:<port>/ with live updates (Server-Sent Events), /api/alerts as JSON

Local only: binds to 127.0.0.1. Nothing is hosted or published.

Run:  python3 dashboard.py [--http-port 8090] [--mqtt-port 8884]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from alert import ACK_TOPIC, utc_now_iso, validate_alert
from config import TLSFiles, dashboard_port, mqtt_host, mqtt_port, state_dir
from timing import TimingLog

log = logging.getLogger("triage.dashboard")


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


class AlertBook:
    """In-memory list of alerts, one row per event_id. Thread-safe."""

    def __init__(self):
        self._rows: dict[str, dict] = {}
        self._order: list[str] = []
        self._cond = threading.Condition()
        self.version = 0
        self.rejected = 0

    def add(self, payload: dict, topic: str = "") -> tuple[bool, dict]:
        """Return (is_new, row). A repeated event_id is not shown twice."""
        with self._cond:
            eid = payload["event_id"]
            row = self._rows.get(eid)
            if row is None:
                row = {"event_id": eid, "alert": payload, "topic": topic,
                       "received_utc": utc_now_iso(), "copies": 1, "acks_sent": 0}
                self._rows[eid] = row
                self._order.append(eid)
                new = True
            else:
                row["copies"] += 1
                new = False
            self.version += 1
            self._cond.notify_all()
            return new, dict(row)

    def mark_ack_sent(self, event_id: str) -> None:
        with self._cond:
            if event_id in self._rows:
                self._rows[event_id]["acks_sent"] += 1
                self._rows[event_id]["last_ack_utc"] = utc_now_iso()
                self.version += 1
                self._cond.notify_all()

    def rows(self) -> list[dict]:
        with self._cond:
            return [dict(self._rows[e]) for e in self._order]

    def wait_change(self, seen_version: int, timeout: float) -> int:
        with self._cond:
            if self.version == seen_version:
                self._cond.wait(timeout)
            return self.version


class Dashboard:
    def __init__(self, tls: TLSFiles, host: str, port: int, book: AlertBook | None = None,
                 log_path: str | None = None, dashboard_id: str = "mock-dashboard"):
        self.tls, self.host, self.port = tls, host, port
        self.book = book or AlertBook()
        self.timing = TimingLog(log_path)
        self.dashboard_id = dashboard_id
        self.connected = False
        self.last_error: str | None = None
        self._client = None

    def start(self) -> "Dashboard":
        import paho.mqtt.client as mqtt
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{self.dashboard_id}-{os.getpid()}",
                        protocol=mqtt.MQTTv311, clean_session=True)
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=self.tls.ca)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        if self.tls.cert:
            ctx.load_cert_chain(self.tls.cert, self.tls.key)
        c.tls_set_context(ctx)
        c.reconnect_delay_set(0.5, 5)
        c.on_socket_open = _nodelay
        c.on_connect = self._on_connect
        c.on_disconnect = self._on_disconnect
        c.on_message = self._on_message
        c.on_connect_fail = lambda *a: self._fail("connect failed (broker down or TLS refused)")
        self._client = c
        c.connect_async(self.host, self.port, keepalive=10)
        c.loop_start()
        return self

    def stop(self) -> None:
        if self._client:
            self._client.disconnect()
            self._client.loop_stop()

    def _fail(self, msg: str) -> None:
        self.last_error = msg
        log.warning(msg)

    def _on_connect(self, client, userdata, flags, rc, props):
        if rc.is_failure:
            self._fail(f"connack refused: {rc}")
            return
        self.connected, self.last_error = True, None
        client.subscribe("triage/alerts/+", qos=1)
        log.info("dashboard connected to %s:%s", self.host, self.port)

    def _on_disconnect(self, client, userdata, flags, rc, props):
        self.connected = False

    def _on_message(self, client, userdata, msg):
        t = time.monotonic_ns()
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            validate_alert(payload)
            vehicle = msg.topic.split("/", 2)[2]
            if payload["vehicle_id"] != vehicle:
                raise ValueError("vehicle_id does not match topic")
        except Exception as exc:
            self.book.rejected += 1
            log.warning("rejected alert on %s: %s", msg.topic, exc)
            return
        new, _ = self.book.add(payload, msg.topic)
        self.timing.write("dashboard_received", payload["event_id"], t, new=new)
        ack = {"event_id": payload["event_id"], "vehicle_id": vehicle, "by": self.dashboard_id,
               "acked_utc": utc_now_iso()}
        client.publish(ACK_TOPIC.format(vehicle_id=vehicle), json.dumps(ack), qos=1)
        self.book.mark_ack_sent(payload["event_id"])
        self.timing.write("dashboard_ack_sent", payload["event_id"])
        log.info("%s alert %s -> ack sent", "new" if new else "duplicate", payload["event_id"])


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>TRIAGE-GUARD mock emergency dashboard</title>
<style>
 body{font:15px system-ui,sans-serif;margin:24px;color:#1b1f24;background:#f6f7f9}
 h1{font-size:20px;margin:0 0 4px} .sub{color:#57606a;margin-bottom:16px}
 table{border-collapse:collapse;width:100%;background:#fff}
 th,td{border-bottom:1px solid #d0d7de;padding:8px;text-align:left;vertical-align:top}
 th{background:#eaeef2;font-weight:600} code{font-size:13px}
 .new{animation:flash 2s} @keyframes flash{from{background:#ffd8d8}to{background:#fff}}
 #state{font-weight:600}
</style></head><body>
<h1>Mock emergency dashboard</h1>
<div class="sub">Local test page. Synthetic alerts only. Link: <span id="state">connecting...</span></div>
<table><thead><tr><th>Received (UTC)</th><th>Event</th><th>Label</th><th>Capacity</th>
<th>Recipients</th><th>Position</th><th>Vehicle</th><th>Copies</th><th>Ack</th></tr></thead>
<tbody id="rows"><tr id="empty"><td colspan="9">No alerts yet.</td></tr></tbody></table>
<script>
const rows=document.getElementById('rows'), seen={};
function pos(p){if(!p)return'unknown';return p.kind==='geo'?p.lat+', '+p.lon:'x='+p.x+' y='+p.y+' ('+p.ref+')';}
function render(r){
  let tr=seen[r.event_id]; const fresh=!tr;
  if(fresh){tr=document.createElement('tr');tr.className='new';seen[r.event_id]=tr;rows.prepend(tr);
    const e=document.getElementById('empty'); if(e) e.remove();}
  const a=r.alert, cells=[r.received_utc,r.event_id,a.event_label,a.capacity_state,a.recipients.join(', '),
    pos(a.position),a.vehicle_id,r.copies,r.acks_sent?('sent ('+r.acks_sent+')'):'pending'];
  tr.replaceChildren(...cells.map(v=>{const td=document.createElement('td');td.textContent=String(v);return td;}));
}
const es=new EventSource('/events');
es.addEventListener('alert',ev=>render(JSON.parse(ev.data)));
es.onopen=()=>document.getElementById('state').textContent='live';
es.onerror=()=>document.getElementById('state').textContent='reconnecting...';
</script></body></html>
"""


def make_handler(book: AlertBook, dash: Dashboard | None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, ctype, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
            elif self.path == "/api/alerts":
                self._send(200, "application/json", json.dumps(book.rows()).encode())
            elif self.path == "/healthz":
                st = {"mqtt_connected": bool(dash and dash.connected),
                      "last_error": dash.last_error if dash else None,
                      "alerts": len(book.rows()), "rejected": book.rejected}
                self._send(200, "application/json", json.dumps(st).encode())
            elif self.path == "/events":
                self._sse()
            else:
                self._send(404, "text/plain", b"not found")

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            version = -1
            try:
                while True:
                    new_version = book.wait_change(version, 15)
                    if new_version == version:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        version = new_version
                        for r in book.rows():
                            self.wfile.write(f"event: alert\ndata: {json.dumps(r)}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


def serve(book: AlertBook, port: int, dash: Dashboard | None = None) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(book, dash))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, name="dashboard-http", daemon=True).start()
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--http-port", type=int, default=dashboard_port())
    ap.add_argument("--mqtt-host", default=mqtt_host())
    ap.add_argument("--mqtt-port", type=int, default=mqtt_port())
    ap.add_argument("--cert-dir", default=None, help="default: $TRIAGE_CERT_DIR or ~/.triage-guard/certs")
    ap.add_argument("--log", default=os.path.join(state_dir(), "dashboard_timing.jsonl"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s dashboard %(message)s")
    dash = Dashboard(TLSFiles.for_client("dashboard", args.cert_dir), args.mqtt_host, args.mqtt_port,
                     log_path=args.log).start()
    httpd = serve(dash.book, args.http_port, dash)
    print(f"dashboard: http://127.0.0.1:{args.http_port}/  (MQTT TLS {args.mqtt_host}:{args.mqtt_port})",
          flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *a: stop.set())
    signal.signal(signal.SIGINT, lambda *a: stop.set())
    stop.wait()
    dash.stop()
    httpd.shutdown()
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.exit(main())
