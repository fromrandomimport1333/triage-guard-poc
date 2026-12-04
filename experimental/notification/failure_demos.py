"""Scripted failure demos for the notification link. Each prints PASS/FAIL.

    python3 failure_demos.py all          # every demo
    python3 failure_demos.py broker_down  # (a) broker stopped, alert queued, delivered after restart
    python3 failure_demos.py restart      # (a') broker down AND the notifier process dies; a new process delivers it
    python3 failure_demos.py wrong_ca     # (b) client trusts the wrong CA -> TLS refused, stays queued
    python3 failure_demos.py wrong_cert   # (b) client shows a certificate from a rogue CA -> broker refuses
    python3 failure_demos.py plaintext    # (b) plain MQTT (no TLS) to the TLS port -> refused
    python3 failure_demos.py net_cut      # (c) TCP proxy cut (no iptables) -> queued, delivered when restored
    python3 failure_demos.py net_freeze   # (c) broker frozen (docker pause / SIGSTOP) -> keepalive drop, then delivered

The real network cut with iptables needs root; see README.md.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from broker import Broker, CuttableProxy, free_port  # noqa: E402
from config import TLSFiles, cert_dir, mqtt_port, state_dir  # noqa: E402
from dashboard import Dashboard  # noqa: E402
from notifier import Notifier  # noqa: E402
from timing import latencies, read_log, summary  # noqa: E402
from src.triage_guard_cr01 import all_cases, decide  # noqa: E402

DECISION = decide({o.case_id: o for o in all_cases()}["C1"])
POS = (36.8065, 10.1815)


def say(msg: str) -> None:
    print(f"  {time.strftime('%H:%M:%S')} {msg}", flush=True)


def wait_for(pred, timeout: float, step: float = 0.1) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


class Run:
    """Per-demo files (store, timing log) in the state dir."""

    def __init__(self, name: str):
        d = os.path.join(state_dir(), "failure-demos")
        os.makedirs(d, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.store = os.path.join(d, f"{name}-{stamp}.sqlite")
        self.log = os.path.join(d, f"{name}-{stamp}.jsonl")

    def notifier(self, port: int, tls: TLSFiles | None = None, **kw) -> Notifier:
        return Notifier("ego-01", self.store, tls or TLSFiles.for_client("vehicle"), "localhost", port,
                        log_path=self.log, ack_timeout_s=1.0, reconnect_max_s=1.0, **kw).start()

    def latency(self) -> None:
        say("latency: " + summary(latencies(read_log(self.log))).replace("\n", "\n" + " " * 13))


def dashboard(port: int) -> Dashboard:
    d = Dashboard(TLSFiles.for_client("dashboard"), "localhost", port).start()
    if not wait_for(lambda: d.connected, 10):
        raise RuntimeError(f"dashboard could not connect: {d.last_error}")
    return d


def demo_broker_down(port: int) -> bool:
    print("(a) broker down -> alert queued -> broker back -> delivered")
    run, b = Run("broker_down"), Broker(port=port).start()
    dash = dashboard(port)
    n = run.notifier(port)
    try:
        wait_for(lambda: n.link_state == "connected", 10)
        say("broker stopped")
        b.stop()
        eid = n.notify(DECISION, POS)
        time.sleep(3)
        st = n.status(eid)
        say(f"while down: {json.dumps(st)}")
        not_delivered = not st["delivered"] and st["state"] != "acked"
        say("broker restarted")
        b.start()
        ok = n.wait_acked(eid, 20)
        say(f"after restart: {json.dumps(n.status(eid))}")
        shown = [r for r in dash.book.rows() if r["event_id"] == eid]
        say(f"dashboard rows for this event: {len(shown)} (copies received: {shown[0]['copies'] if shown else 0})")
        run.latency()
        return not_delivered and ok and len(shown) == 1
    finally:
        n.stop(); dash.stop(); b.stop()


CHILD = r"""
import os, sys
sys.path.insert(0, {here!r}); sys.path.insert(0, {root!r})
from notifier import Notifier
from config import TLSFiles
from src.triage_guard_cr01 import all_cases, decide
n = Notifier("ego-01", {store!r}, TLSFiles.for_client("vehicle"), "localhost", {port}, log_path={log!r},
             reconnect_max_s=1.0).start()
eid = n.notify(decide({{o.case_id: o for o in all_cases()}}["C1"]), (36.8065, 10.1815))
print(eid, flush=True)
os._exit(0)   # simulated crash: no clean shutdown
"""


def demo_restart(port: int) -> bool:
    print("(a') broker down AND notifier process dies -> new process re-sends the same event_id")
    run = Run("restart")
    code = CHILD.format(here=HERE, root=ROOT, store=run.store, port=port, log=run.log)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    eid = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else None
    say(f"process 1 queued {eid} with no broker, then exited (rc={out.returncode})")
    if not eid:
        say(out.stderr)
        return False
    b = Broker(port=port).start()
    dash = dashboard(port)
    n = run.notifier(port)
    try:
        say(f"process 2 started on the same queue; pending={[e.event_id for e in n.store.pending()]}")
        ok = n.wait_acked(eid, 20)
        say(f"process 2: {json.dumps(n.status(eid))}")
        shown = [r for r in dash.book.rows() if r["event_id"] == eid]
        return ok and len(shown) == 1
    finally:
        n.stop(); dash.stop(); b.stop()


def demo_wrong_ca(port: int) -> bool:
    print("(b) notifier trusts the wrong CA -> TLS refused, alert stays queued; fixed CA -> delivered")
    run, b = Run("wrong_ca"), Broker(port=port).start()
    dash = dashboard(port)
    c = cert_dir()
    bad = TLSFiles(os.path.join(c, "rogue-ca.crt"), os.path.join(c, "vehicle.crt"), os.path.join(c, "vehicle.key"))
    n = run.notifier(port, bad)
    try:
        eid = n.notify(DECISION, POS)
        time.sleep(3)
        st = n.status(eid)
        say(f"wrong CA: {json.dumps(st)}")
        refused = (not st["delivered"]) and "tls_refused" in (st["last_error"] or "")
        n.stop()
        say("restart notifier with the right CA (same queue)")
        n = run.notifier(port)
        ok = n.wait_acked(eid, 15)
        say(f"right CA: {json.dumps(n.status(eid))}")
        return refused and ok and len([r for r in dash.book.rows() if r["event_id"] == eid]) == 1
    finally:
        n.stop(); dash.stop(); b.stop()


def demo_wrong_cert(port: int) -> bool:
    print("(b) notifier shows a client certificate from a rogue CA -> broker refuses, stays queued")
    run, b = Run("wrong_cert"), Broker(port=port).start()
    c = cert_dir()
    bad = TLSFiles(os.path.join(c, "ca.crt"), os.path.join(c, "rogue-client.crt"), os.path.join(c, "rogue-client.key"))
    n = run.notifier(port, bad)
    try:
        eid = n.notify(DECISION, POS)
        time.sleep(3)
        st = n.status(eid)
        say(f"rogue client cert: {json.dumps(st)}")
        return (not st["delivered"]) and st["attempts"] == 0 and st["last_error"] is not None
    finally:
        n.stop(); b.stop()
        say("broker log: " + " | ".join(l.strip() for l in open(b.log_path) if "certificate" in l.lower())[-300:])


def demo_plaintext(port: int) -> bool:
    print("(b) plain MQTT without TLS to the broker -> refused (no plaintext listener)")
    import paho.mqtt.client as mqtt
    b = Broker(port=port).start()
    try:
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="plaintext-probe")
        got = {}
        c.on_connect = lambda cl, u, f, rc, p: got.setdefault("rc", str(rc))
        try:
            c.connect("localhost", port, 5)
            for _ in range(50):
                if c.loop(0.1) != mqtt.MQTT_ERR_SUCCESS or got:
                    break
        except Exception as exc:  # noqa: BLE001
            got["error"] = repr(exc)
        refused = got.get("rc") != "Success"
        say(f"plaintext to TLS port {port}: {got or 'connection closed, no CONNACK'}")
        listeners = [l.split() for l in open(b.conf) if l.strip().startswith("listener ")]
        no_plain = len(listeners) == 1 and listeners[0][1] == str(port) and "1883" not in listeners[0]
        say(f"broker config has one listener (TLS {port}) and no 'listener 1883': {no_plain}")
        return refused and no_plain
    finally:
        b.stop()


def demo_net_cut(port: int) -> bool:
    print("(c) network cut between vehicle and broker (TCP proxy killed, not iptables)")
    run, b = Run("net_cut"), Broker(port=port).start()
    dash = dashboard(port)
    pport = free_port()
    proxy = CuttableProxy(pport, port).start()
    n = run.notifier(pport)
    try:
        wait_for(lambda: n.link_state == "connected", 10)
        say(f"vehicle -> proxy :{pport} -> broker :{port}; cutting the link")
        proxy.cut()
        eid = n.notify(DECISION, POS)
        time.sleep(4)
        st = n.status(eid)
        say(f"during cut: {json.dumps(st)}")
        queued = not st["delivered"]
        say("link restored")
        proxy.restore()
        ok = n.wait_acked(eid, 20)
        say(f"after restore: {json.dumps(n.status(eid))}")
        run.latency()
        return queued and ok and len([r for r in dash.book.rows() if r["event_id"] == eid]) == 1
    finally:
        n.stop(); proxy.stop(); dash.stop(); b.stop()


def demo_net_freeze(port: int) -> bool:
    print("(c) broker frozen (docker pause / SIGSTOP): TCP open but silent -> keepalive drop -> delivered after resume")
    run, b = Run("net_freeze"), Broker(port=port).start()
    dash = dashboard(port)
    n = run.notifier(port)
    try:
        wait_for(lambda: n.link_state == "connected", 10)
        b.pause()
        say("broker paused")
        eid = n.notify(DECISION, POS)
        time.sleep(4)
        st = n.status(eid)
        say(f"while frozen: {json.dumps(st)}")
        frozen_ok = not st["delivered"]
        time.sleep(4)
        b.resume()
        say("broker resumed")
        ok = n.wait_acked(eid, 40)
        say(f"after resume: {json.dumps(n.status(eid))}")
        run.latency()
        return frozen_ok and ok and len([r for r in dash.book.rows() if r["event_id"] == eid]) == 1
    finally:
        n.stop(); dash.stop(); b.stop()


DEMOS = {"broker_down": demo_broker_down, "restart": demo_restart, "wrong_ca": demo_wrong_ca,
         "wrong_cert": demo_wrong_cert, "plaintext": demo_plaintext, "net_cut": demo_net_cut,
         "net_freeze": demo_net_freeze}


def main(argv=None) -> int:
    names = (argv if argv is not None else sys.argv[1:]) or ["all"]
    if names == ["all"]:
        names = list(DEMOS)
    port = mqtt_port()
    results = {}
    for name in names:
        try:
            results[name] = DEMOS[name](port)
        except Exception as exc:  # noqa: BLE001
            print(f"  error: {exc!r}")
            results[name] = False
        print(f"  => {name}: {'PASS' if results[name] else 'FAIL'}\n", flush=True)
    print("summary: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
