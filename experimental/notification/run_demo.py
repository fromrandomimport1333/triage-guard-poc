"""End-to-end demo: TLS broker + mock dashboard + one alert from a real gate decision.

    python3 run_demo.py                 # start everything, send the demo alert, wait for the ack, stop
    python3 run_demo.py --keep          # same, then keep broker + dashboard running (Ctrl-C to stop)
    python3 run_demo.py --events 20     # 20 separate events, for a latency summary

Needs paho-mqtt (requirements.txt), openssl, and docker (eclipse-mosquitto:2) or mosquitto.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from broker import Broker, port_free, wait_port  # noqa: E402
from config import cert_dir, dashboard_port, mqtt_port, state_dir  # noqa: E402
from notifier import Notifier  # noqa: E402
from timing import latencies, read_log, summary  # noqa: E402
from src.triage_guard_cr01 import all_cases, decide  # noqa: E402


def ensure_certs() -> None:
    if not os.path.exists(os.path.join(cert_dir(), "ca.crt")):
        subprocess.run([os.path.join(HERE, "make_certs.sh")], check=True)


def start_dashboard(http_port: int, mqtt_port_: int, log_path: str) -> subprocess.Popen:
    if not port_free(http_port):
        raise SystemExit(f"dashboard port {http_port} in use; set TRIAGE_DASHBOARD_PORT")
    out = open(os.path.join(state_dir(), "dashboard.out"), "ab")
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "dashboard.py"), "--http-port", str(http_port),
                          "--mqtt-port", str(mqtt_port_), "--log", log_path], stdout=out, stderr=subprocess.STDOUT)
    out.close()
    if not wait_port("127.0.0.1", http_port, 10):
        p.terminate()
        raise SystemExit("dashboard did not start; see dashboard.out in the state dir")
    # wait until its MQTT link is up so the first alert is not missed
    end = time.monotonic() + 10
    while time.monotonic() < end:
        st = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{http_port}/healthz", timeout=2).read())
        if st["mqtt_connected"]:
            return p
        time.sleep(0.1)
    p.terminate()
    raise SystemExit(f"dashboard could not connect to the broker: {st}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help="keep broker and dashboard running after the demo")
    ap.add_argument("--events", type=int, default=1, help="number of separate events to send")
    ap.add_argument("--case", default="C1", help="gate scenario used for the decision (default C1)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)  # `kill <pid>` also stops broker + dashboard cleanly
    signal.signal(signal.SIGINT, _term)   # even when started in the background

    sd = state_dir()
    os.makedirs(sd, exist_ok=True)
    run = time.strftime("%Y%m%d-%H%M%S")
    timing_log = os.path.join(sd, f"timing-demo-{run}.jsonl")
    ensure_certs()
    port, http_port = mqtt_port(), dashboard_port()

    broker = Broker(port=port).start()
    print(f"[demo] broker: mosquitto TLS (mutual) on 127.0.0.1:{port} via {broker.backend}; no plaintext listener")
    dash = notifier = None
    try:
        dash = start_dashboard(http_port, port, os.path.join(sd, f"dashboard-demo-{run}.jsonl"))
        print(f"[demo] dashboard: http://127.0.0.1:{http_port}/")
        notifier = Notifier.from_env(store_path=os.path.join(sd, f"alerts-demo-{run}.sqlite"),
                                     log_path=timing_log).start()

        cases = {o.case_id: o for o in all_cases()}
        decision = decide(cases[args.case])
        print(f"[demo] gate decision {args.case}: capacity={decision.capacity} label={decision.medical} "
              f"contact={decision.contact_submission_eligible} ems={decision.ems_submission_eligible}")

        skipped = notifier.notify(decide(cases["N1"]), at_ms=cases["N1"].time_ms)
        print(f"[demo] responsive driver (N1) -> notify returned {skipped}, reason: {notifier.last_reason}")

        ids = []
        for i in range(args.events):
            key = None if args.events == 1 else f"demo-{run}-{i}"
            eid = notifier.notify(decision, position=(36.8065, 10.1815), at_ms=int(time.time() * 1000), event_key=key)
            if args.events == 1:  # gate loop calls again for the same event: no new alert
                again = [notifier.notify(decision, position=(36.8065, 10.1815)) for _ in range(5)]
                print(f"[demo] 5 more notify() calls for the same event -> same id: {set(again) == {eid}}")
            ids.append(eid)
            ok = notifier.wait_acked(eid, 15)
            print(f"[demo] event {eid}: {json.dumps(notifier.status(eid))}")
            if not ok:
                print("[demo] NOT DELIVERED (no ack in 15 s)")
                return 1

        rows = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{http_port}/api/alerts", timeout=2).read())
        shown = {r["event_id"] for r in rows}
        print(f"[demo] dashboard shows {len(rows)} alert(s); all sent ids shown once: "
              f"{all(i in shown for i in ids) and len(rows) == len(shown)}")
        print("[demo] payload as received by the dashboard:")
        print(json.dumps(rows[-1]["alert"], indent=2))
        print("[demo] latency (ms):")
        print(summary(latencies(read_log(timing_log))))
        print(f"[demo] timing log: {timing_log}")
        if args.keep:
            print("[demo] running; open the dashboard URL. Ctrl-C to stop.")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
        return 0
    finally:
        if notifier:
            notifier.stop()
        if dash:
            dash.terminate()
            dash.wait(5)
        broker.stop()
        print("[demo] stopped broker and dashboard")


if __name__ == "__main__":
    sys.exit(main())
