"""JSONL stage log with time.monotonic_ns() and a latency summary.

Stages: request (decision received) -> queued -> published (one per attempt)
-> puback (broker took it) -> ack_received (dashboard acked).
Also: skipped, duplicate_request, connected, connect_failed, disconnected.

time.monotonic_ns() on Linux is CLOCK_MONOTONIC: one clock for the whole
machine since boot, so stages written by different processes (or before and
after a restart) can be compared as long as boot_id is the same.

Run:  python3 timing.py <log.jsonl>   -> prints the latency summary.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import threading
import time


def _boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return "unknown"


BOOT_ID = _boot_id()


class TimingLog:
    def __init__(self, path: str | None):
        self.path = path
        self._lock = threading.Lock()
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def write(self, stage: str, event_id: str | None = None, mono_ns: int | None = None, **extra) -> dict:
        rec = {"stage": stage, "event_id": event_id,
               "mono_ns": time.monotonic_ns() if mono_ns is None else mono_ns,
               "wall": time.time(), "pid": os.getpid(), "boot_id": BOOT_ID}
        rec.update(extra)
        if self.path:
            with self._lock, open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
        return rec


def read_log(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def latencies(records: list[dict]) -> list[dict]:
    """Per event: request->first published, last publish before ack->ack, request->ack (ms)."""
    by_event: dict[str, dict] = {}
    for r in records:
        eid = r.get("event_id")
        if not eid:
            continue
        e = by_event.setdefault(eid, {"event_id": eid, "publishes": []})
        st = r["stage"]
        if st == "request" and "request_ns" not in e:
            e["request_ns"], e["boot"] = r["mono_ns"], r.get("boot_id")
        elif st == "published":
            e["publishes"].append(r["mono_ns"])
        elif st == "ack_received" and "ack_ns" not in e:
            e["ack_ns"] = r["mono_ns"]
    rows = []
    for e in by_event.values():
        if "request_ns" not in e:
            continue
        pubs = sorted(e["publishes"])
        row = {"event_id": e["event_id"], "attempts": len(pubs),
               "request_to_published_ms": None, "published_to_ack_ms": None, "request_to_ack_ms": None}
        if pubs:
            row["request_to_published_ms"] = (pubs[0] - e["request_ns"]) / 1e6
        if "ack_ns" in e:
            row["request_to_ack_ms"] = (e["ack_ns"] - e["request_ns"]) / 1e6
            before = [p for p in pubs if p <= e["ack_ns"]]
            if before:
                row["published_to_ack_ms"] = (e["ack_ns"] - before[-1]) / 1e6
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> str:
    lines = [f"events: {len(rows)}  acked: {sum(r['request_to_ack_ms'] is not None for r in rows)}"]
    for key in ("request_to_published_ms", "published_to_ack_ms", "request_to_ack_ms"):
        vals = sorted(r[key] for r in rows if r[key] is not None)
        if not vals:
            lines.append(f"  {key:26s} n=0")
            continue
        p95 = vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))]
        lines.append(f"  {key:26s} n={len(vals):3d} min={vals[0]:9.2f} median={statistics.median(vals):9.2f}"
                     f" p95={p95:9.2f} max={vals[-1]:9.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: timing.py <timing.jsonl>")
    rows = latencies(read_log(sys.argv[1]))
    for r in rows:
        print(json.dumps(r))
    print(summary(rows))
