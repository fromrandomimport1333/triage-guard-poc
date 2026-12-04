# Emergency notification (experimental)

When the safety gate decides that the driver is incapacitated and that contacts or EMS may be told, this module sends **one** small alert over **MQTT with mutual TLS** to a mock emergency dashboard. The dashboard acknowledges it. Until the ack arrives, the alert stays in a queue on disk and is re-sent with exponential backoff.

It is a simulation. No real contact, EMS endpoint or phone network is involved, and all certificates are test certificates.

![Mock dashboard with two alerts](docs/dashboard.png)

## What it does

| Step | What happens | Where |
|---|---|---|
| Gate decides | `notify(decision, position, at_ms)` is called once per event | `notifier.py` |
| Eligibility | Sends only if `contact_submission_eligible` or `ems_submission_eligible` is true. Otherwise returns `None` and sets `last_reason` (e.g. `not_eligible:status=no_notification_request;capacity=responsive`) | `alert.py` → `should_notify` |
| Same event | Later calls for the same event return the same `event_id` (uuid4) and send nothing new | `notifier.py`, `store.py` |
| Queue | The event is written to SQLite before any network I/O. It survives a broker outage and a process crash | `store.py` |
| Publish | `triage/alerts/<vehicle_id>`, QoS 1, TLS 1.2+, client certificate | `notifier.py` |
| Ack | Dashboard publishes `{"event_id": ...}` on `triage/acks/<vehicle_id>` | `dashboard.py` |
| Retry | No ack → re-send after 2, 4, 8, 16, 32, 60, 60 … s. A reconnect re-sends every un-acked event at once | `store.backoff_delay` |
| Dashboard | Shows each `event_id` once (extra copies only bump a counter), acks every copy | `dashboard.py` |
| Timing | `request` → `published` → `ack_received` with `time.monotonic_ns()` in a JSONL log | `timing.py` |

### The alert (complete example)

```json
{
  "schema": "triage-guard.alert", "schema_version": 1,
  "event_id": "658f8ab5-277d-41ba-b5a0-e5a70bda2f78",
  "vehicle_id": "ego-01",
  "event_type": "driver_incapacity",
  "event_label": "cardiac_rhythm",
  "capacity_state": "corroborated_unresponsive",
  "recipients": ["trusted_contact", "ems"],
  "event_time_ms": 1796401724753,
  "created_utc": "2026-12-04T16:28:44.756+00:00",
  "position": {"kind": "geo", "lat": 36.8065, "lon": 10.1815}
}
```

The payload is built from an allowlist (`alert.ALLOWED_KEYS`). `validate_alert` rejects any other field and any key containing `ecg`, `video`, `audio`, `frame`, `score`, `quality`, `raw`… The label is one of `seizure_like | cardiac_rhythm | unknown | normal`; anything else becomes `unknown`. The dashboard runs the same check and drops alerts that fail it.

Position: `(lat, lon)` → `{"kind":"geo",...}`; a pair outside lat/lon range or `{"x","y"}` → `{"kind":"xy","ref":"carla_map",...}`. Until the CARLA module provides it, `StaticPositionProvider` is the stub.

## How it works

| File | Role |
|---|---|
| `alert.py` | eligibility rule, payload allowlist, position types (no MQTT import) |
| `store.py` | SQLite store-and-forward queue, backoff schedule |
| `notifier.py` | `Notifier`: worker thread owning the paho client (TLS connect, publish due events, read acks, reconnect). Also a CLI that sends one alert |
| `dashboard.py` | mock dashboard: MQTT subscriber + local web page (stdlib `http.server`, Server-Sent Events) on 127.0.0.1 |
| `broker.py` | starts Mosquitto (docker or native), renders the config, `CuttableProxy` for the network-cut demo |
| `mosquitto.conf`, `acl.conf` | broker config template (one TLS listener, no plaintext) and topic ACL by certificate CN |
| `make_certs.sh` | test CA, broker cert, client certs (`vehicle`, `dashboard`), rogue CA + certs for the failure demos |
| `timing.py` | JSONL stage log and latency summary |
| `run_demo.py`, `run_demo.sh` | end-to-end demo |
| `failure_demos.py` | scripted failure demos with PASS/FAIL |

Broker rules:

| Rule | Setting |
|---|---|
| Only TLS | one `listener <port> 127.0.0.1`, no `listener 1883`; plain MQTT gets "connection lost" |
| Mutual TLS | `require_certificate true`, CA = test CA; certificate CN becomes the user name |
| No anonymous | `allow_anonymous false` |
| Topic ACL | `triage-vehicle` writes `triage/alerts/#`, reads `triage/acks/#`; `triage-dashboard` the reverse |
| Small packets go out at once | `set_tcp_nodelay true` (and `TCP_NODELAY` on the clients): cut published→ack from ~70 ms to ~0.6 ms |

## Run it

### Needs
- Python 3.11+ with `paho-mqtt==2.2.0` (`requirements.txt`)
- `openssl`
- Docker with the `eclipse-mosquitto:2` image (default), or a `mosquitto` 2.x binary that may read files under `$HOME`

On Ubuntu the AppArmor profile of `/usr/sbin/mosquitto` only allows `/etc/mosquitto`, so the native binary fails with "Unable to open config file" for a config under `$HOME`. The default backend is therefore docker (`--network host`, runs as your uid, certs mounted read-only). On the same machine `docker stop` can fail with "could not kill container: permission denied" (AppArmor again); `broker.py` stops mosquitto from inside the container instead.

### Environment variables (names only)

| Variable | Default | Meaning |
|---|---|---|
| `TRIAGE_CERT_DIR` | `~/.triage-guard/certs` | certificates and keys, outside the repo |
| `TRIAGE_STATE_DIR` | `~/.triage-guard/state` | queue DB, timing logs, rendered broker config (docker must see it: keep it under `$HOME`) |
| `TRIAGE_MQTT_HOST` | `localhost` | must match the broker certificate (`localhost`, `127.0.0.1`) |
| `TRIAGE_MQTT_PORT` | `8884` | broker TLS port (8883 was already used on the dev machine) |
| `TRIAGE_DASHBOARD_PORT` | `8090` | dashboard web page |
| `TRIAGE_VEHICLE_ID` | `ego-01` | topic suffix |
| `TRIAGE_BROKER` | `docker` if available | `docker` or `native` |
| `TRIAGE_PYTHON` | `python3` | Python used by `run_demo.sh` |

### Commands

```bash
cd experimental/notification
python3 -m venv ~/.venvs/triage-notif && ~/.venvs/triage-notif/bin/pip install -r requirements.txt
export TRIAGE_PYTHON=~/.venvs/triage-notif/bin/python

./make_certs.sh                 # once; --force to regenerate
./run_demo.sh                   # broker + dashboard + one alert + ack, then stops everything
./run_demo.sh --keep            # same, then open http://127.0.0.1:8090/  (Ctrl-C or kill to stop)
./run_demo.sh --events 20       # 20 events, latency summary
```

Separately (three terminals):

```bash
$TRIAGE_PYTHON broker.py            # mosquitto TLS on 127.0.0.1:8884
$TRIAGE_PYTHON dashboard.py         # http://127.0.0.1:8090/  (/api/alerts, /healthz, /events)
$TRIAGE_PYTHON notifier.py --case C1   # one alert from gate scenario C1, waits for the ack
$TRIAGE_PYTHON timing.py ~/.triage-guard/state/timing.jsonl   # latency summary
```

### Try it
1. `./run_demo.sh --keep`, open http://127.0.0.1:8090/: one row, label `cardiac_rhythm`, Ack `sent (1)`.
2. With nothing running, `$TRIAGE_PYTHON notifier.py --wait 3` prints `NOT DELIVERED: still queued in ~/.triage-guard/state/alerts.sqlite`. Start `broker.py` and `dashboard.py`, run `notifier.py` again: both alerts reach the dashboard (the old one comes from the disk queue), each shown once.

### From the gate (integration)

```python
sys.path.insert(0, "experimental/notification")
from notifier import Notifier
notifier = Notifier.from_env().start()            # once at start-up
...
d = decide(obs)                                   # every loop
event_id = notifier.notify(d, position=carla_xy, at_ms=obs.time_ms)   # safe to call every loop
notifier.status(event_id)   # {'state': 'queued'|'published'|'acked', 'delivered': bool, 'last_error': ...}
```

An event stays open until a decision with `capacity == 'responsive'` or `notifier.close_event()`. A decision that is only briefly not eligible (stale evidence) does not open a new event. Pass `event_key=` if the gate has its own event id.

## Failure demos

```bash
$TRIAGE_PYTHON failure_demos.py all      # or one name below
```

| Demo | What it does | Expected result |
|---|---|---|
| `broker_down` | stops the broker, notifies, restarts it | `state=queued`, `last_error=broker_unreachable: connection refused`; after restart `acked`, dashboard shows it once |
| `restart` | process 1 queues an alert with no broker and exits without cleanup (`os._exit`); process 2 opens the same queue | process 2 delivers the **same** `event_id` |
| `wrong_ca` | notifier trusts `rogue-ca.crt` | `tls_refused: server certificate not trusted (self-signed certificate in certificate chain)`, `attempts=0`; with the right CA it is delivered |
| `wrong_cert` | notifier shows a client cert from a rogue CA | broker log `certificate verify failed`; alert stays `queued` |
| `plaintext` | plain MQTT to the TLS port | no CONNACK; config has one TLS listener only |
| `net_cut` | notifier goes through a TCP proxy; the proxy drops every connection | `link_down: connection closed during TLS handshake`, queued; delivered after the proxy is restored |
| `net_freeze` | `docker pause` of the broker (TCP open, nothing answers) | not delivered while frozen, re-sent with backoff, acked after `unpause` |

### Real network cut with iptables (needs root, not run by us)

No passwordless sudo on the dev machine, so the cut above uses a proxy and `docker pause`. To run the real one:

```bash
./run_demo.sh --keep                                                    # terminal 1
sudo iptables -I OUTPUT -o lo -p tcp --dport 8884 -j DROP              # terminal 2: cut
$TRIAGE_PYTHON notifier.py --wait 60                                    # prints NOT DELIVERED states every 2 s
sudo iptables -D OUTPUT -o lo -p tcp --dport 8884 -j DROP              # restore while it waits
# expected: within a few seconds the notifier prints DELIVERED (acked); the dashboard shows the alert once
```

The rule drops packets to the broker port on loopback, so the dashboard is cut too. Both reconnect after the rule is removed. Check that the rule is gone with `sudo iptables -S OUTPUT`.

## Tests and evaluation

```bash
python3 -m pytest -q tests/test_notification.py                          # 30 unit tests, no broker, no paho
$TRIAGE_PYTHON -m pytest -q tests/test_notification_integration.py       # 9 tests, real mosquitto + mTLS on a free port
```

The integration tests skip cleanly when paho-mqtt, openssl or a broker backend is missing. They create their own certificates under `~/.triage-guard/test-runs/` and delete them.

Measured on the dev laptop (broker in docker, everything on loopback, `./run_demo.sh --events 20`):

| Stage | median | p95 | max |
|---|---|---|---|
| request → published | 11.4 ms | 12.6 ms | 22.3 ms |
| published → ack | 0.61 ms | 0.73 ms | 0.82 ms |
| request → ack | 11.8 ms | 13.4 ms | 22.6 ms |

request → published is mostly the worker's 10 ms network-loop tick. These numbers are loopback only; a cellular link will dominate.

## Limits
- One broker, one dashboard, all on one machine. No real cellular network, no real EMS.
- The gate's `X4_NO_NETWORK` case sets both eligibility flags to false, so with the current gate an alert is never queued while the network is down (see "Points for the gate" below).
- No message expiry: an un-acked alert is retried forever (cap 60 s).
- The dashboard acks automatically; there is no human in the loop.
- Test certificates (EC P-256, CA 365 days, leaves 90 days). No revocation.

## Points for the gate (`src/triage_guard_cr01.py`)
- `decide()` folds `network_available` into `contact_submission_eligible` / `ems_submission_eligible`. Store-and-forward needs the opposite: eligibility should mean consent + authorization, and connectivity should be handled by this module (queue now, send when back). Proposal: keep `network_available` only in `notification_status`.
- `CR01Decision` has no event id. The notifier opens one event per incapacity episode; a gate-side episode id passed as `event_key` would be clearer.

## Disclosures

| Item | License | Use |
|---|---|---|
| [paho-mqtt](https://github.com/eclipse-paho/paho.mqtt.python) 2.2.0 | EPL-2.0 / EDL-1.0 | MQTT client |
| [Eclipse Mosquitto](https://mosquitto.org/) 2.x, docker image `eclipse-mosquitto:2` | EPL-2.0 / EDL-1.0 | broker |
| OpenSSL | Apache-2.0 | test certificates |
| Python stdlib (`sqlite3`, `ssl`, `http.server`) | PSF | queue, TLS, dashboard |
