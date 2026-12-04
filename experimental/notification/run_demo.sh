#!/usr/bin/env bash
# Start broker (TLS) + mock dashboard, send one demo alert, wait for the ack, stop.
#   ./run_demo.sh            one alert
#   ./run_demo.sh --keep     keep broker + dashboard running (http://127.0.0.1:${TRIAGE_DASHBOARD_PORT:-8090}/)
#   ./run_demo.sh --events 20
# Python with paho-mqtt: $TRIAGE_PYTHON (default python3).
set -euo pipefail
cd "$(dirname "$0")"
PY="${TRIAGE_PYTHON:-python3}"
if ! "$PY" -c "import paho.mqtt" 2>/dev/null; then
  echo "paho-mqtt missing for $PY. Install: $PY -m pip install -r requirements.txt (or set TRIAGE_PYTHON to a venv python)" >&2
  exit 1
fi
[[ -f "${TRIAGE_CERT_DIR:-$HOME/.triage-guard/certs}/ca.crt" ]] || ./make_certs.sh
exec "$PY" run_demo.py "$@"
