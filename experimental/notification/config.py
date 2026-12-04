"""Paths and settings, read from environment variables (names only, no secrets here).

TRIAGE_CERT_DIR    certificates and keys (default ~/.triage-guard/certs, outside the repo)
TRIAGE_STATE_DIR   queue database, timing logs, rendered broker config (default ~/.triage-guard/state)
TRIAGE_MQTT_HOST   broker host (default localhost; must match the server certificate)
TRIAGE_MQTT_PORT   broker TLS port (default 8884; 8883 is often taken by another broker)
TRIAGE_VEHICLE_ID  vehicle id used in topics (default ego-01)
TRIAGE_DASHBOARD_PORT  dashboard web page port (default 8090)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))


def cert_dir() -> str:
    return os.path.expanduser(os.environ.get("TRIAGE_CERT_DIR", "~/.triage-guard/certs"))


def state_dir() -> str:
    return os.path.expanduser(os.environ.get("TRIAGE_STATE_DIR", "~/.triage-guard/state"))


def mqtt_host() -> str:
    return os.environ.get("TRIAGE_MQTT_HOST", "localhost")


def mqtt_port() -> int:
    return int(os.environ.get("TRIAGE_MQTT_PORT", "8884"))


def vehicle_id() -> str:
    return os.environ.get("TRIAGE_VEHICLE_ID", "ego-01")


def dashboard_port() -> int:
    return int(os.environ.get("TRIAGE_DASHBOARD_PORT", "8090"))


@dataclass(frozen=True)
class TLSFiles:
    ca: str
    cert: str | None = None
    key: str | None = None

    @classmethod
    def for_client(cls, name: str, directory: str | None = None) -> "TLSFiles":
        """name: 'vehicle' (publisher) or 'dashboard'. Uses mutual TLS when the client pair exists."""
        d = directory or cert_dir()
        cert, key = os.path.join(d, f"{name}.crt"), os.path.join(d, f"{name}.key")
        if os.path.exists(cert) and os.path.exists(key):
            return cls(os.path.join(d, "ca.crt"), cert, key)
        return cls(os.path.join(d, "ca.crt"))


def ensure_outside_repo(path: str) -> None:
    """Refuse to keep keys inside the project tree."""
    repo = os.path.dirname(os.path.dirname(HERE))
    p = os.path.realpath(path)
    if p == os.path.realpath(repo) or p.startswith(os.path.realpath(repo) + os.sep):
        raise SystemExit(f"refusing to use {path}: certificates and keys must live outside the repo")
