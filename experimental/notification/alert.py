"""Alert payload, eligibility rule and position input for the emergency notification.

Pure Python, no MQTT import: unit tests run without a broker or paho-mqtt.

Privacy rule: the payload is built from an allowlist. It never carries video,
audio, raw ECG, scores, signal qualities or any medical detail beyond the
event label that the gate already produced.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from typing import Any, Protocol

SCHEMA = "triage-guard.alert"
SCHEMA_VERSION = 1
EVENT_TYPE = "driver_incapacity"
ALERT_TOPIC = "triage/alerts/{vehicle_id}"
ACK_TOPIC = "triage/acks/{vehicle_id}"
MAX_PAYLOAD_BYTES = 1024

# Labels the gate can produce (CR01Decision.medical / .capacity). Anything else -> "unknown".
EVENT_LABELS = ("seizure_like", "cardiac_rhythm", "unknown", "normal")
CAPACITY_STATES = ("corroborated_unresponsive", "uncertain", "responsive")

ALLOWED_KEYS = frozenset({
    "schema", "schema_version", "event_id", "vehicle_id", "event_type", "event_label",
    "capacity_state", "recipients", "event_time_ms", "created_utc", "position",
})
# Key fragments that must never appear anywhere in an alert (checked recursively).
FORBIDDEN_FRAGMENTS = ("video", "audio", "ecg", "frame", "image", "wav", "waveform",
                       "score", "quality", "rationale", "signal", "rhythm_value", "raw")


# --------------------------------------------------------------------------- position
@dataclass(frozen=True)
class Position:
    """Vehicle position. kind='geo' -> (lat, lon) in degrees; kind='xy' -> CARLA map metres."""
    kind: str
    a: float
    b: float

    @classmethod
    def from_value(cls, value: Any) -> "Position":
        if isinstance(value, Position):
            return value
        if isinstance(value, dict):
            if "lat" in value and "lon" in value:
                return cls("geo", float(value["lat"]), float(value["lon"]))
            if "x" in value and "y" in value:
                return cls("xy", float(value["x"]), float(value["y"]))
        if isinstance(value, (tuple, list)) and len(value) == 2:
            # A bare tuple is read as (lat, lon) when it fits, else as CARLA (x, y).
            a, b = float(value[0]), float(value[1])
            if -90 <= a <= 90 and -180 <= b <= 180:
                return cls("geo", a, b)
            return cls("xy", a, b)
        raise ValueError(f"unsupported position value: {value!r}")

    def to_payload(self) -> dict:
        if self.kind == "geo":
            if not (-90 <= self.a <= 90 and -180 <= self.b <= 180):
                raise ValueError("lat/lon out of range")
            return {"kind": "geo", "lat": round(self.a, 5), "lon": round(self.b, 5)}
        if self.kind == "xy":
            return {"kind": "xy", "ref": "carla_map", "x": round(self.a, 2), "y": round(self.b, 2)}
        raise ValueError(f"unknown position kind {self.kind!r}")


class PositionProvider(Protocol):
    def current_position(self) -> Position | None: ...


class StaticPositionProvider:
    """Stub until Karim's CARLA module supplies the ego-vehicle location."""

    def __init__(self, value: Any = (36.8065, 10.1815)):
        self._pos = Position.from_value(value)

    def current_position(self) -> Position:
        return self._pos


# --------------------------------------------------------------------------- eligibility
def _flag(decision: Any, *names: str) -> bool:
    for n in names:
        if hasattr(decision, n):
            return bool(getattr(decision, n))
    return False


def recipients(decision: Any) -> list[str]:
    r = []
    if _flag(decision, "contact_submission_eligible", "contacts_eligible"):
        r.append("trusted_contact")
    if _flag(decision, "ems_submission_eligible", "ems_eligible"):
        r.append("ems")
    return r


def should_notify(decision: Any) -> tuple[bool, str]:
    """True only if the gate made contacts or EMS eligible. Always returns a reason."""
    if decision is None:
        return False, "no_decision"
    r = recipients(decision)
    if r:
        return True, "eligible:" + "+".join(r)
    status = getattr(decision, "notification_status", "unknown")
    capacity = getattr(decision, "capacity", "unknown")
    return False, f"not_eligible:status={status};capacity={capacity}"


# --------------------------------------------------------------------------- payload
def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


def build_alert(decision: Any, position: Any, at_ms: int, vehicle_id: str, event_id: str,
                created_utc: str | None = None) -> dict:
    """Build the minimal alert dict. Raises ValueError if the decision is not eligible."""
    ok, reason = should_notify(decision)
    if not ok:
        raise ValueError(reason)
    label = getattr(decision, "medical", "unknown")
    capacity = getattr(decision, "capacity", "uncertain")
    payload = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "event_id": str(event_id),
        "vehicle_id": str(vehicle_id),
        "event_type": EVENT_TYPE,
        "event_label": label if label in EVENT_LABELS else "unknown",
        "capacity_state": capacity if capacity in CAPACITY_STATES else "uncertain",
        "recipients": recipients(decision),
        "event_time_ms": int(at_ms),
        "created_utc": created_utc or utc_now_iso(),
        "position": Position.from_value(position).to_payload() if position is not None else None,
    }
    validate_alert(payload)
    return payload


def _walk_keys(obj: Any):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_keys(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_keys(v)


def validate_alert(payload: dict) -> None:
    """Raise ValueError if the payload leaves the allowlist or carries forbidden data."""
    extra = set(payload) - ALLOWED_KEYS
    if extra:
        raise ValueError(f"fields not allowed in alert: {sorted(extra)}")
    missing = ALLOWED_KEYS - set(payload)
    if missing:
        raise ValueError(f"missing alert fields: {sorted(missing)}")
    for k in _walk_keys(payload):
        if any(f in k.lower() for f in FORBIDDEN_FRAGMENTS):
            raise ValueError(f"forbidden field in alert: {k}")
    for k, v in payload.items():
        if isinstance(v, (bytes, bytearray)):
            raise ValueError(f"binary data not allowed in alert field {k}")
    if len(encode(payload)) > MAX_PAYLOAD_BYTES:
        raise ValueError("alert larger than MAX_PAYLOAD_BYTES")


def encode(payload: dict) -> bytes:
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
