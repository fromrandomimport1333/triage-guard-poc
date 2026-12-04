"""Entry point for the CR01 gate: ask the driver, get a ``DriverResponse``.

Blocking (simple scripts, tests)::

    from experimental.voice_hmi.hmi_trigger import run_prompt
    resp = run_prompt(lang="fr")            # ~5-25 s, returns DriverResponse

Non-blocking (the gate loop keeps running while the driver is asked)::

    p = VoicePrompt(lang="fr+en", log_path="results/voice_hmi_events.jsonl")
    p.start()
    while ...:                               # gate loop
        resp = p.poll()                      # None until finished
        if resp is not None: ...
    p.cancel()                               # e.g. the event cleared

Clock: ``DriverResponse.at_ms`` is ``time.monotonic()`` in ms by default. If
the gate uses another clock, pass ``gate_clock`` (a function returning the
gate's ms) and ``at_ms`` is converted. The gate trusts a response for only
``MAX_EVIDENCE_AGE_MS`` (1.5 s): read it at once, or ask again.

Fail-safe: any internal error, missing microphone or failed prompt playback
gives ``unknown`` with ``valid=False``. It never gives ``no_response``.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Callable, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(os.path.dirname(HERE))):
    if p not in sys.path:
        sys.path.insert(0, p)

from voice_hmi import PROMPT_TEXT, SOURCE_ID, VoiceResult  # noqa: E402
from voice_hmi_prototype import (  # noqa: E402
    PROMPT_DIR, EventLog, now_ms, prompt_wav, run_live)
from src.triage_guard_cr01 import DriverResponse  # noqa: E402

Runner = Callable[..., VoiceResult]


def _to_response(r: VoiceResult, offset_ms: int) -> DriverResponse:
    return DriverResponse(r.state, SOURCE_ID, int(r.at_ms + offset_ms), valid=r.state != "unknown")


class VoicePrompt:
    """One driver check, run on a background thread."""

    def __init__(self, lang: str = "en", device: Optional[str] = None, calibrate_ms: int = 1000,
                 log_path: Optional[str] = None, prompt_dir: str = PROMPT_DIR,
                 gate_clock: Optional[Callable[[], int]] = None,
                 runner: Optional[Runner] = None) -> None:
        self.lang = lang
        self.device = device
        self.calibrate_ms = calibrate_ms
        self.wav = prompt_wav(lang, prompt_dir)
        self.log = EventLog(log_path)
        self._gate_clock = gate_clock
        self._runner = runner or run_live
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.result: Optional[VoiceResult] = None
        self.response: Optional[DriverResponse] = None

    def start(self) -> "VoicePrompt":
        if self._thread is not None:
            raise RuntimeError("VoicePrompt already started; create a new one to ask again")
        offset = (self._gate_clock() - now_ms()) if self._gate_clock else 0
        self._thread = threading.Thread(target=self._run, args=(offset,), daemon=True)
        self._thread.start()
        return self

    def _run(self, offset_ms: int) -> None:
        try:
            r = self._runner(PROMPT_TEXT, self.calibrate_ms, self.device, self.wav,
                             on_event=self.log, stop=self._stop)
            if r is None:
                r = VoiceResult("unknown", now_ms(), "no_result", 0)
        except BaseException as e:          # incl. SystemExit from a missing arecord
            r = VoiceResult("unknown", now_ms(), f"hmi_error:{type(e).__name__}", 0)
            self.log("result", r.at_ms, state=r.state, reason=r.reason, attempts=0, speech_ms=0)
        self.result = r
        self.response = _to_response(r, offset_ms)
        self._done.set()

    def poll(self) -> Optional[DriverResponse]:
        return self.response if self._done.is_set() else None

    def wait(self, timeout_s: Optional[float] = None) -> Optional[DriverResponse]:
        self._done.wait(timeout_s)
        return self.poll()

    def cancel(self) -> None:
        self._stop.set()

    @property
    def done(self) -> bool:
        return self._done.is_set()


def run_prompt(lang: str = "en", device: Optional[str] = None, timeout_s: float = 60.0,
               **kw) -> DriverResponse:
    """Ask the driver and block until there is an answer, a no-answer, or a fault."""
    p = VoicePrompt(lang=lang, device=device, **kw).start()
    resp = p.wait(timeout_s)
    if resp is None:                      # should not happen: the session has its own limits
        p.cancel()
        resp = p.wait(5.0) or DriverResponse("unknown", SOURCE_ID, now_ms(), valid=False)
    return resp
