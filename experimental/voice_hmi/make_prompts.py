"""Build the voice prompt audio files: car alert chime + spoken sentence.

Prompts are rendered ONCE, offline, into WAV files that the HMI plays with
``aplay``. Nothing is synthesised at alert time, so playback starts at once,
its length is fixed (the echo guard stays valid) and the vehicle does not
run the TTS engine.

Speech comes from Piper (https://github.com/OHF-Voice/piper1-gpl,
GPL-3.0-or-later). Piper is only a build-time tool here; the rendered audio
is not part of Piper. Each voice model has its own licence: see its
MODEL_CARD on https://huggingface.co/rhasspy/piper-voices.
The chime is synthesised below from sine partials (no third-party audio).

    pip install piper-tts
    python -m piper.download_voices --download-dir VOICES en_US-ljspeech-medium fr_FR-siwis-medium
    python experimental/voice_hmi/make_prompts.py --voices-dir VOICES --lang en fr fr+en
    python experimental/voice_hmi/make_prompts.py --chime-only      # just prompts/chime.wav
"""
from __future__ import annotations

import argparse
import io
import os
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_RATE = 22_050

TEXTS = {
    "en": "Driver, are you okay? Please answer out loud.",
    "fr": "Conducteur, est-ce que vous allez bien ? Répondez à voix haute, s'il vous plaît.",
}
DEFAULT_VOICES = {
    "en": "en_US-ljspeech-medium",   # LJSpeech data: public domain
    "fr": "fr_FR-siwis-medium",
}
CHIME_GAP_MS = 350      # silence between chime and speech
LANG_GAP_MS = 500       # silence between two languages in a combined prompt


def _bell(freq: float, ms: int, sr: int, decay_s: float = 0.35) -> np.ndarray:
    t = np.arange(int(sr * ms / 1000)) / sr
    partials = [(1.0, 1.0), (2.0, 0.35), (3.0, 0.12), (4.2, 0.05)]   # bell-like overtones
    sig = sum(a * np.sin(2 * np.pi * freq * k * t) for k, a in partials)
    attack = np.minimum(1.0, t / 0.005)                                # 5 ms, no click
    return sig * attack * np.exp(-t / decay_s)


def chime(sr: int = OUT_RATE) -> np.ndarray:
    """Two rising double-tones, like a dashboard attention chime (~1.3 s)."""
    gap = np.zeros(int(sr * 0.08))
    pair = np.concatenate([_bell(880.0, 220, sr), gap, _bell(1175.0, 420, sr)])
    out = np.concatenate([pair, np.zeros(int(sr * 0.12)), pair])
    return 0.5 * out / np.max(np.abs(out))


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    n = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


def speak(text: str, model_path: str) -> np.ndarray:
    try:                                    # build-time only
        from piper_tts import PiperVoice    # piper-tts >= 1.9
    except ImportError:
        from piper import PiperVoice
    voice = PiperVoice.load(model_path)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w)
    buf.seek(0)
    with wave.open(buf, "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768
    x = _resample(x, sr, OUT_RATE)
    return 0.8 * x / max(np.max(np.abs(x)), 1e-9)


def write_wav(path: str, x: np.ndarray, sr: int = OUT_RATE) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def silence(ms: int) -> np.ndarray:
    return np.zeros(int(OUT_RATE * ms / 1000))


def build(lang: str, voices_dir: str, voices: dict[str, str]) -> np.ndarray:
    parts = [chime(), silence(CHIME_GAP_MS)]
    for i, code in enumerate(lang.split("+")):
        if i:
            parts.append(silence(LANG_GAP_MS))
        parts.append(speak(TEXTS[code], os.path.join(voices_dir, voices[code] + ".onnx")))
    parts.append(silence(100))
    return np.concatenate(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voices-dir", help="folder with the Piper .onnx voices")
    ap.add_argument("--lang", nargs="+", default=["en", "fr", "fr+en"],
                    help="prompts to build: en, fr, or combined like fr+en")
    ap.add_argument("--voice", action="append", default=[], metavar="LANG=NAME",
                    help="override a voice, e.g. fr=fr_FR-tom-medium")
    ap.add_argument("--out", default=os.path.join(HERE, "prompts"))
    ap.add_argument("--chime-only", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    write_wav(os.path.join(a.out, "chime.wav"), chime())
    print("wrote", os.path.join(a.out, "chime.wav"))
    if a.chime_only:
        return
    if not a.voices_dir:
        ap.error("--voices-dir is required unless --chime-only")
    voices = dict(DEFAULT_VOICES)
    for item in a.voice:
        k, v = item.split("=", 1)
        voices[k] = v
    for lang in a.lang:
        x = build(lang, a.voices_dir, voices)
        path = os.path.join(a.out, f"prompt_{lang}.wav")
        write_wav(path, x)
        print(f"wrote {path} ({len(x) / OUT_RATE:.2f} s)")


if __name__ == "__main__":
    main()
