"""
Narration (text-to-speech), the narration track, music bed with ducking, final mux, SRT captions.

TTS backends (--tts):
  sapi    Windows built-in voices via PowerShell System.Speech (offline, nothing to install)
  piper   Piper neural TTS: set SHOTKIT_PIPER=<piper.exe> (or pip install piper-tts) and
          SHOTKIT_PIPER_MODEL=<voice.onnx> (e.g. en_US-lessac-medium.onnx from the Piper voices repo)
  silent  no voice; scene length estimated at ~155 words/min (pipeline tests, music-only videos)
  auto    sapi on Windows, else silent
Each backend runs as its own process, so nothing stays in RAM afterwards.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import wave

import numpy as np

from renderers.common import CH

SR = 48000


# ------------------------------------------------------------------ TTS
def _sapi(text, out, voice=None, rate=0):
    txt = out + ".txt"
    with open(txt, "w", encoding="utf-8") as f:
        f.write(text)
    q = lambda p: os.path.abspath(p).replace("'", "''")  # noqa: E731  (PowerShell single-quote escape)
    ps = ["Add-Type -AssemblyName System.Speech",
          "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer"]
    if voice:
        ps.append(f"$s.SelectVoice('{voice.replace(chr(39), chr(39) * 2)}')")
    ps += [f"$s.Rate = {int(rate)}",
           f"$t = [IO.File]::ReadAllText('{q(txt)}', [Text.Encoding]::UTF8)",
           f"$s.SetOutputToWaveFile('{q(out)}')",
           "$s.Speak($t)", "$s.Dispose()"]
    script = out + ".ps1"
    with open(script, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(ps))
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"SAPI TTS failed: {r.stderr.strip()[-400:]}")


def _piper(text, out, voice=None, rate=0):
    model = voice or os.environ.get("SHOTKIT_PIPER_MODEL")
    if not model:
        raise RuntimeError("piper: set SHOTKIT_PIPER_MODEL=<voice.onnx> or pass --voice <voice.onnx>")
    exe = os.environ.get("SHOTKIT_PIPER") or shutil.which("piper")
    cmd = ([exe] if exe else [sys.executable, "-m", "piper"]) + ["--model", model, "--output_file", out]
    if rate:
        cmd += ["--length_scale", f"{max(0.5, 1.0 - rate * 0.05):.2f}"]  # rate -10..10 like SAPI
    r = subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"piper failed: {r.stderr.strip()[-400:]}")


def _silent(text, out, voice=None, rate=0):
    words = max(1, len(text.split()))
    write_wav(out, np.zeros(int(SR * (words / 2.6 + 0.3)), np.int16))


BACKENDS = {"sapi": _sapi, "piper": _piper, "silent": _silent}


def pick_backend(name):
    if name == "auto":
        return "sapi" if os.name == "nt" else "silent"
    if name not in BACKENDS:
        raise SystemExit(f"--tts must be one of auto, {', '.join(BACKENDS)}")
    return name


def write_wav(path, samples, sr=SR, channels=1):
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(samples, np.int16).tobytes())


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2, path
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        return a.reshape(-1, w.getnchannels())[:, 0].copy(), w.getframerate()


def speak(text, tts_dir, backend, voice=None, rate=0, log=print):
    """-> (48 kHz mono wav path, seconds). Cached by text + voice."""
    os.makedirs(tts_dir, exist_ok=True)
    key = hashlib.sha1(f"{backend}|{voice}|{rate}|{text}".encode()).hexdigest()[:14]
    final = os.path.join(tts_dir, f"{key}.wav")
    if not os.path.exists(final):
        raw = os.path.join(tts_dir, f"{key}_raw.wav")
        BACKENDS[backend](text, raw, voice, rate)
        # 48 kHz mono, trim leading/trailing silence the engines add
        CH.ff("-i", raw, "-af", "silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
              "silenceremove=start_periods=1:start_threshold=-50dB,areverse" if backend != "silent" else "anull",
              "-ar", SR, "-ac", 1, "-c:a", "pcm_s16le", final)
        for p in (raw, raw + ".txt", raw + ".ps1"):
            if os.path.exists(p):
                os.remove(p)
    a, sr = read_wav(final)
    return final, len(a) / sr


# ------------------------------------------------------------------ tracks
def narration_track(items, total, out):
    """items = [(wav, start_seconds)] -> one mono 48k track of `total` seconds."""
    track = np.zeros(int(total * SR) + SR, np.int32)
    for wav, start in items:
        a, _ = read_wav(wav)
        i = int(start * SR)
        n = min(len(a), len(track) - i)
        if n > 0:
            track[i:i + n] += a[:n]
    write_wav(out, np.clip(track[:int(total * SR)], -32768, 32767).astype(np.int16))
    return out


def mux(video, narration, music, out, total, music_volume=0.45, has_voice=True):
    """Video + narration + music; music ducks (sidechain compression) under the voice."""
    fmt = "aformat=sample_rates=48000:channel_layouts=stereo"
    if music and has_voice:
        graph = (f"[2:a]{fmt},volume={music_volume}[m];[1:a]{fmt},asplit=2[sc][vo];"
                 f"[m][sc]sidechaincompress=threshold=0.02:ratio=10:attack=15:release=450[duck];"
                 f"[duck][vo]amix=inputs=2:normalize=0:duration=longest,alimiter=limit=0.95[a]")
        ins = ["-i", narration, "-i", music]
    elif music:
        graph, ins = f"[1:a]{fmt},volume={music_volume * 1.6}[a]", ["-i", music]
    else:
        graph, ins = f"[1:a]{fmt}[a]", ["-i", narration]
    CH.ff("-i", video, *ins, "-filter_complex", graph, "-map", "0:v", "-map", "[a]",
          "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}", "-movflags", "+faststart", out)
    return out


def srt(entries, out):
    """entries = [(start, end, text)]"""
    def ts(t):
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    with open(out, "w", encoding="utf-8") as f:
        for i, (a, b, t) in enumerate(entries, 1):
            f.write(f"{i}\n{ts(a)} --> {ts(b)}\n{t}\n\n")
    return out
