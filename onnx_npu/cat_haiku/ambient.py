"""
Procedural ambient music for Cat Haiku — numpy only (no pyo / fluidsynth / soundfonts, which don't
install cleanly on Windows ARM64).

Layers: slow detuned pads on a scale-based chord progression, sparse pentatonic bells, filtered
"wind" noise, an optional cat purr, and a synthetic stereo reverb. Fully deterministic per seed.

  from ambient import render_ambient
  render_ambient("music.wav", duration=16, key="D", scale="major_pentatonic", tempo=64,
                 brightness=0.5, purr=True, seed=42)

  python ambient.py out.wav --duration 16 --key D --scale hirajoshi --purr
"""
import argparse
import wave

import numpy as np

SR = 44100
SCALES = {
    "major_pentatonic": [0, 2, 4, 7, 9],
    "minor_pentatonic": [0, 3, 5, 7, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "aeolian": [0, 2, 3, 5, 7, 8, 10],
    "in_sen": [0, 1, 5, 7, 10],      # Japanese, melancholic
    "hirajoshi": [0, 2, 3, 7, 8],    # Japanese, koto-like
}
NOTES = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5, "F#": 6, "GB": 6,
         "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}
PROGRESSIONS = [[0, 3, 4, 2], [0, 4, 2, 3], [0, 2, 3, 1], [0, 3, 1, 4]]  # in scale steps


def midi_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=float) - 69.0) / 12.0)


def scale_note(root_midi, scale, step):
    """MIDI note of scale degree `step` (may exceed one octave or be negative)."""
    n = len(scale)
    octave, idx = divmod(step, n)
    return root_midi + 12 * octave + scale[idx]


def envelope(n, attack, release, sr=SR):
    e = np.ones(n)
    na = min(int(attack * sr), n)
    nr = min(int(release * sr), n - na)
    if na > 0:
        e[:na] = np.sin(np.linspace(0, np.pi / 2, na)) ** 2
    if nr > 0:
        e[n - nr:] *= np.cos(np.linspace(0, np.pi / 2, nr)) ** 2
    return e


def spectral_filter(x, lo=None, hi=None, sr=SR):
    """Zero-phase band filter via FFT with smooth (raised-cosine) edges."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    g = np.ones_like(f)
    if hi is not None:
        g *= np.clip(1 - (f - hi) / (0.5 * hi), 0, 1) ** 2
    if lo is not None:
        g *= np.clip((f - 0.5 * lo) / (0.5 * lo), 0, 1) ** 2
    return np.fft.irfft(X * g, n=len(x))


def pad_voice(freq, n, brightness, rng, detune_cents=7.0, sr=SR):
    t = np.arange(n) / sr
    out = np.zeros(n)
    vib = 1 + 0.002 * np.sin(2 * np.pi * rng.uniform(0.15, 0.3) * t + rng.uniform(0, 6.28))
    rolloff = 2.2 - 1.2 * brightness  # higher = darker
    for cents in (-detune_cents, 0.0, detune_cents):
        f0 = freq * 2 ** (cents / 1200)
        for k in range(1, 7):
            if f0 * k > 6000:
                break
            phase = 2 * np.pi * np.cumsum(np.full(n, f0 * k) * vib) / sr + rng.uniform(0, 6.28)
            out += np.sin(phase) / k ** rolloff
    return out / 3


def bell(freq, n, brightness, sr=SR):
    t = np.arange(n) / sr
    partials = [(1.0, 1.0, 2.6), (2.01, 0.45, 1.6), (3.0, 0.2, 0.9), (4.17, 0.12 * (0.5 + brightness), 0.5)]
    out = np.zeros(n)
    for ratio, amp, decay in partials:
        out += amp * np.sin(2 * np.pi * freq * ratio * t) * np.exp(-t / decay)
    att = min(int(0.006 * sr), n)
    out[:att] *= np.linspace(0, 1, att)
    return out


def purr_layer(n, rng, sr=SR):
    """Low rumble amplitude-modulated at ~25 Hz, in slow breaths."""
    t = np.arange(n) / sr
    noise = spectral_filter(rng.standard_normal(n), lo=40, hi=260)
    rate = rng.uniform(23, 27)
    am = (0.5 + 0.5 * np.sin(2 * np.pi * rate * t)) ** 3
    breath_period = rng.uniform(2.4, 3.0)
    breath = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * np.pi * t / breath_period)) ** 1.5
    return noise * am * breath


def reverb(x, rt60, sr, rng, wet=0.35):
    n_ir = int(rt60 * sr)
    t = np.arange(n_ir) / sr
    ir = rng.standard_normal(n_ir) * np.exp(-6.9 * t / rt60)
    ir = spectral_filter(ir, hi=5000)
    ir[: int(0.012 * sr)] = 0  # pre-delay
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
    size = 1 << int(np.ceil(np.log2(len(x) + n_ir)))
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[: len(x)]
    return (1 - wet) * x + wet * y * 0.9


def render_ambient(path, duration=16.0, key="D", scale="major_pentatonic", tempo=64,
                   brightness=0.5, purr=False, seed=0, sr=SR):
    rng = np.random.default_rng(seed)
    sc = SCALES.get(scale, SCALES["major_pentatonic"])
    root = 48 + NOTES.get(str(key).upper().replace("♭", "B"), 2)  # pads around C3..B3
    total = int((duration + 3.0) * sr)  # extra tail for release/reverb, trimmed later
    L = np.zeros(total)
    R = np.zeros(total)
    beat = 60.0 / max(40, min(100, tempo))
    chord_len = 8 * beat  # two bars of 4/4

    # --- pads ---
    prog = PROGRESSIONS[rng.integers(len(PROGRESSIONS))]
    t0, ci = 0.0, 0
    while t0 < duration:
        deg = prog[ci % len(prog)]
        notes = [scale_note(root, sc, deg + s) for s in (0, 2, 4)] + [scale_note(root - 12, sc, deg)]
        start = int(t0 * sr)
        n = min(int((chord_len + 2.5) * sr), total - start)
        env = envelope(n, attack=1.8, release=2.5)
        for j, m in enumerate(notes):
            v = pad_voice(midi_hz(m), n, brightness, rng) * env * (0.16 if j < 3 else 0.12)
            pan = 0.5 + 0.25 * (j - 1.5) / 1.5
            L[start:start + n] += v * (1 - pan)
            R[start:start + n] += v * pan
        t0 += chord_len
        ci += 1

    # --- sparse bells (random walk on the scale, octave 5) ---
    step = len(sc) * 2 + rng.integers(0, len(sc))
    t, run = 1.5 * beat, 0
    while t < duration - 1.0:
        if rng.random() < 0.42 and run < 3:
            step = int(np.clip(step + rng.choice([-2, -1, 1, 2, 0]), len(sc), len(sc) * 3))
            m = scale_note(root + 12, sc, step)
            start = int(t * sr)
            n = min(int(3.5 * sr), total - start)
            v = bell(midi_hz(m), n, brightness) * 0.11 * rng.uniform(0.7, 1.0)
            pan = rng.uniform(0.25, 0.75)
            L[start:start + n] += v * (1 - pan)
            R[start:start + n] += v * pan
            run += 1
        else:
            run = 0
        t += beat * rng.choice([1, 1, 2])

    # --- wind ---
    tt = np.arange(total) / sr
    for ch, buf in ((0, L), (1, R)):
        w = spectral_filter(rng.standard_normal(total), lo=200, hi=1400 + 1800 * brightness)
        lfo = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.05, 0.11) * tt + rng.uniform(0, 6.28))
        buf += w * lfo * 0.018

    # --- purr ---
    if purr:
        p = purr_layer(total, rng) * 0.10
        L += p
        R += p

    # --- reverb, trim, fades, normalise ---
    L = reverb(L, 2.8, sr, rng)
    R = reverb(R, 2.8, sr, rng)
    n_out = int(duration * sr)
    stereo = np.stack([L[:n_out], R[:n_out]], axis=1)
    fade = np.ones(n_out)
    fi, fo = int(1.2 * sr), int(2.0 * sr)
    fade[:fi] = np.linspace(0, 1, fi) ** 2
    fade[-fo:] = np.linspace(1, 0, fo) ** 2
    stereo *= fade[:, None]
    stereo /= (np.max(np.abs(stereo)) + 1e-9) / 0.7  # gentle level, -3 dBFS peak

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(stereo, -1, 1) * 32767).astype("<i2").tobytes())
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--duration", type=float, default=16)
    ap.add_argument("--key", default="D")
    ap.add_argument("--scale", default="major_pentatonic", choices=sorted(SCALES))
    ap.add_argument("--tempo", type=int, default=64)
    ap.add_argument("--brightness", type=float, default=0.5)
    ap.add_argument("--purr", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    render_ambient(a.out, a.duration, a.key, a.scale, a.tempo, a.brightness, a.purr, a.seed)
    print("wrote", a.out)
