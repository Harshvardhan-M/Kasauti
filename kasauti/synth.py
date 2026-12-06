"""Synthetic multi-speaker "meeting" generator.

IMPORTANT: this is NOT speech. It produces harmonic, syllable-modulated bursts with controllable
overlap, noise (SNR) and reverberation (RT60) plus a ground-truth turn list with Hinglish-style
placeholder text. Its only purpose is to give the harness (VAD, DER, cpWER, bench, API) deterministic
input with exact ground truth so the plumbing can be unit-tested without private audio or model
weights. It says nothing about ASR/diarization model quality.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from .rttm import Turn

WORDS = ["haan", "theek", "hai", "meeting", "kal", "report", "bhej", "dena", "budget", "approve", "ho", "gaya",
         "क्या", "आप", "मैं", "कल", "तक", "भेज", "दूँगा", "deadline", "sprint", "ready", "नहीं", "सब", "ठीक", "client",
         "call", "schedule", "karte", "hain", "team", "update"]


def _voice(f0: float, dur: float, sr: int, rng) -> np.ndarray:
    t = np.arange(int(round(dur * sr))) / sr
    vib = 1 + 0.02 * np.sin(2 * np.pi * 5 * t + rng.uniform(0, 6))
    ph = 2 * np.pi * np.cumsum(f0 * vib) / sr
    sig = sum(np.sin(h * ph) / h for h in range(1, 11))
    syl = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(3, 5) * t + rng.uniform(0, 6))
    env = np.minimum(1, np.minimum(t, dur - t) / 0.03) * (0.25 + 0.75 * syl ** 0.7)
    return (sig * env).astype(np.float32)


def generate_meeting(seed: int = 0, duration: float = 60.0, n_speakers: int = 3, overlap_prob: float = 0.15,
                     snr_db: float = 15.0, rt60: float = 0.0, sr: int = 16000):
    rng = np.random.default_rng(seed)
    x = np.zeros(int(duration * sr), dtype=np.float32)
    turns: list[Turn] = []
    t, last_spk = 0.5, -1
    while t < duration - 3:
        spk = int(rng.choice([s for s in range(n_speakers) if s != last_spk] or [0]))
        d = float(rng.uniform(2.0, 6.0))
        if t + d > duration:
            break
        words = " ".join(rng.choice(WORDS, size=max(2, int(d * 2.5))))
        a, b = int(t * sr), int((t + d) * sr)
        x[a:b] += _voice(110 + 38 * spk, (b - a) / sr, sr, rng)[: b - a] * (0.5 + 0.1 * spk)
        turns.append(Turn(round(t, 3), round(t + d, 3), f"spk{spk}", words))
        last_spk = spk
        t += d + (-rng.uniform(0.3, 1.2) if rng.random() < overlap_prob else rng.uniform(0.4, 1.6))
        t = max(t, turns[-1].start + 0.5)
    if rt60 > 0:
        n = int(rt60 * sr)
        ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / (rt60 * sr))
        ir[0] = 1.0
        x = fftconvolve(x, ir / np.abs(ir).sum() * 4, mode="full")[: len(x)].astype(np.float32)
    sig_p = np.mean(x ** 2) + 1e-12
    noise = rng.standard_normal(len(x)).astype(np.float32)
    noise = np.convolve(noise, np.ones(8) / 8, mode="same")  # slightly low-passed room noise
    x = x + noise * np.sqrt(sig_p / (10 ** (snr_db / 10)) / (np.mean(noise ** 2) + 1e-12))
    x = x / max(np.abs(x).max(), 1e-6) * 0.8
    return x.astype(np.float32), sr, turns
