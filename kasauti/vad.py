"""Voice activity detection, silence trimming and timestamp remapping.

`energy_vad` is a dependency-free adaptive-threshold baseline. `SileroVAD` wraps the
neural Silero VAD (optional dependency) behind the same interface, so the two can be
compared in `bench` like any other pipeline component.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np

Segment = tuple[float, float]


@dataclass
class VADConfig:
    frame_ms: float = 30.0
    hop_ms: float = 10.0
    margin_db: float = 9.0          # speech must exceed estimated noise floor by this much
    floor_percentile: float = 10.0  # noise floor = this percentile of frame energy
    abs_floor_db: float = -55.0     # never call anything below this speech
    min_speech_ms: float = 200.0
    min_silence_ms: float = 300.0   # gaps shorter than this are bridged
    pad_ms: float = 100.0


def _frame_db(x: np.ndarray, sr: int, cfg: VADConfig) -> np.ndarray:
    fl, hop = int(sr * cfg.frame_ms / 1000), int(sr * cfg.hop_ms / 1000)
    if len(x) < fl:
        x = np.pad(x, (0, fl - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, fl)[::hop]
    return 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def energy_vad(x: np.ndarray, sr: int, cfg: VADConfig | None = None) -> list[Segment]:
    cfg = cfg or VADConfig()
    db = _frame_db(x, sr, cfg)
    hop_s = cfg.hop_ms / 1000
    floor, top = np.percentile(db, cfg.floor_percentile), np.percentile(db, 95)
    if top < cfg.abs_floor_db:
        return []
    if top - floor < cfg.margin_db:
        # No contrast: either all silence/noise or continuous speech. Decide by absolute level.
        return [(0.0, len(x) / sr)] if top > cfg.abs_floor_db + 20 else []
    thr = max(floor + cfg.margin_db, cfg.abs_floor_db)
    runs = _runs(db > thr)
    # bridge short gaps
    gap = int(cfg.min_silence_ms / cfg.hop_ms)
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] < gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    min_len = int(cfg.min_speech_ms / cfg.hop_ms)
    dur = len(x) / sr
    pad = cfg.pad_ms / 1000
    segs = [(max(0.0, a * hop_s - pad), min(dur, b * hop_s + cfg.frame_ms / 1000 + pad)) for a, b in merged if b - a >= min_len]
    out: list[Segment] = []
    for s, e in segs:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


class SileroVAD:
    """Neural VAD (pip install silero-vad). Same call signature as `energy_vad`."""

    def __init__(self, threshold: float = 0.5, min_speech_ms: int = 200, min_silence_ms: int = 300, pad_ms: int = 100):
        from silero_vad import get_speech_timestamps, load_silero_vad  # lazy

        self._model, self._ts = load_silero_vad(), get_speech_timestamps
        self.kw = dict(threshold=threshold, min_speech_duration_ms=min_speech_ms,
                       min_silence_duration_ms=min_silence_ms, speech_pad_ms=pad_ms)

    def __call__(self, x: np.ndarray, sr: int) -> list[Segment]:
        import torch

        ts = self._ts(torch.from_numpy(x), self._model, sampling_rate=sr, return_seconds=True, **self.kw)
        return [(t["start"], t["end"]) for t in ts]


@dataclass
class TrimMap:
    """Maps the trimmed (silence-removed) timeline back to the original timeline."""

    trim_starts: list[float]
    orig_starts: list[float]
    durs: list[float]

    def to_original(self, t: float) -> float:
        if not self.trim_starts:
            return t
        i = max(0, bisect.bisect_right(self.trim_starts, t) - 1)
        return self.orig_starts[i] + min(max(t - self.trim_starts[i], 0.0), self.durs[i])


def trim_silence(x: np.ndarray, sr: int, segments: list[Segment]) -> tuple[np.ndarray, TrimMap]:
    if not segments:
        return x[:0], TrimMap([], [], [])
    parts, ts, os_, ds, cur = [], [], [], [], 0.0
    for s, e in segments:
        a, b = int(s * sr), int(e * sr)
        parts.append(x[a:b])
        ts.append(cur), os_.append(s), ds.append((b - a) / sr)
        cur += (b - a) / sr
    return np.concatenate(parts), TrimMap(ts, os_, ds)


def frame_f1(pred: list[Segment], ref: list[Segment], dur: float, res: float = 0.01) -> dict:
    """Frame-level precision/recall/F1 of speech detection."""
    n = int(np.ceil(dur / res))

    def mask(segs):
        m = np.zeros(n, bool)
        for s, e in segs:
            m[int(s / res): int(np.ceil(e / res))] = True
        return m

    p, r = mask(pred), mask(ref)
    tp = (p & r).sum()
    prec, rec = tp / max(p.sum(), 1), tp / max(r.sum(), 1)
    return {"precision": float(prec), "recall": float(rec), "f1": float(2 * prec * rec / max(prec + rec, 1e-9))}
