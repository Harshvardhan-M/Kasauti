"""WER, CER, code-mix-aware error attribution, cpWER and DER, implemented from first principles.

All metrics return raw error counts alongside the rate so that corpus-level scores can be
micro-averaged (sum errors / sum reference words) instead of averaging per-file ratios, which
over-weights short files.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .textnorm import script_of

MATCH, SUB, DEL, INS = 0, 1, 2, 3


# ----------------------------------------------------------------------------- edit distance
def edit_distance(a: list, b: list) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j - 1] + (x != y), prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[-1]


def align(ref: list, hyp: list) -> list[tuple[int, object, object]]:
    """Minimum-edit alignment. Returns [(op, ref_tok|None, hyp_tok|None)].
    Memory is O(len(ref)*len(hyp)) bytes: score long meetings in windows/turns, not as one string."""
    n, m = len(ref), len(hyp)
    bp = [bytearray(m + 1) for _ in range(n + 1)]
    prev = list(range(m + 1))
    for j in range(1, m + 1):
        bp[0][j] = INS
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        bp[i][0] = DEL
        r = ref[i - 1]
        for j in range(1, m + 1):
            if r == hyp[j - 1]:
                c, op = prev[j - 1], MATCH
            else:
                c, op = prev[j - 1] + 1, SUB
            d = prev[j] + 1
            if d < c:
                c, op = d, DEL
            k = cur[j - 1] + 1
            if k < c:
                c, op = k, INS
            cur[j] = c
            bp[i][j] = op
        prev = cur
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        op = bp[i][j]
        if op in (MATCH, SUB):
            ops.append((op, ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif op == DEL:
            ops.append((DEL, ref[i - 1], None)); i -= 1
        else:
            ops.append((INS, None, hyp[j - 1])); j -= 1
    return ops[::-1]


# ----------------------------------------------------------------------------- WER / CER
def wer(ref: list[str], hyp: list[str]) -> dict:
    ops = align(ref, hyp)
    s = sum(o == SUB for o, _, _ in ops)
    d = sum(o == DEL for o, _, _ in ops)
    i = sum(o == INS for o, _, _ in ops)
    n = len(ref)
    return {"n_ref": n, "sub": s, "del": d, "ins": i, "errors": s + d + i,
            "wer": (s + d + i) / n if n else (0.0 if not hyp else float("inf"))}


def cer(ref: list[str], hyp: list[str]) -> dict:
    r, h = list(" ".join(ref)), list(" ".join(hyp))
    e = edit_distance(r, h)
    return {"n_ref": len(r), "errors": e, "cer": e / len(r) if r else (0.0 if not h else float("inf"))}


def wer_by_script(ref: list[str], hyp: list[str]) -> dict[str, dict]:
    """Error attribution per script of the reference token (insertions: hypothesis token).
    For code-mixed speech this shows whether errors concentrate on the English or the Indic side."""
    tot, err = defaultdict(int), defaultdict(int)
    for op, r, h in align(ref, hyp):
        if r is not None:
            tot[script_of(r)] += 1
        if op != MATCH:
            err[script_of(r if r is not None else h)] += 1
    return {k: {"n_ref": tot[k], "errors": err[k], "wer": err[k] / tot[k] if tot[k] else float("nan")}
            for k in sorted(set(tot) | set(err))}


# ----------------------------------------------------------------------------- cpWER
def cpwer(ref_by_spk: dict[str, list[str]], hyp_by_spk: dict[str, list[str]]) -> dict:
    """Concatenated minimum-permutation WER (as used in the CHiME meeting challenges).
    Each speaker's words are concatenated in time order; speakers are matched 1:1 so that total
    word errors are minimal. Unmatched reference speakers count as all-deletions, unmatched
    hypothesis speakers as all-insertions."""
    rk, hk = list(ref_by_spk), list(hyp_by_spk)
    k = max(len(rk), len(hk), 1)
    cost = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            a = ref_by_spk[rk[i]] if i < len(rk) else []
            b = hyp_by_spk[hk[j]] if j < len(hk) else []
            cost[i, j] = edit_distance(a, b)
    rows, cols = linear_sum_assignment(cost)
    n_ref = sum(len(v) for v in ref_by_spk.values())
    errors = int(cost[rows, cols].sum())
    mapping = {rk[i]: (hk[j] if j < len(hk) else None) for i, j in zip(rows, cols) if i < len(rk)}
    return {"n_ref": n_ref, "errors": errors, "cpwer": errors / n_ref if n_ref else float("nan"), "mapping": mapping}


# ----------------------------------------------------------------------------- DER
def der(ref_turns, hyp_turns, *, collar: float = 0.0, skip_overlap: bool = False,
        frame: float = 0.01, uem: tuple[float, float] | None = None) -> dict:
    """Frame-based Diarization Error Rate = (missed + false alarm + speaker confusion) / reference speech.
    Optimal one-to-one speaker mapping (Hungarian). `collar` forgives +-collar seconds around every
    reference boundary (NIST uses 0.25). Overlapped speech is scored unless `skip_overlap`.
    Turns are objects with .start/.end/.speaker."""
    allt = list(ref_turns) + list(hyp_turns)
    if not ref_turns:
        return {"der": float("nan"), "ref_speech": 0.0, "missed": 0.0, "false_alarm": 0.0, "confusion": 0.0}
    t0, t1 = uem if uem else (0.0, max(t.end for t in allt))
    n = max(int(math.ceil((t1 - t0) / frame)), 1)

    def to_mat(turns):
        spk = sorted({t.speaker for t in turns})
        idx = {s: i for i, s in enumerate(spk)}
        m = np.zeros((len(spk), n), dtype=bool)
        for t in turns:
            a, b = int(round((t.start - t0) / frame)), int(round((t.end - t0) / frame))
            m[idx[t.speaker], max(a, 0):min(b, n)] = True
        return m

    R, H = to_mat(ref_turns), to_mat(hyp_turns)
    score = np.ones(n, dtype=bool)
    if collar > 0:
        c = int(round(collar / frame))
        for t in ref_turns:
            for b in (t.start, t.end):
                k = int(round((b - t0) / frame))
                score[max(k - c, 0):max(k + c, 0)] = False
    if skip_overlap:
        score &= R.sum(0) <= 1
    Rs, Hs = R[:, score].astype(np.int32), H[:, score].astype(np.int32)
    nref, nhyp = Rs.sum(0), Hs.sum(0)
    ncorrect = np.zeros(Rs.shape[1], dtype=np.int32)
    if Rs.shape[0] and Hs.shape[0]:
        co = Rs @ Hs.T
        rows, cols = linear_sum_assignment(-co)
        for i, j in zip(rows, cols):
            ncorrect += Rs[i] & Hs[j]
    total = float(nref.sum())
    miss = float(np.maximum(nref - nhyp, 0).sum())
    fa = float(np.maximum(nhyp - nref, 0).sum())
    conf = float((np.minimum(nref, nhyp) - ncorrect).sum())
    f = frame
    return {"der": (miss + fa + conf) / total if total else float("nan"), "ref_speech": total * f,
            "missed": miss * f, "false_alarm": fa * f, "confusion": conf * f}


# ----------------------------------------------------------------------------- statistics
def bootstrap_ci(errors: list[float], n_ref: list[float], B: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Micro-averaged rate and percentile bootstrap CI, resampling *files* (not words)."""
    e, n = np.asarray(errors, float), np.asarray(n_ref, float)
    rate = e.sum() / n.sum() if n.sum() else float("nan")
    if len(e) < 2:
        return rate, rate, rate
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(e), size=(B, len(e)))
    s = e[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return rate, float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))


def paired_bootstrap_delta(err_a, err_b, n_ref, B: int = 1000, seed: int = 0, alpha: float = 0.05):
    """rate(A) - rate(B) on the same files, with CI. Negative => A better. CI excluding 0 => the gap is
    unlikely to be file-sampling noise."""
    a, b, n = (np.asarray(v, float) for v in (err_a, err_b, n_ref))
    d = a.sum() / n.sum() - b.sum() / n.sum()
    if len(a) < 2:
        return d, d, d
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    s = (a[idx].sum(1) - b[idx].sum(1)) / np.maximum(n[idx].sum(1), 1)
    return float(d), float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))
