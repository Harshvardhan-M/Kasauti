"""Latency, cold-start, batching/concurrency and unit-cost profiling.

Cost model (explicit so it can be argued with):
    cost_per_audio_hour = gpu_usd_per_hour * (wall_seconds_to_process_1h_audio / 3600) / utilisation
`utilisation` (0-1) is the fraction of paid GPU time actually busy; serverless/scale-to-zero deployments
approach 1.0 but pay cold-start, always-on instances pay for idle. Pass the real hourly price of the
instance you rent -- nothing here hard-codes a vendor price.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else float("nan")


def measure_cold_start(factory: Callable[[], Callable], warmup_input) -> dict:
    """Time model construction and the first (cold) call separately from steady state."""
    t0 = time.perf_counter()
    fn = factory()
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    fn(warmup_input)
    first_s = time.perf_counter() - t1
    return {"fn": fn, "load_s": load_s, "first_call_s": first_s}


def latency_profile(fn: Callable, inputs: list, audio_seconds: list[float], repeats: int = 3) -> dict:
    lat, rtf = [], []
    for _ in range(repeats):
        for x, d in zip(inputs, audio_seconds):
            t = time.perf_counter()
            fn(x)
            e = time.perf_counter() - t
            lat.append(e); rtf.append(e / d)
    return {"n": len(lat), "p50_s": pct(lat, 50), "p95_s": pct(lat, 95), "mean_rtf": statistics.mean(rtf),
            "p95_rtf": pct(rtf, 95)}


def load_test(fn: Callable, inputs: list, audio_seconds: list[float], concurrency: int, n_requests: int) -> dict:
    """Closed-loop load test: `concurrency` workers issue `n_requests` calls in total."""
    lat: list[float] = []

    def one(i: int) -> float:
        t = time.perf_counter()
        fn(inputs[i % len(inputs)])
        return time.perf_counter() - t

    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as ex:
        lat = list(ex.map(one, range(n_requests)))
    wall = time.perf_counter() - t0
    audio = sum(audio_seconds[i % len(inputs)] for i in range(n_requests))
    return {"concurrency": concurrency, "requests": n_requests, "wall_s": wall, "req_per_s": n_requests / wall,
            "audio_s_per_wall_s": audio / wall, "p50_s": pct(lat, 50), "p95_s": pct(lat, 95), "p99_s": pct(lat, 99)}


def cost_per_audio_hour(audio_s_per_wall_s: float, gpu_usd_per_hour: float, utilisation: float = 1.0) -> float:
    if audio_s_per_wall_s <= 0 or not 0 < utilisation <= 1:
        raise ValueError("need throughput > 0 and 0 < utilisation <= 1")
    return gpu_usd_per_hour * (3600.0 / audio_s_per_wall_s / 3600.0) / utilisation


def sweep(factory, inputs, audio_seconds, concurrencies=(1, 2, 4, 8), requests_per_level=32,
          gpu_usd_per_hour=0.0, utilisation=1.0) -> dict:
    cs = measure_cold_start(factory, inputs[0])
    fn = cs.pop("fn")
    out = {"cold_start": cs, "steady": latency_profile(fn, inputs, audio_seconds), "load": []}
    for c in concurrencies:
        r = load_test(fn, inputs, audio_seconds, c, requests_per_level)
        if gpu_usd_per_hour:
            r["usd_per_audio_hour"] = cost_per_audio_hour(r["audio_s_per_wall_s"], gpu_usd_per_hour, utilisation)
        out["load"].append(r)
    return out


def to_markdown(res: dict) -> str:
    cs, st = res["cold_start"], res["steady"]
    L = [f"Cold start: load {cs['load_s']:.2f}s + first call {cs['first_call_s']:.2f}s",
         f"Steady state: p50 {st['p50_s']:.3f}s, p95 {st['p95_s']:.3f}s, mean RTF {st['mean_rtf']:.3f}", "",
         "| concurrency | req/s | audio-s per wall-s | p50 s | p95 s | p99 s | $/audio-hour |", "|---|---|---|---|---|---|---|"]
    for r in res["load"]:
        L.append(f"| {r['concurrency']} | {r['req_per_s']:.2f} | {r['audio_s_per_wall_s']:.1f} | {r['p50_s']:.3f} | "
                 f"{r['p95_s']:.3f} | {r['p99_s']:.3f} | {r.get('usd_per_audio_hour', float('nan')):.3f} |")
    return "\n".join(L)


def main() -> None:
    from .audio import load_audio
    from .backends import FasterWhisperASR

    ap = argparse.ArgumentParser(description="Profile faster-whisper on a folder of wavs (needs GPU/model weights).")
    ap.add_argument("wavs", nargs="+"); ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--gpu-usd-per-hour", type=float, required=True, help="hourly price of the instance you are renting")
    ap.add_argument("--utilisation", type=float, default=1.0); ap.add_argument("--json")
    a = ap.parse_args()
    data = [load_audio(p) for p in a.wavs]
    xs, secs = [d[0] for d in data], [len(d[0]) / d[1] for d in data]

    def factory():
        asr = FasterWhisperASR(a.model, a.device, a.compute_type)
        return lambda x: asr.transcribe(x, 16000, None, {})

    res = sweep(factory, xs, secs, gpu_usd_per_hour=a.gpu_usd_per_hour, utilisation=a.utilisation)
    print(to_markdown(res))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
