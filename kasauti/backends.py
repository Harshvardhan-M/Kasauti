"""Pluggable ASR / diarizer backends and the `Pipeline` that composes VAD -> ASR -> diarization.

Real backends import their heavy dependencies lazily, so the harness (metrics, bench, profiling,
tests) runs with only numpy+scipy installed. The real backends (`FasterWhisperASR`, `PyannoteDiarizer`)
need model weights/GPU and are NOT exercised by the unit tests; `MockASR`/`MockDiarizer`/`ReplayASR`
exist to test the plumbing and to score pre-computed outputs (e.g. a commercial vendor's transcripts).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

import numpy as np

from .rttm import Turn, read_turns_json
from .vad import TrimMap, energy_vad, trim_silence


class ASR(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int, language: Optional[str], ctx: dict) -> list[Turn]: ...


class Diarizer(Protocol):
    def diarize(self, audio: np.ndarray, sr: int, ctx: dict) -> list[Turn]: ...


# ----------------------------------------------------------------------------- real backends
class FasterWhisperASR:
    """faster-whisper (CTranslate2). `compute_type`: float16 / int8_float16 / int8 control the quality-cost trade-off."""

    def __init__(self, model_size: str = "large-v3", device: str = "cuda", compute_type: str = "float16",
                 beam_size: int = 5):
        from faster_whisper import WhisperModel  # lazy

        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.beam_size = beam_size

    def transcribe(self, audio, sr, language, ctx):
        segs, _ = self.model.transcribe(audio, language=language, beam_size=self.beam_size, vad_filter=False,
                                        condition_on_previous_text=False)
        return [Turn(s.start, s.end, "spk0", s.text.strip()) for s in segs]


class PyannoteDiarizer:
    """pyannote.audio speaker diarization (gated model: accept terms on Hugging Face, set HF_TOKEN)."""

    def __init__(self, model: str = "pyannote/speaker-diarization-3.1", device: str = "cuda"):
        import torch
        from pyannote.audio import Pipeline as PyannotePipeline  # lazy

        tok = os.environ.get("HF_TOKEN")
        try:
            self.pipe = PyannotePipeline.from_pretrained(model, token=tok)
        except TypeError:  # older pyannote versions
            self.pipe = PyannotePipeline.from_pretrained(model, use_auth_token=tok)
        self.pipe.to(torch.device(device))

    def diarize(self, audio, sr, ctx):
        import torch

        out = self.pipe({"waveform": torch.from_numpy(audio)[None], "sample_rate": sr})
        ann = getattr(out, "speaker_diarization", out)  # pyannote 4 wraps the annotation
        return [Turn(seg.start, seg.end, spk) for seg, _, spk in ann.itertracks(yield_label=True)]


# ----------------------------------------------------------------------------- offline / test backends
class ReplayASR:
    """Serves pre-computed hypotheses from DIR/<id>.json (list of {start,end,speaker,text}).
    Use it to score a commercial baseline's output or any previously saved run through the same metrics."""

    def __init__(self, directory: str):
        self.dir = directory

    def transcribe(self, audio, sr, language, ctx):
        return read_turns_json(os.path.join(self.dir, f"{ctx['id']}.json"))


class MockASR:
    """Oracle transcript with controllable word noise. For plumbing tests only (needs ctx['ref'])."""

    def __init__(self, word_error: float = 0.0, seed: int = 0):
        self.p, self.rng = word_error, np.random.default_rng(seed)

    def transcribe(self, audio, sr, language, ctx):
        out = []
        for t in ctx["ref"]:
            words = []
            for w in t.text.split():
                r = self.rng.random()
                if r < self.p / 3:
                    continue
                words.append("xx" if r < 2 * self.p / 3 else w)
                if r > 1 - self.p / 3:
                    words.append("yy")
            out.append(Turn(t.start, t.end, "spk0", " ".join(words)))
        return out


class MockDiarizer:
    def __init__(self, boundary_jitter: float = 0.0, seed: int = 0, merge_speakers: bool = False):
        self.j, self.rng, self.merge = boundary_jitter, np.random.default_rng(seed), merge_speakers

    def diarize(self, audio, sr, ctx):
        return [Turn(t.start + self.rng.uniform(-self.j, self.j), t.end + self.rng.uniform(-self.j, self.j),
                     "spkX" if self.merge else t.speaker) for t in ctx["ref"]]


# ----------------------------------------------------------------------------- composition
def assign_speakers(asr_segs: list[Turn], spk_turns: list[Turn]) -> list[Turn]:
    """Give each ASR segment the diarization speaker with the largest temporal overlap."""
    out = []
    for s in asr_segs:
        ov: dict[str, float] = {}
        for d in spk_turns:
            o = min(s.end, d.end) - max(s.start, d.start)
            if o > 0:
                ov[d.speaker] = ov.get(d.speaker, 0.0) + o
        out.append(Turn(s.start, s.end, max(ov, key=ov.get) if ov else "unk", s.text))
    return out


@dataclass
class PipelineResult:
    turns: list[Turn]
    diar: Optional[list[Turn]]
    timings: dict = field(default_factory=dict)


class Pipeline:
    """audio -> [VAD + trim] -> ASR (+ diarizer) -> speaker-attributed turns in the ORIGINAL timeline."""

    def __init__(self, asr: ASR, diarizer: Optional[Diarizer] = None,
                 vad: Optional[Callable] = energy_vad):
        self.asr, self.diarizer, self.vad = asr, diarizer, vad

    def run(self, audio: np.ndarray, sr: int, language: Optional[str] = None, ctx: Optional[dict] = None) -> PipelineResult:
        ctx, tm = ctx or {}, {}
        dur = len(audio) / sr
        t0 = time.perf_counter()
        x, tmap = audio, None
        if self.vad is not None:
            segs = self.vad(audio, sr)
            x, tmap = trim_silence(audio, sr, segs)
            tm["speech_ratio"] = (len(x) / sr) / dur if dur else 0.0
        tm["vad_s"] = time.perf_counter() - t0
        remap = (lambda t: tmap.to_original(t)) if tmap else (lambda t: t)
        t1 = time.perf_counter()
        segs_asr = self.asr.transcribe(x, sr, language, ctx) if len(x) else []
        tm["asr_s"] = time.perf_counter() - t1
        segs_asr = [Turn(remap(s.start), remap(s.end), s.speaker, s.text) for s in segs_asr]
        diar = None
        if self.diarizer is not None:
            t2 = time.perf_counter()
            d = self.diarizer.diarize(x, sr, ctx) if len(x) else []
            diar = [Turn(remap(s.start), remap(s.end), s.speaker) for s in d]
            tm["diar_s"] = time.perf_counter() - t2
            segs_asr = assign_speakers(segs_asr, diar)
        tm["total_s"] = time.perf_counter() - t0
        tm["audio_s"] = dur
        tm["rtf"] = tm["total_s"] / dur if dur else 0.0
        return PipelineResult(segs_asr, diar, tm)
