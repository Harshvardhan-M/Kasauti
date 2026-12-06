"""FastAPI service: POST /v1/transcribe -> VAD-trimmed, speaker-attributed segments + per-stage timings.

    KASAUTI_BACKEND=whisper KASAUTI_MODEL=large-v3 KASAUTI_DIARIZE=1 uvicorn kasauti.api:app

The model is built once at startup (lifespan) so cold-start cost is paid per container, not per request.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .audio import load_audio_bytes
from .backends import FasterWhisperASR, MockASR, Pipeline, PyannoteDiarizer
from .vad import energy_vad

MAX_BYTES = int(os.environ.get("KASAUTI_MAX_BYTES", 200 * 1024 * 1024))


def default_pipeline() -> Pipeline:
    if os.environ.get("KASAUTI_BACKEND", "whisper") == "mock":
        return Pipeline(MockASR(), None)
    dev = os.environ.get("KASAUTI_DEVICE", "cuda")
    asr = FasterWhisperASR(os.environ.get("KASAUTI_MODEL", "large-v3"), dev, os.environ.get("KASAUTI_COMPUTE", "float16"))
    diar = PyannoteDiarizer(device=dev) if os.environ.get("KASAUTI_DIARIZE") == "1" else None
    return Pipeline(asr, diar)


def create_app(factory: Optional[Callable[[], Pipeline]] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = (factory or default_pipeline)()
        yield

    app = FastAPI(title="kasauti", lifespan=lifespan)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.post("/v1/transcribe")
    async def transcribe(file: UploadFile = File(...), language: Optional[str] = Form(None), vad: bool = Form(True)):
        data = await file.read()
        if not data or len(data) > MAX_BYTES:
            raise HTTPException(413 if data else 400, "empty or oversized upload")
        try:
            audio, sr = load_audio_bytes(data)
        except ValueError as e:
            raise HTTPException(415, f"could not decode audio: {e}")
        base: Pipeline = app.state.pipeline
        pipe = Pipeline(base.asr, base.diarizer, vad=energy_vad if vad else None)  # per-request VAD switch, no shared mutation
        res = pipe.run(audio, sr, language, {"id": file.filename})
        return {"segments": [{"start": round(t.start, 3), "end": round(t.end, 3), "speaker": t.speaker, "text": t.text}
                             for t in res.turns],
                "timings": {k: round(v, 4) for k, v in res.timings.items()}}

    return app


app = create_app()
