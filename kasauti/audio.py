"""Audio I/O. WAV is read natively; anything else is decoded through ffmpeg."""
from __future__ import annotations

import io
import subprocess
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

TARGET_SR = 16000


def _to_float(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    else:
        x = x.astype(np.float32)
    return x


def _mono_resample(x: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr
    return x.astype(np.float32), sr


def read_wav(src, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Read a WAV path or file-like object -> (mono float32, sr)."""
    sr, x = wavfile.read(src)
    return _mono_resample(_to_float(x), sr, target_sr)


def decode_ffmpeg(data: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Decode arbitrary container/codec bytes to mono float32 PCM using ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(target_sr), "pipe:1"]
    p = subprocess.run(cmd, input=data, capture_output=True, check=False)
    if p.returncode != 0:
        raise ValueError(f"ffmpeg failed: {p.stderr.decode(errors='ignore')[:300]}")
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0, target_sr


def load_audio_bytes(data: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    if data[:4] == b"RIFF":
        try:
            return read_wav(io.BytesIO(data), target_sr)
        except Exception:
            pass  # e.g. WAV with an unsupported codec -> let ffmpeg try
    return decode_ffmpeg(data, target_sr)


def load_audio(path: str, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    with open(path, "rb") as f:
        return load_audio_bytes(f.read(), target_sr)


def write_wav(path: str, x: np.ndarray, sr: int = TARGET_SR) -> None:
    y = np.clip(x, -1.0, 1.0)
    wavfile.write(path, sr, (y * 32767.0).astype(np.int16))
