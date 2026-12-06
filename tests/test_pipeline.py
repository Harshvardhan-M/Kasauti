import io, numpy as np, pytest
from fastapi.testclient import TestClient
from scipy.io import wavfile
from kasauti.synth import generate_meeting
from kasauti.vad import energy_vad, trim_silence, frame_f1, TrimMap
from kasauti.backends import Pipeline, MockASR, MockDiarizer, assign_speakers, ReplayASR
from kasauti.rttm import Turn, write_rttm, read_rttm, write_turns_json
from kasauti.audio import write_wav, load_audio, load_audio_bytes
from kasauti.profiling import latency_profile, load_test, cost_per_audio_hour, sweep
from kasauti import bench
from kasauti.api import create_app
import time, shutil


def test_synth_is_deterministic():
    a, _, t1 = generate_meeting(3, 30); b, _, t2 = generate_meeting(3, 30)
    assert np.array_equal(a, b) and t1 == t2


def test_vad_quality_degrades_gracefully():
    x, sr, turns = generate_meeting(1, 60, 3, 0.15, 20, 0.0)
    ref = [(t.start, t.end) for t in turns]
    assert frame_f1(energy_vad(x, sr), ref, 60)["f1"] > 0.9
    assert energy_vad(np.zeros(16000, np.float32), 16000) == []


def test_trim_and_remap_roundtrip():
    sr = 1000
    x = np.arange(10 * sr, dtype=np.float32)
    trimmed, m = trim_silence(x, sr, [(1.0, 2.0), (5.0, 7.0)])
    assert len(trimmed) == 3 * sr
    assert m.to_original(0.5) == pytest.approx(1.5)
    assert m.to_original(1.5) == pytest.approx(5.5)


def test_assign_speakers_max_overlap():
    out = assign_speakers([Turn(0, 4, "s", "hi")], [Turn(0, 1, "A"), Turn(1, 5, "B")])
    assert out[0].speaker == "B"


def test_pipeline_remaps_to_original_timeline():
    x, sr, turns = generate_meeting(2, 40, 2, 0.0, 25)

    class Marker:  # returns one segment covering the whole trimmed audio
        def transcribe(self, audio, sr_, lang, ctx):
            return [Turn(0.0, len(audio) / sr_, "s", "x")]

    res = Pipeline(Marker()).run(x, sr)
    assert res.turns[0].start >= 0 and res.turns[0].end <= 40.0 + 1e-6
    assert 0 < res.timings["speech_ratio"] < 1 and res.timings["rtf"] >= 0


def test_rttm_roundtrip(tmp_path):
    t = [Turn(1.0, 2.5, "A"), Turn(0.0, 1.0, "B")]
    write_rttm(str(tmp_path / "a.rttm"), t)
    back = read_rttm(str(tmp_path / "a.rttm"))
    assert [(b.start, b.end, b.speaker) for b in back] == [(0.0, 1.0, "B"), (1.0, 2.5, "A")]


def test_audio_roundtrip_and_resample(tmp_path):
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(8000) / 8000)).astype(np.float32)
    p = str(tmp_path / "a.wav"); write_wav(p, x, 8000)
    y, sr = load_audio(p, 16000)
    assert sr == 16000 and abs(len(y) - 16000) <= 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_ffmpeg_decode_non_wav(tmp_path):
    import subprocess
    x, sr, _ = generate_meeting(0, 5)
    p = str(tmp_path / "a.wav"); write_wav(p, x, sr)
    subprocess.run(["ffmpeg", "-v", "error", "-i", p, str(tmp_path / "a.flac")], check=True)
    y, sr2 = load_audio_bytes(open(tmp_path / "a.flac", "rb").read())
    assert sr2 == 16000 and abs(len(y) - len(x)) < 400


def test_profiling_math_and_loadtest():
    fn = lambda x: time.sleep(0.01)
    lp = latency_profile(fn, [0, 1], [10.0, 10.0], repeats=2)
    assert lp["n"] == 4 and lp["mean_rtf"] < 0.01
    lt = load_test(fn, [0], [10.0], concurrency=4, n_requests=16)
    assert lt["req_per_s"] > 100 * 0.5 and lt["p95_s"] >= lt["p50_s"]
    # 100x realtime at $1.2/h GPU, fully utilised => $0.012 per audio hour; at 50% utilisation double
    assert cost_per_audio_hour(100.0, 1.2) == pytest.approx(0.012)
    assert cost_per_audio_hour(100.0, 1.2, 0.5) == pytest.approx(0.024)
    r = sweep(lambda: fn, [0], [10.0], concurrencies=(1, 2), requests_per_level=4, gpu_usd_per_hour=1.0)
    assert r["cold_start"]["load_s"] >= 0 and len(r["load"]) == 2


def test_bench_end_to_end_ranks_systems_correctly(tmp_path):
    bench.main(["synth", "--out", str(tmp_path / "d"), "--per-condition", "2", "--duration", "40"])
    # save system A's output as a replay "vendor baseline"
    bench.main(["run", "--manifest", str(tmp_path / "d/manifest.jsonl"), "--out", str(tmp_path / "r1"),
                "--system", "good=mock:0.05:0.05", "--system", "bad=mock:0.30:0.5"])
    rep = (tmp_path / "r1/report.md").read_text(encoding="utf-8")
    assert "| good |" in rep and "| bad |" in rep and "worse" in rep
    import glob, os
    vd = tmp_path / "vendor"; vd.mkdir()
    for f in glob.glob(str(tmp_path / "r1/hyp_good_*.json")):
        shutil.copy(f, vd / os.path.basename(f).replace("hyp_good_", ""))
    bench.main(["run", "--manifest", str(tmp_path / "d/manifest.jsonl"), "--out", str(tmp_path / "r2"),
                "--system", f"vendor=replay:{vd}"])
    assert (tmp_path / "r2/per_file.csv").exists()


def test_api_contract():
    x, sr, _ = generate_meeting(0, 20, 2, 0.0, 25)
    buf = io.BytesIO(); wavfile.write(buf, sr, (x * 32767).astype(np.int16))

    class Fixed:
        def transcribe(self, audio, sr_, lang, ctx):
            return [Turn(0.0, 1.0, "spk0", "namaste team")]

    app = create_app(lambda: Pipeline(Fixed()))
    with TestClient(app) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        r = c.post("/v1/transcribe", files={"file": ("m.wav", buf.getvalue(), "audio/wav")}, data={"language": "hi"})
        assert r.status_code == 200
        j = r.json()
        assert j["segments"][0]["text"] == "namaste team" and 0 < j["timings"]["speech_ratio"] < 1
        assert c.post("/v1/transcribe", files={"file": ("e.wav", b"", "audio/wav")}).status_code == 400
        assert c.post("/v1/transcribe", files={"file": ("x.bin", b"not audio at all", "application/octet-stream")}).status_code == 415
