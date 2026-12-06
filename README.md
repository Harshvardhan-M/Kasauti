# Kasauti

Reproducible evaluation, preprocessing and cost profiling for **multi-speaker, code-mixed (Hinglish and other Indian-language + English) meeting audio**.

It answers the question a speech team actually has: *"Is candidate pipeline B better than baseline A on our far-field, overlapping, code-mixed audio, by how much, with what confidence, and at what cost per audio-hour?"*

## Honest status

| Part | Status |
|---|---|
| WER / CER, code-mix error attribution by script, cpWER, DER (frame-based, collar, Hungarian mapping), bootstrap + paired-bootstrap CIs | Implemented from scratch, **unit-tested** (hand-computed cases, randomised check against edit distance) |
| Indic text normalisation (NFC, matras kept, native digits, ZWJ/ZWNJ, optional nukta folding, transliteration lexicon) | Implemented, tested |
| Energy VAD + silence trimming + timestamp remap back to original timeline | Implemented, tested on synthetic audio |
| Benchmark runner, markdown report, replay of pre-computed (e.g. commercial vendor) outputs | Implemented, tested end to end on synthetic data |
| Latency / cold-start / concurrency load test / $ per audio-hour model | Implemented, tested with fake workloads |
| FastAPI service + Dockerfiles | API contract tested with a stub model. **GPU Dockerfile is a template, never built or run.** |
| `FasterWhisperASR`, `PyannoteDiarizer`, `SileroVAD` adapters | Written against the libraries' public APIs, **not run here** (need weights/GPU/HF token) |
| **Any ASR/diarization accuracy number on real speech** | **None yet.** The synthetic corpus is harmonic tones, not speech; it validates the harness, not any model. |

No result in this repository should be quoted as a model-quality finding. The first real result is Step 2 below.

## Quick start

```bash
pip install -e ".[dev,api]"
pytest -q                                              # 21 tests
python -m kasauti.bench synth --out data/synth       # deterministic synthetic corpus + ground truth
python -m kasauti.bench run --manifest data/synth/manifest.jsonl --out results \
    --system A=mock:0.05:0.1 --system B=mock:0.25:0.4  # plumbing check (mock = oracle + injected noise)
```

Real runs (needs GPU, `pip install -e ".[whisper,diarize,silero]"`, `HF_TOKEN` for pyannote):

```bash
python -m kasauti.bench run --manifest my/manifest.jsonl --out results \
    --system whisper_fp16=whisper:large-v3:cuda:float16+pyannote \
    --system whisper_int8=whisper:large-v3:cuda:int8_float16+pyannote \
    --system vendor=replay:vendor_outputs/ --lexicon examples/lexicon_hinglish.tsv
python -m kasauti.profiling clips/*.wav --gpu-usd-per-hour <your instance price> --utilisation 0.6
```

Manifest line: `{"id","audio","ref","language","tags":["far_field","overlap","hi-en"]}`; reference = JSON list of `{start,end,speaker,text}` (or RTTM for diarization-only sets).

## Design decisions (and why)

* **Micro-averaged rates.** Corpus WER = total errors / total reference words, not the mean of per-file WERs, which over-weights short files.
* **Files are the resampling unit** for confidence intervals; words in one meeting are not independent. Systems are compared with a **paired** bootstrap on the same files, so "B is 1.2 pp better" comes with a CI that says whether it is distinguishable from file-sampling noise.
* **cpWER alongside WER.** Plain WER on concatenated text ignores *who* said it and has no defined word order under overlap; cpWER (minimum-permutation, CHiME-style) scores speaker attribution and is the number that matters for "speaker-attributed notes".
* **Code-mix attribution.** Errors are reported per token script, so you can see whether a system fails on the English loanwords or the Indic words, rather than one blended figure.
* **Normalisation is a policy, not a detail.** Matras are never stripped; nukta folding and the English-loanword lexicon are switchable because each changes WER and must be stated alongside the number.
* **DER details** are explicit: 10 ms frames, optional collar (NIST uses 0.25 s), overlap scored unless `skip_overlap`; always report which.
* **Cost model** is a formula with the GPU price and utilisation as inputs (see `profiling.py`); nothing hard-codes a vendor price.
* **Known limit:** `align()` stores an O(N·M) byte table; score long meetings per turn/window instead of one 10k-word string.

## Experiment plan to produce real results

1. **Data.** Collect 2–3 hours of real room audio (consented), 20–30 files across conditions: near/far field, noise, overlap, language mix. Hand-correct references for at least a subset; record annotator agreement. Add public sets (e.g. AMI for English far-field meetings, an Indic read/spontaneous set) as sanity anchors.
2. **ASR sweep.** Whisper large-v3 vs. Indic-fine-tuned checkpoints × {fp16, int8} × {VAD on/off, energy vs Silero}; language-routing on/off. Output: the By-condition and By-script tables from `report.md`, paired Δ vs. the commercial baseline.
3. **Diarization sweep.** pyannote 3.1 vs. alternatives; tune collar-independent DER and cpWER; report overlap-heavy files separately.
4. **Serving.** Same winner on the target GPU: cold start, p95 latency at concurrency 1/2/4/8, $/audio-hour at realistic utilisation; write the cost-vs-quality recommendation.

Results table (to be filled by running Step 2–4, deliberately empty):

| system | WER | cpWER | DER | RTF | $/audio-h |
|---|---|---|---|---|---|
| _not yet measured_ | | | | | |

## Layout

```
kasauti/  audio.py vad.py textnorm.py metrics.py rttm.py synth.py backends.py bench.py profiling.py api.py
tests/      21 tests   examples/  lexicon_hinglish.tsv   Dockerfile  Dockerfile.gpu
```
