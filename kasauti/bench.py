"""Benchmark runner: manifest + systems -> per-file metrics, micro-averaged aggregates with
bootstrap CIs, per-condition breakdown, paired comparison vs. the first system, markdown report.

    python -m kasauti.bench synth  --out data/synth                 # deterministic test corpus
    python -m kasauti.bench run --manifest data/synth/manifest.jsonl --out results \
        --system oracle10=mock:0.10:0.20 --system vendor=replay:vendor_hyps/ \
        --system whisper=whisper:large-v3:cuda:float16+pyannote

Manifest line: {"id": "m01", "audio": "m01.wav", "ref": "m01.ref.json", "language": "hi-en", "tags": ["far_field"]}
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

from .audio import load_audio, write_wav
from .backends import (FasterWhisperASR, MockASR, MockDiarizer, Pipeline, PyannoteDiarizer, ReplayASR)
from .metrics import (bootstrap_ci, cer, cpwer, der, paired_bootstrap_delta, wer, wer_by_script)
from .rttm import Turn, read_turns_json, write_turns_json
from .textnorm import load_lexicon, normalize
from .vad import energy_vad


# ----------------------------------------------------------------------------- scoring one file
def score_item(ref: list[Turn], hyp: list[Turn], diar: list[Turn] | None, *, collar: float,
               fold_nukta: bool, lexicon: dict | None) -> dict:
    nz = lambda s: normalize(s, fold_nukta=fold_nukta, lexicon=lexicon)
    ref_all = nz(" ".join(t.text for t in sorted(ref, key=lambda t: t.start)))
    hyp_all = nz(" ".join(t.text for t in sorted(hyp, key=lambda t: t.start)))
    w = wer(ref_all, hyp_all)
    c = cer(ref_all, hyp_all)
    by_spk = lambda turns: {s: nz(" ".join(t.text for t in sorted(turns, key=lambda t: t.start) if t.speaker == s))
                            for s in sorted({t.speaker for t in turns})}
    cp = cpwer(by_spk(ref), by_spk(hyp))
    row = {"n_ref": w["n_ref"], "errors": w["errors"], "sub": w["sub"], "del": w["del"], "ins": w["ins"],
           "wer": w["wer"], "cer_errors": c["errors"], "cer_n": c["n_ref"],
           "cp_errors": cp["errors"], "cpwer": cp["cpwer"],
           "scripts": wer_by_script(ref_all, hyp_all)}
    d_src = diar if diar is not None else (hyp if len({t.speaker for t in hyp}) > 1 else None)
    if d_src is not None:
        d = der(ref, d_src, collar=collar)
        row.update(der_errors=d["missed"] + d["false_alarm"] + d["confusion"], der_speech=d["ref_speech"],
                   miss=d["missed"], fa=d["false_alarm"], conf=d["confusion"], der=d["der"])
    return row


# ----------------------------------------------------------------------------- systems
def build_system(spec: str, use_vad: bool) -> tuple[str, Pipeline]:
    name, _, body = spec.partition("=")
    kind, *args = body.split(":")
    vad = energy_vad if use_vad else None
    if kind == "mock":  # mock:WORD_ERR[:JITTER] -- oracle + noise, plumbing tests only
        return name, Pipeline(MockASR(float(args[0]) if args else 0.0), MockDiarizer(float(args[1]) if len(args) > 1 else 0.0), vad=None)
    if kind == "replay":
        return name, Pipeline(ReplayASR(args[0]), None, vad=None)
    if kind == "whisper":
        rest = ":".join(args)
        asr_part, _, diar_part = rest.partition("+")
        a = asr_part.split(":")
        asr = FasterWhisperASR(a[0] or "large-v3", a[1] if len(a) > 1 else "cuda", a[2] if len(a) > 2 else "float16")
        diar = PyannoteDiarizer(device=a[1] if len(a) > 1 else "cuda") if diar_part.startswith("pyannote") else None
        return name, Pipeline(asr, diar, vad=vad)
    raise SystemExit(f"unknown system kind: {kind}")


# ----------------------------------------------------------------------------- aggregation
def _agg(rows: list[dict]) -> dict:
    out = {"n_files": len(rows)}
    w = bootstrap_ci([r["errors"] for r in rows], [r["n_ref"] for r in rows])
    out["wer"], out["wer_lo"], out["wer_hi"] = w
    cp = bootstrap_ci([r["cp_errors"] for r in rows], [r["n_ref"] for r in rows])
    out["cpwer"], out["cpwer_lo"], out["cpwer_hi"] = cp
    dr = [r for r in rows if "der_errors" in r]
    if dr:
        d = bootstrap_ci([r["der_errors"] for r in dr], [r["der_speech"] for r in dr])
        out["der"], out["der_lo"], out["der_hi"] = d
    out["cer"] = sum(r["cer_errors"] for r in rows) / max(sum(r["cer_n"] for r in rows), 1)
    sc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        for k, v in r["scripts"].items():
            sc[k][0] += v["errors"]; sc[k][1] += v["n_ref"]
    out["by_script"] = {k: (e / n if n else float("nan"), n) for k, (e, n) in sorted(sc.items())}
    if rows and "rtf" in rows[0]:
        out["rtf_mean"] = sum(r["rtf"] for r in rows) / len(rows)
    return out


def _fmt(v, lo=None, hi=None):
    if v is None:
        return "–"
    s = f"{100 * v:.1f}%"
    return s + (f" [{100 * lo:.1f}, {100 * hi:.1f}]" if lo is not None else "")


def report_md(results: dict[str, list[dict]], manifest: list[dict]) -> str:
    L = ["# kasauti report", "", "WER/cpWER/DER are micro-averaged over files; brackets are 95% bootstrap CIs (files resampled).", ""]
    L += ["## Overall", "", "| system | files | WER | cpWER | DER | CER | RTF |", "|---|---|---|---|---|---|---|"]
    for name, rows in results.items():
        a = _agg(rows)
        L.append(f"| {name} | {a['n_files']} | {_fmt(a['wer'], a['wer_lo'], a['wer_hi'])} | {_fmt(a['cpwer'], a['cpwer_lo'], a['cpwer_hi'])} | "
                 f"{_fmt(a.get('der'), a.get('der_lo'), a.get('der_hi'))} | {_fmt(a['cer'])} | {a.get('rtf_mean', float('nan')):.3f} |")
    tags = sorted({t for m in manifest for t in m.get("tags", [])})
    if tags:
        L += ["", "## By condition (WER / cpWER / DER)", "", "| tag | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
        for tag in tags:
            cells = []
            for name, rows in results.items():
                sel = [r for r in rows if tag in r["tags"]]
                if not sel:
                    cells.append("–"); continue
                a = _agg(sel)
                cells.append(f"{_fmt(a['wer'])} / {_fmt(a['cpwer'])} / {_fmt(a.get('der'))} (n={a['n_files']})")
            L.append(f"| {tag} | " + " | ".join(cells) + " |")
    L += ["", "## Code-mix: WER by token script", "", "| system | " + " | ".join(sorted({k for rows in results.values() for k in _agg(rows)['by_script']})) + " |"]
    scripts = sorted({k for rows in results.values() for k in _agg(rows)["by_script"]})
    L.append("|---|" + "---|" * len(scripts))
    for name, rows in results.items():
        bs = _agg(rows)["by_script"]
        L.append(f"| {name} | " + " | ".join(f"{_fmt(bs[s][0])} (n={bs[s][1]})" if s in bs else "–" for s in scripts) + " |")
    names = list(results)
    if len(names) > 1:
        L += ["", f"## Paired difference vs `{names[0]}` (WER, system − baseline; negative = better)", "",
              "| system | ΔWER | 95% CI | verdict |", "|---|---|---|---|"]
        base = results[names[0]]
        for name in names[1:]:
            rows = results[name]
            n = [r["n_ref"] for r in base]
            d, lo, hi = paired_bootstrap_delta([r["errors"] for r in rows], [r["errors"] for r in base], n)
            verdict = "better" if hi < 0 else "worse" if lo > 0 else "not distinguishable"
            L.append(f"| {name} | {100 * d:+.2f} pp | [{100 * lo:+.2f}, {100 * hi:+.2f}] | {verdict} |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- CLI
def cmd_run(a) -> None:
    root = os.path.dirname(os.path.abspath(a.manifest))
    manifest = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
    lex = load_lexicon(a.lexicon) if a.lexicon else None
    os.makedirs(a.out, exist_ok=True)
    results: dict[str, list[dict]] = {}
    for spec in a.system:
        name, pipe = build_system(spec, not a.no_vad)
        rows = []
        for m in manifest:
            audio, sr = load_audio(os.path.join(root, m["audio"]))
            ref = read_turns_json(os.path.join(root, m["ref"]))
            res = pipe.run(audio, sr, m.get("language"), {"id": m["id"], "ref": ref})
            row = score_item(ref, res.turns, res.diar, collar=a.collar, fold_nukta=a.fold_nukta, lexicon=lex)
            row.update(id=m["id"], tags=m.get("tags", []), rtf=res.timings["rtf"])
            rows.append(row)
            write_turns_json(os.path.join(a.out, f"hyp_{name}_{m['id']}.json"), res.turns)
        results[name] = rows
    with open(os.path.join(a.out, "per_file.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "id", "tags", "n_ref", "errors", "wer", "cpwer", "der", "rtf"])
        for name, rows in results.items():
            for r in rows:
                w.writerow([name, r["id"], "|".join(r["tags"]), r["n_ref"], r["errors"], f"{r['wer']:.4f}",
                            f"{r['cpwer']:.4f}", f"{r['der']:.4f}" if "der" in r else "", f"{r['rtf']:.4f}"])
    md = report_md(results, manifest)
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write(md)
    print(md)


def cmd_synth(a) -> None:
    from .synth import generate_meeting

    os.makedirs(a.out, exist_ok=True)
    conds = [("clean", dict(snr_db=25, rt60=0.0, overlap_prob=0.05), ["near_field", "low_overlap"]),
             ("noisy", dict(snr_db=10, rt60=0.0, overlap_prob=0.10), ["noisy"]),
             ("far_overlap", dict(snr_db=8, rt60=0.45, overlap_prob=0.35), ["far_field", "noisy", "high_overlap"])]
    man, k = [], 0
    for name, kw, tags in conds:
        for i in range(a.per_condition):
            mid = f"{name}_{i:02d}"
            x, sr, turns = generate_meeting(seed=100 * k + i, duration=a.duration, n_speakers=3, **kw)
            write_wav(os.path.join(a.out, mid + ".wav"), x, sr)
            write_turns_json(os.path.join(a.out, mid + ".ref.json"), turns)
            man.append({"id": mid, "audio": mid + ".wav", "ref": mid + ".ref.json", "language": "hi-en", "tags": tags})
        k += 1
    with open(os.path.join(a.out, "manifest.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(m, ensure_ascii=False) for m in man) + "\n")
    print(f"wrote {len(man)} synthetic meetings to {a.out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="kasauti.bench")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True); r.add_argument("--out", required=True)
    r.add_argument("--system", action="append", required=True, help="name=kind[:args] (mock|replay|whisper)")
    r.add_argument("--collar", type=float, default=0.25); r.add_argument("--no-vad", action="store_true")
    r.add_argument("--fold-nukta", action="store_true"); r.add_argument("--lexicon")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("synth")
    s.add_argument("--out", required=True); s.add_argument("--per-condition", type=int, default=4)
    s.add_argument("--duration", type=float, default=90.0)
    s.set_defaults(fn=cmd_synth)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
