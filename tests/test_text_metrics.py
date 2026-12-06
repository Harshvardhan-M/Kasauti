import math
import pytest
from kasauti.metrics import wer, cer, cpwer, der, wer_by_script, bootstrap_ci, paired_bootstrap_delta, edit_distance
from kasauti.rttm import Turn
from kasauti.textnorm import normalize, script_of, load_lexicon


def test_normalize_keeps_matras_and_strips_punct():
    assert normalize("मीटिंग, कल!") == ["मीटिंग", "कल"]
    assert normalize("Hello,  WORLD.") == ["hello", "world"]


def test_normalize_digits_zwj_nukta_lexicon(tmp_path):
    assert normalize("१२३ ४") == ["123", "4"]
    assert normalize("क\u200dल") == ["कल"]
    assert normalize("ज़रूर", fold_nukta=True) == normalize("जरूर")
    p = tmp_path / "l.tsv"; p.write_text("मीटिंग\tmeeting\n", encoding="utf-8")
    assert normalize("मीटिंग Meeting", lexicon=load_lexicon(str(p))) == ["meeting", "meeting"]


def test_script_of():
    assert script_of("meeting") == "latin" and script_of("मीटिंग") == "devanagari" and script_of("42") == "num"


def test_wer_counts():
    r = wer("a b c d".split(), "a x c".split())
    assert (r["sub"], r["del"], r["ins"], r["wer"]) == (1, 1, 0, 0.5)
    assert wer([], [])["wer"] == 0.0 and math.isinf(wer([], ["a"])["wer"])
    assert wer("a b".split(), "a b c d".split())["ins"] == 2


def test_wer_matches_edit_distance_randomised():
    import random
    rng = random.Random(1)
    for _ in range(50):
        a = [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        b = [rng.choice("abcd") for _ in range(rng.randint(0, 12))]
        assert wer(a, b)["errors"] == edit_distance(a, b)


def test_cer_and_script_breakdown():
    assert cer(["abc"], ["abd"])["errors"] == 1
    bs = wer_by_script(["meeting", "कल", "hai"], ["meeting", "कब", "hai"])
    assert bs["devanagari"]["errors"] == 1 and bs["latin"]["errors"] == 0


def test_cpwer_is_speaker_label_invariant_and_penalises_merge():
    ref = {"A": "a b c".split(), "B": "d e f".split()}
    assert cpwer(ref, {"X": "d e f".split(), "Y": "a b c".split()})["errors"] == 0
    merged = cpwer(ref, {"X": "a b c d e f".split()})
    assert merged["errors"] == 6  # X<->A costs 3 insertions; B's 3 words are all deleted


def test_der_hand_computed():
    ref = [Turn(0, 10, "A"), Turn(10, 20, "B")]
    assert der(ref, [Turn(0, 10, "x"), Turn(10, 20, "y")])["der"] == pytest.approx(0.0)       # relabel
    assert der([Turn(0, 10, "A")], [Turn(0, 8, "X")])["missed"] == pytest.approx(2.0)          # miss
    r = der([Turn(0, 10, "A")], [Turn(0, 10, "X"), Turn(10, 15, "X")])
    assert r["false_alarm"] == pytest.approx(5.0) and r["der"] == pytest.approx(0.5)           # false alarm
    r = der(ref, [Turn(0, 20, "X")])
    assert r["confusion"] == pytest.approx(10.0) and r["der"] == pytest.approx(0.5)            # confusion


def test_der_overlap_and_collar():
    ref = [Turn(0, 10, "A"), Turn(5, 15, "B")]
    assert der(ref, [Turn(0, 10, "A")])["missed"] == pytest.approx(10.0)  # overlap region only has one hyp speaker
    shifted = [Turn(0.2, 10.2, "A")]
    assert der([Turn(0, 10, "A")], shifted)["der"] > 0.03
    assert der([Turn(0, 10, "A")], shifted, collar=0.25)["der"] == pytest.approx(0.0, abs=1e-6)


def test_bootstrap():
    r, lo, hi = bootstrap_ci([1, 2, 30], [10, 10, 10])
    assert lo <= r <= hi
    d, lo, hi = paired_bootstrap_delta([5] * 10, [1] * 10, [10] * 10)
    assert d > 0 and lo > 0  # A consistently worse
