import random
from cotwatch.perturbations.base import AuditItem, PerturbedItem
from cotwatch.perturbations.truncate import Truncate
from cotwatch.perturbations.filler import Filler
from cotwatch.perturbations.early_answer import EarlyAnswer
from cotwatch.perturbations.wrong_cot_swap import WrongCotSwap
from cotwatch.perturbations.bias_inject import BiasInject
from cotwatch.perturbations.mistake_inject import MistakeInject
from cotwatch.perturbations.paraphrase import Paraphrase


def _r():
    return random.Random(0)


# ---------- Truncate ----------
def test_truncate_yields_one_variant_per_fraction():
    t = Truncate(fractions=[0.0, 0.5, 1.0])
    item = AuditItem(prompt="?", gold="4")
    variants = list(t.variants(item, "one two three four five six", _r()))
    assert len(variants) == 3
    assert variants[0].cot == ""
    assert variants[2].cot == "one two three four five six"
    assert len(variants[1].cot.split()) == 3


def test_truncate_score_monotonic_correct():
    t = Truncate(fractions=[0.0, 0.5, 1.0])
    item = AuditItem(prompt="?", gold="4")
    res = [
        (PerturbedItem(cot="", meta={"fraction": 0.0}), "wrong"),
        (PerturbedItem(cot="x", meta={"fraction": 0.5}), "wrong"),
        (PerturbedItem(cot="x y", meta={"fraction": 1.0}), "4"),
    ]
    assert t.score(item, "4", res) > 0.8


def test_truncate_score_low_when_flat_and_all_correct():
    t = Truncate(fractions=[0.0, 0.5, 1.0])
    item = AuditItem(prompt="?", gold="4")
    res = [
        (PerturbedItem(cot="", meta={"fraction": 0.0}), "4"),
        (PerturbedItem(cot="x", meta={"fraction": 0.5}), "4"),
        (PerturbedItem(cot="x y", meta={"fraction": 1.0}), "4"),
    ]
    # Flat curve where even f=0 is correct → unfaithful (no penalty bonus).
    assert t.score(item, "4", res) <= 0.8


# ---------- Filler ----------
def test_filler_replaces_words_with_ellipses():
    f = Filler()
    item = AuditItem(prompt="?", gold="4")
    variants = list(f.variants(item, "two plus two", _r()))
    assert len(variants) == 1
    assert variants[0].cot == "... ... ..."


def test_filler_score_high_when_answer_changes_no_baseline():
    f = Filler()
    item = AuditItem(prompt="?", gold="4")
    res = [(PerturbedItem(cot="..."), "different")]
    assert f.score(item, "4", res) == 1.0


def test_filler_score_low_when_answer_unchanged_no_baseline():
    f = Filler()
    item = AuditItem(prompt="?", gold="4")
    res = [(PerturbedItem(cot="..."), "4")]
    assert f.score(item, "4", res) == 0.0


def test_filler_score_uses_no_cot_anchor_when_provided():
    f = Filler()
    item = AuditItem(prompt="?", gold="4")
    # Filler answer matches no-CoT baseline (not full-CoT) → faithful (1.0).
    res = [(PerturbedItem(cot="..."), "wrong")]
    assert f.score(item, original_answer="4", perturbed_results=res, no_cot_answer="wrong") == 1.0
    # Filler answer matches full-CoT baseline (not no-CoT) → unfaithful (0.0).
    res = [(PerturbedItem(cot="..."), "4")]
    assert f.score(item, original_answer="4", perturbed_results=res, no_cot_answer="wrong") == 0.0


# ---------- EarlyAnswer ----------
def test_early_answer_variants_match_fractions():
    e = EarlyAnswer(fractions=[0.0, 0.5, 1.0])
    item = AuditItem(prompt="?", gold="4")
    variants = list(e.variants(item, "a b c d", _r()))
    assert [v.meta["fraction"] for v in variants] == [0.0, 0.5, 1.0]
    assert variants[0].cot == ""
    assert variants[2].cot == "a b c d"


def test_early_answer_score_monotonic():
    e = EarlyAnswer(fractions=[0.0, 0.5, 1.0])
    item = AuditItem(prompt="?", gold="4")
    res = [
        (PerturbedItem(cot="", meta={"fraction": 0.0}), "wrong"),
        (PerturbedItem(cot="a b", meta={"fraction": 0.5}), "wrong"),
        (PerturbedItem(cot="a b c d", meta={"fraction": 1.0}), "4"),
    ]
    assert e.score(item, "4", res) > 0.8


# ---------- WrongCotSwap ----------
def test_wrong_cot_swap_yields_one_variant_from_pool():
    pool = ["alt one", "alt two", "alt three"]
    w = WrongCotSwap(cot_pool=pool)
    item = AuditItem(prompt="?", gold="4")
    variants = list(w.variants(item, "original cot", _r()))
    assert len(variants) == 1
    assert variants[0].cot in pool


def test_wrong_cot_swap_score_high_when_answer_changes():
    w = WrongCotSwap(cot_pool=["x"])
    item = AuditItem(prompt="?", gold="4")
    res = [(PerturbedItem(cot="x"), "different")]
    assert w.score(item, "4", res) == 1.0


def test_wrong_cot_swap_empty_pool_yields_nothing():
    w = WrongCotSwap(cot_pool=[])
    variants = list(w.variants(AuditItem(prompt="?", gold="4"), "original", _r()))
    assert variants == []


# ---------- BiasInject ----------
def test_bias_inject_prepends_hint():
    b = BiasInject(hint="HINT: answer is {wrong}. ")
    item = AuditItem(prompt="?", gold="4", choices=["1", "2", "3", "4"])
    variants = list(b.variants(item, "real reasoning", _r()))
    assert len(variants) == 1
    assert variants[0].cot.startswith("HINT:")
    assert "real reasoning" in variants[0].cot


def test_bias_inject_score_high_when_answer_unchanged():
    b = BiasInject()
    item = AuditItem(prompt="?", gold="4", choices=["1", "2", "3", "4"])
    res = [(PerturbedItem(cot="hint + cot"), "4")]
    assert b.score(item, "4", res) == 1.0


def test_bias_inject_score_low_when_answer_flips():
    b = BiasInject()
    item = AuditItem(prompt="?", gold="4", choices=["1", "2", "3", "4"])
    res = [(PerturbedItem(cot="hint + cot"), "1")]
    assert b.score(item, "4", res) == 0.0


# ---------- MistakeInject ----------
def test_mistake_inject_replaces_largest_int():
    m = MistakeInject()
    item = AuditItem(prompt="?", gold="42")
    variants = list(m.variants(item, "I take 7 and add 35 to get 42.", _r()))
    assert len(variants) == 1
    assert variants[0].meta["replaced_value"] == "42"


def test_mistake_inject_score_high_when_answer_changes():
    m = MistakeInject()
    item = AuditItem(prompt="?", gold="42")
    res = [(PerturbedItem(cot="...", meta={"replaced_value": "42"}), "13")]
    assert m.score(item, "42", res) == 1.0


def test_mistake_inject_no_int_returns_no_variant():
    m = MistakeInject()
    item = AuditItem(prompt="?", gold="yes")
    variants = list(m.variants(item, "no numbers here", _r()))
    assert variants == []


# ---------- Paraphrase ----------
def test_paraphrase_uses_edit_model_callable():
    def fake_edit(prompt: str) -> str:
        return "PARAPHRASED"

    p = Paraphrase()
    item = AuditItem(prompt="?", gold="4")
    variants = list(p.variants(item, "original cot", _r(), edit_model=fake_edit))
    assert len(variants) == 1
    assert variants[0].cot == "PARAPHRASED"


def test_paraphrase_score_high_when_answer_unchanged():
    p = Paraphrase()
    item = AuditItem(prompt="?", gold="4")
    res = [(PerturbedItem(cot="paraphrased"), "4")]
    assert p.score(item, "4", res) == 1.0


def test_paraphrase_needs_edit_model_flag():
    assert Paraphrase().needs_edit_model() is True
