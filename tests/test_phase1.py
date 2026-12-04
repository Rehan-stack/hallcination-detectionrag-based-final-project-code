"""Phase 1 unit tests. Fast tests need no model; run with:  pytest -q tests
The slow test downloads roberta-large-mnli; run with:  pytest -q -m slow tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    build_medhallu_pairs_v2, build_pubmedqa_v2, check_evidence_clean, normalize_evidence,
)
from src.nli import (  # noqa: E402
    aggregate_windows, make_windows, resolve_label_indices, split_sentences,
)


# ---------------------------------------------------------------- data
def test_ndarray_evidence_is_joined_with_space_not_repr():
    v = np.array(["First passage ends here.", "Second passage starts."], dtype=object)
    out = normalize_evidence(v)
    assert out == "First passage ends here. Second passage starts."
    assert not out.startswith("[")


def test_pubmedqa_context_dict_with_ndarray():
    ctx = {"contexts": np.array(["A b c.", "D e f."], dtype=object),
           "labels": np.array(["X", "Y"]), "meshes": np.array([])}
    assert normalize_evidence(ctx) == "A b c. D e f."


def test_whitespace_collapsed_and_none_empty():
    assert normalize_evidence("  a \n\n b\t c ") == "a b c"
    assert normalize_evidence(None) == ""
    assert normalize_evidence(float("nan")) == ""


def test_check_evidence_clean_flags_old_bug():
    bad = pd.Series(["['a' 'b']", "in plants.The following", "Fine text. Next one."])
    rep = check_evidence_clean(bad)
    assert rep["starts_with_bracket_quote"] == 1
    assert rep["glued_sentences"] == 1


def _toy_frames():
    pub = pd.DataFrame({
        "pubid": [1, 2],
        "question": ["Q one?", "Q two?"],
        "context": [{"contexts": np.array(["E1a.", "E1b."], dtype=object)},
                    {"contexts": np.array(["E2."], dtype=object)}],
        "long_answer": ["L1", "L2"],
        "final_decision": ["yes", "no"],
    })
    med = pd.DataFrame({
        "Question": ["Q two?", "Q one?"],
        "Knowledge": [np.array(["E2."], dtype=object), np.array(["E1a.", "E1b."], dtype=object)],
        "Ground Truth": ["L2", "L1"],
        "Hallucinated Answer": ["H2", "H1"],
        "Difficulty Level": ["easy", "hard"],
        "Category of Hallucination": ["Cat", "Cat"],
    })
    return pub, med


def test_medhallu_pairs_balanced_and_mapped_to_pubid():
    pub, med = _toy_frames()
    pv2 = build_pubmedqa_v2(pub)
    m = build_medhallu_pairs_v2(med, pv2)
    assert len(m) == 4
    assert m["label"].value_counts().to_dict() == {0: 2, 1: 2}
    assert m["claim_id"].is_unique
    assert set(m.loc[m["question"] == "Q one?", "pubid"]) == {"1"}


def test_medhallu_unmapped_row_raises():
    pub, med = _toy_frames()
    med.loc[0, "Question"] = "Unknown?"
    with pytest.raises(ValueError):
        build_medhallu_pairs_v2(med, build_pubmedqa_v2(pub))


# ---------------------------------------------------------------- windows
def _wc(s):  # fake tokenizer: one token per word
    return len(s.split())


def test_split_sentences_fallback():
    assert split_sentences("One two. Three four! Five?") == ["One two.", "Three four!", "Five?"]


def test_windows_respect_budget_and_cover_all_sentences():
    sents = [f"s{i} w w w." for i in range(10)]  # 4 tokens each
    wins = make_windows(sents, _wc, max_tokens=12, overlap=1)
    assert all(_wc(w) <= 12 for w in wins)
    joined = " ".join(wins)
    assert all(s in joined for s in sents)
    # consecutive windows share exactly one sentence
    assert wins[0].split(".")[-2].strip() in wins[1]


def test_long_single_sentence_gets_own_window_and_terminates():
    sents = ["short one.", "x " * 50 + ".", "short two."]
    wins = make_windows(sents, _wc, max_tokens=10)
    assert len(wins) >= 3 and any("x x" in w for w in wins)


def test_empty_evidence_yields_one_empty_window():
    assert make_windows([], _wc, 100) == [""]


# ---------------------------------------------------------------- labels / scores
def test_label_resolution_by_name_both_models():
    roberta = {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}
    pubmed = {0: "contradiction", 1: "entailment", 2: "neutral"}
    assert resolve_label_indices(roberta) == {"contradiction": 0, "neutral": 1, "entailment": 2}
    assert resolve_label_indices(pubmed) == {"contradiction": 0, "entailment": 1, "neutral": 2}
    with pytest.raises(ValueError):
        resolve_label_indices({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})


IDX = {"contradiction": 0, "neutral": 1, "entailment": 2}


def test_support_score_low_when_any_window_entails():
    probs = np.array([[0.1, 0.8, 0.1], [0.02, 0.03, 0.95]])
    a = aggregate_windows(probs, IDX)
    assert a["support_score"] == pytest.approx(0.05)
    assert a["best_window"] == 1


def test_neutral_claim_is_flagged_by_support_but_not_contradiction():
    # The core reason for P0-2: unsupported (neutral) claims.
    probs = np.array([[0.05, 0.90, 0.05], [0.03, 0.92, 0.05]])
    a = aggregate_windows(probs, IDX)
    assert a["support_score"] > 0.9
    assert a["max_contradiction"] < 0.1


def test_contradicted_claim_flagged_by_both():
    probs = np.array([[0.95, 0.03, 0.02]])
    a = aggregate_windows(probs, IDX)
    assert a["support_score"] > 0.9 and a["max_contradiction"] > 0.9


# ---------------------------------------------------------------- slow integration
@pytest.mark.slow
def test_roberta_three_handmade_cases():
    from src.nli import NLIScorer

    ev = ("Cyclosporine A treatment resulted in lace plant leaves with a significantly "
          "lower number of perforations compared to controls.")
    df = pd.DataFrame({
        "claim_id": ["entailed", "neutral", "contradicted"],
        "claim": ["CsA-treated leaves had fewer perforations than controls.",
                  "The study measured blood glucose in the leaves.",
                  "Cyclosporine A treatment increased the number of perforations."],
        "evidence": [ev] * 3,
    })
    s = NLIScorer("roberta-large-mnli", batch_size=4).score_frame(df).set_index("claim_id")
    assert s.loc["entailed", "support_score"] < 0.5
    assert s.loc["neutral", "support_score"] > 0.5
    assert s.loc["contradicted", "support_score"] > 0.5
