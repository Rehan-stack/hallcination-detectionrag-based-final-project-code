"""Unit tests for the AlignScore reimplementation (model-free parts)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.alignscore import aggregate_chunks, chunk_evidence, split_state_dict  # noqa: E402


def test_chunks_respect_word_budget_and_keep_sentences():
    text = " ".join(f"Sentence number {i} has exactly six words." for i in range(10))
    chunks = chunk_evidence(text, chunk_words=20)
    assert all(len(c.split()) <= 20 for c in chunks)
    assert " ".join(chunks).split() == text.split()
    assert chunk_evidence("") == [""]


def test_long_sentence_becomes_its_own_chunk():
    long = "Long " + " ".join(["word"] * 49) + "."
    assert len(chunk_evidence(f"Short one. {long} Short two.", chunk_words=20)) == 3


def test_split_state_dict():
    sd = {"base_model.embeddings.x": 1, "base_model.pooler.dense.weight": 2,
          "tri_layer.weight": 3, "tri_layer.bias": 4, "bin_layer.weight": 5, "mlm_head.bias": 6}
    base, tri = split_state_dict(sd)
    assert base == {"embeddings.x": 1, "pooler.dense.weight": 2} and tri == {"weight": 3, "bias": 4}
    with pytest.raises(KeyError):
        split_state_dict({"foo": 1})


def test_aggregate_is_max_over_chunks():
    a = aggregate_chunks(np.array([0.2, 0.9, 0.4]))
    assert a["alignscore"] == pytest.approx(0.9) and a["alignscore_halluc"] == pytest.approx(0.1)
    assert (a["best_chunk"], a["n_chunks"]) == (1, 3)
