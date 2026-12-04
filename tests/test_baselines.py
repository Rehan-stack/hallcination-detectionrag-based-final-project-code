"""Unit tests for the SummaC-ZS aggregation and label-name resolution (spec R23)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("pandas")
from src.nli import resolve_label_indices  # noqa: E402

try:
    from src.baselines import summac_aggregate  # noqa: E402
except Exception:  # pragma: no cover - torch/transformers may be absent locally
    summac_aggregate = None

IDX = {"entailment": 0, "contradiction": 1, "neutral": 2}   # VitaminC order


def test_vitaminc_label_names_resolve():
    assert resolve_label_indices({0: "SUPPORTS", 1: "REFUTES", 2: "NOT ENOUGH INFO"}) == IDX


@pytest.mark.skipif(summac_aggregate is None, reason="baselines import needs torch")
def test_summac_max_over_evidence_sentences():
    probs = np.array([[0.1, 0.1, 0.8], [0.9, 0.05, 0.05], [0.2, 0.7, 0.1]])
    a = summac_aggregate(probs, IDX)
    assert a["summac_zs"] == pytest.approx(0.85)
    assert a["summac_halluc"] == pytest.approx(0.075)
    assert a["n_evidence_sents"] == 3


@pytest.mark.skipif(summac_aggregate is None, reason="baselines import needs torch")
def test_summac_contradicted_claim_scores_high():
    probs = np.array([[0.02, 0.95, 0.03]])
    assert summac_aggregate(probs, IDX)["summac_halluc"] > 0.9
