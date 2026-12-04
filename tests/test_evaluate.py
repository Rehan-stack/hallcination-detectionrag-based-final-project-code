"""Unit tests for the evaluation protocol."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import (attach_labels_and_split, auroc_with_ci, binary_metrics,  # noqa: E402
                          fpr_threshold, freeze_thresholds, load_scores, max_f1_threshold,
                          mcnemar, paired_auroc_diff, probe_win_rate, response_level)


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame({"claim_id": [f"rt_{i // 4}_s{i % 4}" for i in range(n)], "label": y,
                         "good": y + rng.normal(0, 0.5, n), "noise": rng.normal(0, 1, n),
                         "task_type": "QA"})


def test_thresholds():
    y, s = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert max_f1_threshold(y, s) == pytest.approx(0.8)
    assert binary_metrics(y, s, 0.8)["f1"] == 1.0
    t = fpr_threshold(np.r_[np.zeros(10), 1], np.r_[np.arange(10) / 10, 5])
    assert t == pytest.approx(0.9)          # 1 of 10 negatives >= 0.9 -> FPR 0.10


def test_freeze_refuses_overwrite(tmp_path):
    df = _frame()
    p = tmp_path / "th.json"
    th = freeze_thresholds(df, ["good"], p, by="task_type")
    assert set(th["good"]) == {"all", "QA"} and json.loads(p.read_text())
    with pytest.raises(FileExistsError):
        freeze_thresholds(df, ["good"], p)


def test_auroc_ci_and_paired_diff():
    df = _frame(400)
    r = auroc_with_ci(df, "good", n=200)
    assert r["auroc_lo"] < r["auroc"] < r["auroc_hi"] and r["auroc"] > 0.8
    d = paired_auroc_diff(df, "good", "noise", n=200)
    assert d["diff"] > 0.2 and d["p"] < 0.05


def test_mcnemar():
    y = np.array([1] * 20 + [0] * 20)
    a, b = y.copy(), y.copy()
    b[:10] = 0
    r = mcnemar(y, a, b)
    assert (r["a_only_correct"], r["b_only_correct"]) == (10, 0) and r["p"] < 0.01


def test_probe_win_rate_ties_half():
    df = pd.DataFrame({"pair_id": [1, 1, 2, 2], "perturbation_type": "negation",
                       "record_type": ["original", "perturbed"] * 2, "s": [0.1, 0.9, 0.5, 0.5]})
    assert probe_win_rate(df, "s", n=50).win_rate.iloc[0] == 0.75


def test_response_level_any_sentence():
    df = pd.DataFrame({"claim_id": ["rt_1_s0", "rt_1_s1", "rt_2_s0"], "label": [0, 1, 0],
                       "task_type": "QA", "s": [0.1, 0.9, 0.2]})
    r = response_level(df, "s", 0.5).set_index("rid")
    assert r.loc["rt_1", "pred"] and r.loc["rt_1", "y"] == 1 and not r.loc["rt_2", "pred"]


def test_split_join_ignores_pubid_dtype(tmp_path):
    pd.DataFrame({"pubid": [101, 202], "split": ["dev", "test"]}).to_csv(tmp_path / "sp.csv", index=False)
    df = pd.DataFrame({"claim_id": ["a", "b", "c"], "pubid": ["101", "202", "101"], "label": [0, 1, 1]})
    out = attach_labels_and_split(df, tmp_path / "sp.csv")
    assert out.split.tolist() == ["dev", "test", "dev"] and "_k" not in out.columns


def test_load_scores_and_split(tmp_path):
    base = pd.DataFrame({"claim_id": ["a", "b"], "pubid": [1, 2], "record_type": ["original", "perturbed"]})
    pd.DataFrame({"pubid": [1, 2], "split": ["dev", "test"]}).to_csv(tmp_path / "sp.csv", index=False)
    base = attach_labels_and_split(base, tmp_path / "sp.csv")
    assert base.label.tolist() == [0, 1] and base.split.tolist() == ["dev", "test"]
    pd.DataFrame({"claim_id": ["b", "a"], "neg_mismatch": [1, 0], "hedge_mismatch": [0, 0],
                  "num_unsupported": [0.0, 0.0], "best_overlap": [0.5, 1.0]}
                 ).to_parquet(tmp_path / "x_rules.parquet")
    out, found = load_scores(base, tmp_path, "x")
    assert found == ["rules", "lexical_overlap"]
    assert out.rules.tolist() == pytest.approx([0, 1 / 3]) and out.lexical_overlap.tolist() == [0, 0.5]
