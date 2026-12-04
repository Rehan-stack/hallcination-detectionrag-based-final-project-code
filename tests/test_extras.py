"""Tests for the probe-recall table and the RAGTruth published comparison."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import extras, final  # noqa: E402
from test_final import project  # noqa: E402,F401  (fixture)


def test_wilson():
    lo, hi = extras.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert all(v != v for v in extras.wilson(0, 0))  # NaNs


def test_probe_recall_counts():
    test = pd.DataFrame({"perturbation_type": "negation", "record_type": ["original", "perturbed"] * 2,
                         "s": [0.1, 0.9, 0.6, 0.4]})
    th = {"s": {"all": {"max_f1": 0.5, "fpr10": 0.95}}}
    r = extras.probe_recall(test, th, ["s"]).set_index("threshold_rule")
    assert r.loc["max_f1", "recall"] == 0.5 and r.loc["max_f1", "false_alarm_on_originals"] == 0.5
    assert r.loc["fpr10", "recall"] == 0.0


def test_extras_run_requires_frozen_thresholds(project):  # noqa: F811
    with pytest.raises(FileNotFoundError):
        extras.run(project)
    final.run(project, n_boot=20)
    out = extras.run(project)
    rec, comp = out["probe_recall"], out["ragtruth_vs_published"]
    assert set(rec.perturbation_type) == {"negation", "numerical", "hedging", "entity"}
    assert rec.recall.between(0, 1).all()
    flag_all = comp[comp.method.str.startswith("Flag every")].iloc[0]
    assert flag_all["QA R"] == 100.0
    assert (comp.source == "Niu et al. (2024), Table 5").sum() == 5
    assert (project / "results/figures_v2/probe_recall_test.png").exists()


def test_wilson_contains_p_at_extremes():
    for k, n in [(80, 80), (0, 80), (98, 98)]:
        lo, hi = extras.wilson(k, n)
        assert lo <= k / n <= hi
