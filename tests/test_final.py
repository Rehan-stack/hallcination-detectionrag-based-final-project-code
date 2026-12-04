"""End-to-end test of the final evaluation run on a small synthetic project."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import final  # noqa: E402

SUFFIX_COLS = {"general_nli": ["support_score", "max_contradiction"], "biomed_nli": ["support_score", "max_contradiction"],
               "summac": ["summac_halluc"], "alignscore": ["alignscore_halluc"],
               "llm": ["judge_p_no", "unc_mean_nll", "unc_max_nll"],
               "rules": ["neg_mismatch", "hedge_mismatch", "num_unsupported", "best_overlap"]}


def _scores(root, name, ids, y, rng):
    for suf, cols in SUFFIX_COLS.items():
        d = {"claim_id": ids}
        for c in cols:
            v = y * rng.uniform(0.2, 1.0) + rng.normal(0, 0.6, len(y))
            d[c] = (v > 0.5).astype(int) if c in ("neg_mismatch", "hedge_mismatch") else v
        if suf == "rules":
            d["best_overlap"] = 1 - d["best_overlap"]
        if suf == "llm":
            d["unc_mean_nll"][0] = np.nan          # exercise the NaN fill
        pd.DataFrame(d).to_parquet(root / f"results/scores_v2/{name}_{suf}.parquet")


@pytest.fixture
def project(tmp_path):
    rng = np.random.default_rng(0)
    for d in ("experiments/probe_v2", "data/processed_v2", "data/splits_v2", "results/scores_v2"):
        (tmp_path / d).mkdir(parents=True)
    pubids = np.arange(100)
    pd.DataFrame({"pubid": pubids, "split": np.where(pubids < 40, "dev", "test")}).to_csv(
        tmp_path / "data/splits_v2/pubid_split.csv", index=False)
    types = ["negation", "numerical", "hedging", "entity"]
    rows = [{"pair_id": p, "pubid": p, "perturbation_type": types[p % 4], "record_type": rt,
             "claim_id": f"p{p}_{rt}", "split": "dev" if p < 40 else "test"}
            for p in range(100) for rt in ("original", "perturbed")]
    probe = pd.DataFrame(rows)
    probe.to_parquet(tmp_path / final.SETS["probe_v2"])
    _scores(tmp_path, "probe_v2", probe.claim_id, (probe.record_type == "perturbed").astype(int).to_numpy(), rng)
    mh = pd.DataFrame({"pubid": np.repeat(pubids, 2).astype(str), "claim_id": [f"m{i}" for i in range(200)],
                       "label": np.tile([0, 1], 100)})
    mh.to_parquet(tmp_path / final.SETS["medhallu"])
    _scores(tmp_path, "medhallu", mh.claim_id, mh.label.to_numpy(), rng)
    n = 600
    rt = pd.DataFrame({"claim_id": [f"rt_{i // 5}_s{i % 5}" for i in range(n)],
                       "response_id": [i // 5 for i in range(n)], "source_id": [i // 15 for i in range(n)],
                       "task_type": np.array(["QA", "Summary", "Data2txt"])[(np.arange(n) // 15) % 3],
                       "split": np.where(np.arange(n) < 240, "dev", "test"),
                       "label": (rng.uniform(size=n) < 0.2).astype(int)})
    rt.to_parquet(tmp_path / final.SETS["ragtruth"])
    _scores(tmp_path, "ragtruth", rt.claim_id, rt.label.to_numpy(), rng)
    return tmp_path


def test_full_run_and_thresholds_are_frozen(project):
    out = final.run(project, n_boot=50)
    for f in ("claim_level_test.csv", "paired_tests_vs_alignscore.csv", "probe_winrate_test.csv",
              "composite_ablation_test.csv", "ragtruth_response_level_test.csv", "composite_coefficients.json"):
        assert (project / "results/tables_v2" / f).exists(), f
    for f in ("roc_test.png", "roc_test.pdf", "probe_winrate_test.png"):
        assert (project / "results/figures_v2" / f).exists(), f
    assert (project / "results/RESULTS_SUMMARY_v2.md").exists()
    c = out["claims"]
    assert set(c.set) == {"probe_v2", "medhallu", "ragtruth"}
    assert {"all", "QA", "Summary", "Data2txt"} <= set(c[c.set == "ragtruth"].subset)
    assert c.auroc.between(0, 1).all() and (c.auroc_lo <= c.auroc_hi).all()
    assert "alignscore" not in set(out["paired"].detector)
    assert (out["paired"].p_bootstrap_holm >= out["paired"].p_bootstrap - 1e-12).all()
    # thresholds are written once and reloaded unchanged on a second run
    th_file = project / "results/thresholds_v2/ragtruth.json"
    before = th_file.read_text()
    final.run(project, n_boot=20)
    assert th_file.read_text() == before
    assert "composite_all" in json.loads(before)


def test_holm():
    assert final.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
