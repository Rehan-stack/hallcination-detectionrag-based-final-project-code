"""Evaluation protocol (spec Phase 7).

Protocol: thresholds are chosen on DEV only, written to a frozen JSON file, and
the TEST set is scored once at the end with those frozen thresholds.

Score convention: every detector score is oriented so that HIGHER = more likely
unsupported (positive class).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# detector name -> (score-file suffix, column or callable on the merged frame)
DETECTORS = {
    "general_nli_support": ("general_nli", "support_score"),
    "general_nli_contradiction": ("general_nli", "max_contradiction"),
    "biomed_nli_support": ("biomed_nli", "support_score"),
    "biomed_nli_contradiction": ("biomed_nli", "max_contradiction"),
    "summac_zs": ("summac", "summac_halluc"),
    "alignscore": ("alignscore", "alignscore_halluc"),
    "llm_judge": ("llm", "judge_p_no"),
    "uncertainty_mean": ("llm", "unc_mean_nll"),
    "uncertainty_max": ("llm", "unc_max_nll"),
    "rules": ("rules", lambda d: (d.neg_mismatch + d.hedge_mismatch + d.num_unsupported) / 3),
    "lexical_overlap": ("rules", lambda d: 1 - d.best_overlap),
}


# ----------------------------------------------------------------- loading
def attach_labels_and_split(df: pd.DataFrame, split_csv: Path | None = None) -> pd.DataFrame:
    df = df.copy()
    if "label" not in df.columns and "record_type" in df.columns:
        df["label"] = (df.record_type == "perturbed").astype(int)
    if "split" not in df.columns:
        if split_csv is None or "pubid" not in df.columns:
            raise ValueError("no split column and no pubid split file to attach one")
        sp = pd.read_csv(split_csv, dtype=str)
        key = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        sp = sp.assign(_k=key(sp.pubid))[["_k", "split"]].drop_duplicates()
        df = (df.assign(_k=key(df.pubid))
                .merge(sp, on="_k", how="left", validate="many_to_one").drop(columns="_k"))
        if df.split.isna().any():
            raise ValueError(f"{df.split.isna().sum()} rows have no split")
    return df


def group_column(df: pd.DataFrame) -> pd.Series:
    """Resampling unit for the bootstrap: source document, else response, else claim."""
    for c in ("source_id", "pubid"):
        if c in df.columns:
            return df[c].astype(str)
    if "response_id" in df.columns:
        return df.response_id.astype(str)
    return df.claim_id.astype(str).str.replace(r"_s\d+$", "", regex=True)


def load_scores(base: pd.DataFrame, scores_dir: Path, set_name: str,
                detectors: dict = DETECTORS) -> tuple[pd.DataFrame, list[str]]:
    """Merge every available detector score onto base (one row per claim_id)."""
    out = base.copy()
    found, cache = [], {}
    for name, (suffix, col) in detectors.items():
        f = Path(scores_dir) / f"{set_name}_{suffix}.parquet"
        if not f.exists():
            continue
        if suffix not in cache:
            s = pd.read_parquet(f)
            assert s.claim_id.is_unique and len(s) == len(base), f"{f.name}: incomplete or duplicated"
            cache[suffix] = base[["claim_id"]].merge(s, on="claim_id", how="left", validate="one_to_one")
        s = cache[suffix]
        out[name] = (col(s) if callable(col) else s[col]).to_numpy()
        found.append(name)
    return out, found


# -------------------------------------------------------------- thresholds
def max_f1_threshold(y, s) -> float:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    cands = np.unique(s)
    best_t, best_f = cands[-1], -1.0
    for t in cands:
        p = s >= t
        tp = (p & (y == 1)).sum()
        f = 2 * tp / (p.sum() + (y == 1).sum()) if tp else 0.0
        if f > best_f:
            best_f, best_t = f, t
    return float(best_t)


def fpr_threshold(y, s, fpr: float = 0.10) -> float:
    """Smallest threshold whose dev FPR is <= fpr (rule: predict positive if s >= t)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    neg = np.sort(s[y == 0])
    for t in np.unique(s):
        if (neg >= t).mean() <= fpr:
            return float(t)
    return float(np.nextafter(s.max(), np.inf))


def freeze_thresholds(dev: pd.DataFrame, detectors: list[str], path: Path,
                      by: str | None = None) -> dict:
    """Compute dev thresholds (overall and, if `by` given, per group) and write them once."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} is frozen; delete it deliberately to re-freeze")
    th = {}
    groups = [("all", dev)] + ([(g, d) for g, d in dev.groupby(by)] if by else [])
    for det in detectors:
        th[det] = {}
        for g, d in groups:
            th[det][str(g)] = {"max_f1": max_f1_threshold(d.label, d[det]),
                               "fpr10": fpr_threshold(d.label, d[det]),
                               "n_dev": int(len(d)), "dev_pos_rate": float(d.label.mean())}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(th, indent=2))
    return th


# ------------------------------------------------------------------ metrics
def binary_metrics(y, s, t) -> dict:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    p = s >= t
    tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
    fn = int((~p & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / max(int((y == 0).sum()), 1)}


def _auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def grouped_bootstrap(df: pd.DataFrame, fn, n: int = 1000, seed: int = 42) -> np.ndarray:
    """fn(sub_df) -> float, resampling whole groups with replacement."""
    rng = np.random.default_rng(seed)
    g = group_column(df).to_numpy()
    uniq, inv = np.unique(g, return_inverse=True)
    idx_by_group = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([idx_by_group[k] for k in pick])
        vals.append(fn(df.iloc[rows]))
    return np.asarray(vals, dtype=float)


def ci(vals) -> tuple[float, float]:
    vals = vals[~np.isnan(vals)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (np.nan, np.nan)


def auroc_with_ci(df, det, n=1000, seed=42) -> dict:
    point = _auc(df.label, df[det])
    lo, hi = ci(grouped_bootstrap(df, lambda d: _auc(d.label, d[det]), n, seed))
    return {"auroc": point, "auroc_lo": lo, "auroc_hi": hi,
            "auprc": average_precision_score(df.label, df[det]) if df.label.nunique() == 2 else np.nan}


def paired_auroc_diff(df, det_a, det_b, n=1000, seed=42) -> dict:
    """AUROC(a) - AUROC(b) on the same claims, grouped bootstrap; p = two-sided."""
    d0 = _auc(df.label, df[det_a]) - _auc(df.label, df[det_b])
    boots = grouped_bootstrap(df, lambda d: _auc(d.label, d[det_a]) - _auc(d.label, d[det_b]), n, seed)
    boots = boots[~np.isnan(boots)]
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    lo, hi = ci(boots)
    return {"diff": d0, "lo": lo, "hi": hi, "p": float(p)}


def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on correctness of two thresholded detectors."""
    from scipy.stats import binomtest
    y = np.asarray(y)
    ca, cb = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "p": float(p)}


def probe_win_rate(df: pd.DataFrame, det: str, n=1000, seed=42) -> pd.DataFrame:
    """Per perturbation type: share of pairs where perturbed scores above original (ties = 0.5)."""
    w = df.pivot_table(index=["pair_id", "perturbation_type"], columns="record_type",
                       values=det).reset_index()
    w["win"] = (w.perturbed > w.original) + 0.5 * (w.perturbed == w.original)
    rng = np.random.default_rng(seed)
    rows = []
    for t, g in w.groupby("perturbation_type"):
        v = g.win.to_numpy()
        boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
        rows.append({"detector": det, "perturbation_type": t, "n_pairs": len(v),
                     "win_rate": v.mean(), "lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5)})
    return pd.DataFrame(rows)


def response_level(df: pd.DataFrame, det: str, t: float) -> pd.DataFrame:
    """RAGTruth: a response is flagged if any of its sentences reaches the threshold."""
    rid = df.claim_id.astype(str).str.replace(r"_s\d+$", "", regex=True)
    agg = df.assign(rid=rid, flag=df[det] >= t).groupby("rid").agg(
        task_type=("task_type", "first"), y=("label", "max"), pred=("flag", "max"), score=(det, "max"))
    return agg.reset_index()
