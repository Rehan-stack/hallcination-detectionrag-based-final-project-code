"""Final evaluation run (spec Phase 6-7): composite, frozen dev thresholds, one test run.

Order of operations (each step uses DEV only until step 4):
  1. load every detector score for each set (probe_v2, medhallu, ragtruth)
  2. composite = standardised logistic regression with FIXED hyper-parameters
     (C=1, balanced classes; no tuning). Dev scores for threshold selection are
     out-of-fold (5-fold, grouped by source document); the model refitted on all
     dev claims scores the test claims.
  3. thresholds (max-F1, 10%-FPR) chosen on dev and written to
     results/thresholds_v2/<set>.json. If that file exists it is LOADED, never
     recomputed, so re-running this script cannot move a threshold.
  4. test metrics with grouped-bootstrap CIs, paired AUROC tests vs AlignScore
     (Holm-corrected), McNemar at the max-F1 threshold, probe win rates,
     RAGTruth response-level results, composite ablation.
Outputs: results/tables_v2/*.csv, results/figures_v2/*.png|pdf, results/RESULTS_SUMMARY_v2.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate as ev

SETS = {"probe_v2": "experiments/probe_v2/probe_pairs_v2.parquet",
        "medhallu": "data/processed_v2/medhallu_pairs_v2.parquet",
        "ragtruth": "data/processed_v2/ragtruth_claims_v2.parquet"}
REFERENCE = "alignscore"            # strongest published single-model baseline
GROUPS = {                            # signal groups for the composite ablation
    "nli": ["general_nli_support", "general_nli_contradiction",
            "biomed_nli_support", "biomed_nli_contradiction"],
    "summac": ["summac_zs"], "alignscore": ["alignscore"], "llm_judge": ["llm_judge"],
    "uncertainty": ["uncertainty_mean", "uncertainty_max"], "rules": ["rules", "lexical_overlap"],
}
NO_LLM = [d for g, ds in GROUPS.items() if g not in ("llm_judge", "uncertainty") for d in ds]
# figure palette: validated categorical slots 1-6 (light surface), plus line styles
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
FIG_DETECTORS = ["composite_all", "llm_judge", "alignscore", "general_nli_support", "summac_zs", "rules"]
LABELS = {"composite_all": "Composite (all signals)", "composite_no_llm": "Composite (no LLM)",
          "llm_judge": "LLM judge (Qwen2.5-7B)", "alignscore": "AlignScore",
          "general_nli_support": "RoBERTa-MNLI (support)", "general_nli_contradiction": "RoBERTa-MNLI (contradiction)",
          "biomed_nli_support": "PubMedBERT-MNLI (support)", "biomed_nli_contradiction": "PubMedBERT-MNLI (contradiction)",
          "summac_zs": "SummaC-ZS", "rules": "Rules", "lexical_overlap": "Lexical overlap",
          "uncertainty_mean": "Uncertainty (mean NLL)", "uncertainty_max": "Uncertainty (max NLL)"}


# ----------------------------------------------------------------- loading
def load_set(root: Path, name: str) -> tuple[pd.DataFrame, list[str]]:
    df = ev.attach_labels_and_split(pd.read_parquet(root / SETS[name]), root / "data/splits_v2/pubid_split.csv")
    df, found = ev.load_scores(df, root / "results/scores_v2", name)
    missing = [d for g in GROUPS.values() for d in g if d not in found]
    if missing:
        raise FileNotFoundError(f"{name}: missing detector scores {missing}")
    for d in found:  # e.g. uncertainty when a claim has no tokens: fill with the dev median
        n = int(df[d].isna().sum())
        if n:
            print(f"  {name}: {n} missing {d} scores filled with the dev median")
            df[d] = df[d].fillna(df.loc[df.split == "dev", d].median())
    return df, found


# --------------------------------------------------------------- composite
def _pipe():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def fit_composite(df: pd.DataFrame, feats: list[str], n_folds: int = 5):
    """Returns (dev out-of-fold scores, test scores, fitted model, fill values)."""
    from sklearn.model_selection import GroupKFold
    dev, test = df[df.split == "dev"], df[df.split == "test"]
    fill = dev[feats].median()
    Xd, Xt, y = dev[feats].fillna(fill).to_numpy(), test[feats].fillna(fill).to_numpy(), dev.label.to_numpy()
    groups = ev.group_column(dev).to_numpy()
    oof = np.zeros(len(dev))
    for tr, va in GroupKFold(n_splits=min(n_folds, len(np.unique(groups)))).split(Xd, y, groups):
        oof[va] = _pipe().fit(Xd[tr], y[tr]).predict_proba(Xd[va])[:, 1]
    model = _pipe().fit(Xd, y)
    return oof, model.predict_proba(Xt)[:, 1], model, fill


def add_composites(df: pd.DataFrame, extra_sets: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Adds composite_all, composite_no_llm and drop-one-group ablations as score columns."""
    variants = {"composite_all": [d for g in GROUPS.values() for d in g], "composite_no_llm": NO_LLM}
    for g, ds in GROUPS.items():
        variants[f"ablate_minus_{g}"] = [d for gg, dd in GROUPS.items() if gg != g for d in dd]
    df = df.copy()
    info = {}
    for name, feats in variants.items():
        oof, te, model, fill = fit_composite(df, feats)
        df.loc[df.split == "dev", name] = oof
        df.loc[df.split == "test", name] = te
        lr = model[-1]
        info[name] = {"features": feats, "coef_standardised": dict(zip(feats, lr.coef_[0].round(4).tolist())),
                      "intercept": float(lr.intercept_[0])}
    return df, info


# -------------------------------------------------------------- thresholds
def frozen_thresholds(df: pd.DataFrame, dets: list[str], path: Path, by: str | None) -> dict:
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    return ev.freeze_thresholds(df[df.split == "dev"], dets, path, by=by)


def response_thresholds(df: pd.DataFrame, dets: list[str], path: Path) -> dict:
    """RAGTruth response level: max sentence score per response, max-F1 threshold per task on dev."""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    th = {}
    for d in dets:
        r = ev.response_level(df[df.split == "dev"], d, np.inf)
        th[d] = {t: ev.max_f1_threshold(g.y, g.score) for t, g in r.groupby("task_type")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(th, indent=2))
    return th


# ------------------------------------------------------------------- tables
def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def claim_table(test: pd.DataFrame, dets: list[str], th: dict, set_name: str, by: str | None, n_boot: int):
    rows = []
    groups = [("all", test)] + ([(str(g), d) for g, d in test.groupby(by)] if by else [])
    for gname, g in groups:
        for d in dets:
            t = th[d][gname]
            m = ev.auroc_with_ci(g, d, n=n_boot)
            f1 = ev.binary_metrics(g.label, g[d], t["max_f1"])
            fp = ev.binary_metrics(g.label, g[d], t["fpr10"])
            rows.append({"set": set_name, "subset": gname, "detector": d, "n": len(g),
                         "pos_rate": g.label.mean(), **m,
                         "f1_at_dev_maxf1": f1["f1"], "precision_at_dev_maxf1": f1["precision"],
                         "recall_at_dev_maxf1": f1["recall"],
                         "recall_at_dev_fpr10": fp["recall"], "test_fpr_at_dev_fpr10": fp["fpr"]})
    return pd.DataFrame(rows)


def paired_table(test: pd.DataFrame, dets: list[str], th: dict, set_name: str, n_boot: int):
    rows = []
    for d in dets:
        if d == REFERENCE:
            continue
        pdiff = ev.paired_auroc_diff(test, d, REFERENCE, n=n_boot)
        mc = ev.mcnemar(test.label, test[d] >= th[d]["all"]["max_f1"],
                        test[REFERENCE] >= th[REFERENCE]["all"]["max_f1"])
        rows.append({"set": set_name, "detector": d, "vs": REFERENCE, "auroc_diff": pdiff["diff"],
                     "diff_lo": pdiff["lo"], "diff_hi": pdiff["hi"], "p_bootstrap": pdiff["p"],
                     "mcnemar_detector_only_correct": mc["a_only_correct"],
                     "mcnemar_reference_only_correct": mc["b_only_correct"], "p_mcnemar": mc["p"]})
    out = pd.DataFrame(rows)
    out["p_bootstrap_holm"] = holm(out.p_bootstrap)
    out["p_mcnemar_holm"] = holm(out.p_mcnemar)
    return out


# ------------------------------------------------------------------ figures
def _style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#666666")
    ax.tick_params(colors="#666666", labelcolor="#191919")
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def roc_figure(sets: dict, out: Path):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, axes = plt.subplots(1, len(sets), figsize=(4.2 * len(sets), 4.2), sharey=True)
    for ax, (name, test) in zip(np.atleast_1d(axes), sets.items()):
        for i, d in enumerate(FIG_DETECTORS):
            fpr, tpr, _ = roc_curve(test.label, test[d])
            ax.plot(fpr, tpr, color=COLORS[i], linestyle=STYLES[i], linewidth=2,
                    label=f"{LABELS[d]} ({roc_auc_score(test.label, test[d]):.2f})")
        ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle=":")
        ax.set_title({"probe_v2": "Perturbation probe", "medhallu": "MedHallu",
                      "ragtruth": "RAGTruth (sentence level)"}[name], color="#191919")
        ax.set_xlabel("False positive rate", color="#191919")
        _style_axes(ax)
        ax.legend(fontsize=7, frameon=False, loc="lower right", labelcolor="#191919")
    np.atleast_1d(axes)[0].set_ylabel("True positive rate", color="#191919")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"roc_test.{ext}", dpi=300)
    plt.close(fig)


def winrate_figure(wr: pd.DataFrame, out: Path):
    import matplotlib.pyplot as plt
    types = ["negation", "numerical", "hedging", "entity"]
    dets = [d for d in FIG_DETECTORS if d in set(wr.detector)]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(dets)
    for i, d in enumerate(dets):
        sub = wr[wr.detector == d].set_index("perturbation_type").reindex(types)
        x = np.arange(len(types)) + (i - (len(dets) - 1) / 2) * width
        ax.bar(x, sub.win_rate, width=width - 0.02, color=COLORS[i], label=LABELS[d],
               edgecolor="white", linewidth=0.8)
        ax.errorbar(x, sub.win_rate, yerr=[sub.win_rate - sub.lo, sub.hi - sub.win_rate],
                    fmt="none", ecolor="#191919", elinewidth=0.8, capsize=2)
    ax.axhline(0.5, color="#999999", linewidth=1, linestyle=":")
    ax.text(-0.48, 0.51, "chance", color="#666666", fontsize=8, ha="left", va="bottom")
    ax.set_xticks(np.arange(len(types)), [t.capitalize() + ("\n(control)" if t == "entity" else "") for t in types])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Paired win rate (test)", color="#191919")
    _style_axes(ax)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15),
              labelcolor="#191919")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"probe_winrate_test.{ext}", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------- main
def run(root: Path, n_boot: int = 1000) -> dict:
    root = Path(root)
    tdir, fdir, thdir = root / "results/tables_v2", root / "results/figures_v2", root / "results/thresholds_v2"
    for d in (tdir, fdir, thdir):
        d.mkdir(parents=True, exist_ok=True)
    claim_rows, paired_rows, abl_rows, wr_rows, resp_rows, comp_info, tests = [], [], [], [], [], {}, {}
    for name in SETS:
        df, found = load_set(root, name)
        df, info = add_composites(df)
        comp_info[name] = info
        main = found + ["composite_all", "composite_no_llm"]
        abl = [c for c in df.columns if c.startswith("ablate_minus_")]
        by = "task_type" if name == "ragtruth" else None
        th = frozen_thresholds(df, main + abl, thdir / f"{name}.json", by)
        test = df[df.split == "test"].copy()
        tests[name] = test
        claim_rows.append(claim_table(test, main, th, name, by, n_boot))
        paired_rows.append(paired_table(test, main, th, name, n_boot))
        full = ev.auroc_with_ci(test, "composite_all", n=n_boot)["auroc"]
        for a in abl:
            r = ev.auroc_with_ci(test, a, n=n_boot)
            abl_rows.append({"set": name, "removed_group": a.replace("ablate_minus_", ""),
                             "auroc": r["auroc"], "auroc_lo": r["auroc_lo"], "auroc_hi": r["auroc_hi"],
                             "drop_vs_full": full - r["auroc"]})
        if name == "probe_v2":
            wr_rows += [ev.probe_win_rate(test, d, n=n_boot) for d in main]
        if name == "ragtruth":
            rth = response_thresholds(df, main, thdir / "ragtruth_response.json")
            for d in main:
                r = ev.response_level(test, d, np.inf)
                for t, g in r.groupby("task_type"):
                    m = ev.binary_metrics(g.y, g.score, rth[d][t])
                    resp_rows.append({"task_type": t, "detector": d, "n_responses": len(g),
                                      "pos_rate": g.y.mean(), **m})
    claims, paired = pd.concat(claim_rows), pd.concat(paired_rows)
    wr, ablation, resp = pd.concat(wr_rows), pd.DataFrame(abl_rows), pd.DataFrame(resp_rows)
    claims.to_csv(tdir / "claim_level_test.csv", index=False)
    paired.to_csv(tdir / "paired_tests_vs_alignscore.csv", index=False)
    wr.to_csv(tdir / "probe_winrate_test.csv", index=False)
    ablation.to_csv(tdir / "composite_ablation_test.csv", index=False)
    resp.to_csv(tdir / "ragtruth_response_level_test.csv", index=False)
    (tdir / "composite_coefficients.json").write_text(json.dumps(comp_info, indent=2))
    roc_figure(tests, fdir)
    winrate_figure(wr, fdir)
    write_summary(root, claims, paired, wr, ablation, resp)
    return {"claims": claims, "paired": paired, "winrate": wr, "ablation": ablation, "response": resp}


def _md(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown()
    except ImportError:  # tabulate not installed
        return "```\n" + frame.to_string() + "\n```"


def write_summary(root, claims, paired, wr, ablation, resp):
    lines = ["# Results summary (v2, test set, thresholds frozen on dev)", ""]
    for s in SETS:
        c = claims[(claims.set == s) & (claims.subset == "all")].sort_values("auroc", ascending=False)
        lines += [f"## {s}", "", "| detector | AUROC [95% CI] | F1 @ dev max-F1 | recall @ dev 10% FPR |", "|---|---|---|---|"]
        lines += [f"| {LABELS.get(r.detector, r.detector)} | {r.auroc:.3f} [{r.auroc_lo:.3f}, {r.auroc_hi:.3f}] | "
                  f"{r.f1_at_dev_maxf1:.3f} | {r.recall_at_dev_fpr10:.3f} |" for r in c.itertuples()]
        lines.append("")
    lines += ["## Probe win rates (test)", "", _md(wr.pivot(index="detector", columns="perturbation_type", values="win_rate").round(3)), ""]
    lines += ["## Composite ablation (AUROC drop when a group is removed)", "",
              _md(ablation.pivot(index="removed_group", columns="set", values="drop_vs_full").round(3)), ""]
    (Path(root) / "results/RESULTS_SUMMARY_v2.md").write_text("\n".join(lines))
