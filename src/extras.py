"""Two spec items added after the main test run (read-only: frozen thresholds are loaded, never refit).

1. Probe recall by perturbation type (the spec's primary outcome): share of edited
   test claims flagged at the frozen dev thresholds, with Wilson 95% CIs, plus the
   false-alarm rate on the unedited originals of the same type.
2. RAGTruth response-level comparison with the published baselines (Niu et al., 2024, Table 5),
   with a flag-everything reference row, since F1 depends heavily on the positive rate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate as ev
from src import final as F

MAIN = ["composite_all", "composite_no_llm", "llm_judge", "alignscore", "general_nli_support",
        "general_nli_contradiction", "biomed_nli_support", "biomed_nli_contradiction", "summac_zs",
        "rules", "lexical_overlap", "uncertainty_mean", "uncertainty_max"]

# Niu et al. (2024), RAGTruth, ACL, Table 5: response-level detection (%), test set of 450 instances
PUBLISHED = [
    ("Prompt (gpt-3.5-turbo)", 18.8, 84.4, 30.8, 65.1, 95.5, 77.4, 23.4, 89.2, 37.1),
    ("Prompt (gpt-4-turbo)", 33.2, 90.6, 45.6, 64.3, 100.0, 78.3, 31.5, 97.6, 47.6),
    ("SelfCheckGPT (gpt-3.5-turbo)", 35.0, 58.0, 43.7, 68.2, 82.8, 74.8, 31.1, 56.5, 40.1),
    ("LMvLM (gpt-4-turbo)", 18.7, 76.9, 30.1, 68.0, 76.7, 72.1, 23.3, 81.9, 36.2),
    ("Finetuned Llama-2-13B", 61.6, 76.3, 68.2, 85.4, 91.0, 88.1, 64.0, 54.9, 59.1),
]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    # clamp so the interval always contains p (floating-point rounding at p = 0 or 1)
    return (max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half)))


def probe_recall(test: pd.DataFrame, th: dict, dets: list[str]) -> pd.DataFrame:
    rows = []
    for d in dets:
        for t, g in test.groupby("perturbation_type"):
            pos, neg = g[g.record_type == "perturbed"], g[g.record_type == "original"]
            for rule in ("max_f1", "fpr10"):
                thr = th[d]["all"][rule]
                k = int((pos[d] >= thr).sum())
                lo, hi = wilson(k, len(pos))
                rows.append({"detector": d, "perturbation_type": t, "threshold_rule": rule,
                             "n_pairs": len(pos), "recall": k / len(pos), "lo": lo, "hi": hi,
                             "false_alarm_on_originals": float((neg[d] >= thr).mean())})
    return pd.DataFrame(rows)


def ragtruth_comparison(test: pd.DataFrame, rth: dict, dets: list[str]) -> pd.DataFrame:
    rows = []
    for d in dets:
        r = ev.response_level(test, d, np.inf)
        r["pred"] = [s >= rth[d][t] for s, t in zip(r.score, r.task_type)]
        row = {"method": F.LABELS.get(d, d), "source": "this study (sample, dev-tuned threshold)"}
        for t, g in list(r.groupby("task_type")) + [("Overall", r)]:
            m = ev.binary_metrics(g.y, g.pred.astype(float), 0.5)
            row.update({f"{t} P": 100 * m["precision"], f"{t} R": 100 * m["recall"], f"{t} F1": 100 * m["f1"]})
        rows.append(row)
    # flag-everything reference: recall 100, precision = positive rate
    r = ev.response_level(test, dets[0], np.inf)
    row = {"method": "Flag every response (reference)", "source": "this study (sample)"}
    for t, g in list(r.groupby("task_type")) + [("Overall", r)]:
        p = g.y.mean()
        row.update({f"{t} P": 100 * p, f"{t} R": 100.0, f"{t} F1": 100 * 2 * p / (1 + p)})
    rows.append(row)
    for name, *v in PUBLISHED:
        rows.append({"method": name, "source": "Niu et al. (2024), Table 5",
                     "QA P": v[0], "QA R": v[1], "QA F1": v[2], "Data2txt P": v[3], "Data2txt R": v[4],
                     "Data2txt F1": v[5], "Summary P": v[6], "Summary R": v[7], "Summary F1": v[8]})
    cols = ["method", "source"] + [f"{t} {m}" for t in ("QA", "Data2txt", "Summary", "Overall") for m in ("P", "R", "F1")]
    return pd.DataFrame(rows)[cols]


def recall_figure(rec: pd.DataFrame, out: Path):
    import matplotlib.pyplot as plt
    types = ["negation", "numerical", "hedging", "entity"]
    sub_all = rec[rec.threshold_rule == "fpr10"]
    dets = [d for d in F.FIG_DETECTORS if d in set(sub_all.detector)]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(dets)
    for i, d in enumerate(dets):
        sub = sub_all[sub_all.detector == d].set_index("perturbation_type").reindex(types)
        x = np.arange(len(types)) + (i - (len(dets) - 1) / 2) * width
        ax.bar(x, sub.recall, width=width - 0.02, color=F.COLORS[i], label=F.LABELS[d],
               edgecolor="white", linewidth=0.8)
        ax.errorbar(x, sub.recall, yerr=[np.clip(sub.recall - sub.lo, 0, None), np.clip(sub.hi - sub.recall, 0, None)],
                    fmt="none", ecolor="#191919", elinewidth=0.8, capsize=2)
    ax.set_xticks(np.arange(len(types)), [t.capitalize() + ("\n(control)" if t == "entity" else "") for t in types])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall on edited claims (test)", color="#191919")
    ax.set_title("Probe recall at the dev threshold for 10% false positives", color="#191919", fontsize=10)
    F._style_axes(ax)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15),
              labelcolor="#191919")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"probe_recall_test.{ext}", dpi=300)
    plt.close(fig)


def run(root: Path) -> dict:
    root = Path(root)
    tdir, fdir, thdir = root / "results/tables_v2", root / "results/figures_v2", root / "results/thresholds_v2"
    for f in ("probe_v2.json", "ragtruth_response.json"):
        if not (thdir / f).exists():
            raise FileNotFoundError(f"{f} missing: run src.final.run first (thresholds must already be frozen)")

    df, _ = F.load_set(root, "probe_v2")
    df, _ = F.add_composites(df)
    dets = [d for d in MAIN if d in df.columns]
    rec = probe_recall(df[df.split == "test"], json.loads((thdir / "probe_v2.json").read_text()), dets)
    rec.to_csv(tdir / "probe_recall_by_type_test.csv", index=False)
    recall_figure(rec, fdir)

    df, _ = F.load_set(root, "ragtruth")
    df, _ = F.add_composites(df)
    rth = json.loads((thdir / "ragtruth_response.json").read_text())
    dets = [d for d in MAIN if d in rth]
    comp = ragtruth_comparison(df[df.split == "test"], rth, dets)
    comp.to_csv(tdir / "ragtruth_vs_published.csv", index=False)
    return {"probe_recall": rec, "ragtruth_vs_published": comp}
