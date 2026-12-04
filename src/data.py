"""Data loading and normalisation (audit action P0-1, P1-2 prep).

Fixes the evidence bug in the original notebook: `datasets.to_pandas()` returns
numpy arrays for list-valued fields, which the old `normalize_text` stringified
as "['...' '...']". Later `ast.literal_eval` repairs then joined sentences with
no space. Everything here joins passages with a single space and never parses
reprs.

Outputs are written as *_v2 files; existing files are never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

_WS = re.compile(r"\s+")


def _join(parts: Iterable[Any]) -> str:
    out = [normalize_evidence(p) for p in parts]
    return " ".join(p for p in out if p)


def normalize_evidence(value: Any) -> str:
    """Return evidence as one clean string, passages separated by a space.

    Handles str, list, tuple, numpy array, and PubMedQA-style dicts with a
    'contexts' key. Collapses internal whitespace. Never returns a repr.
    """
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    if isinstance(value, (list, tuple, np.ndarray)):
        return _join(value)
    if isinstance(value, dict):
        if "contexts" in value:
            return normalize_evidence(value["contexts"])
        # Structured evidence (e.g. RAGTruth Data2txt): keep as compact JSON.
        return json.dumps(value, ensure_ascii=False, default=_json_default)
    return _WS.sub(" ", str(value)).strip()


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def normalize_key(text: str) -> str:
    return " ".join(str(text).lower().split())


def pair_hash(question: str, evidence: str) -> str:
    return hashlib.sha256(
        (normalize_key(question) + "||" + normalize_key(evidence)).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------- PubMedQA
def build_pubmedqa_v2(pubmed_df: pd.DataFrame) -> pd.DataFrame:
    """pubmed_df = load_from_disk(.../pubmedqa/pqa_labeled)['train'].to_pandas()."""
    df = pd.DataFrame(
        {
            "pubid": pubmed_df["pubid"].astype(str),
            "example_id": "pubmedqa_" + pubmed_df["pubid"].astype(str),
            "dataset": "PubMedQA",
            "question": pubmed_df["question"].map(normalize_evidence),
            "evidence": pubmed_df["context"].map(normalize_evidence),
            # The long answer is the abstract's conclusion and is NOT part of
            # the context. Kept as a reference only, never as a supported claim.
            "reference_answer": pubmed_df["long_answer"].map(normalize_evidence),
            "final_decision": pubmed_df["final_decision"].astype(str),
            "n_context_passages": pubmed_df["context"].map(
                lambda c: len(c["contexts"]) if isinstance(c, dict) else np.nan
            ),
            # MeSH terms: vocabulary for the entity-substitution control (Phase 2).
            "meshes": pubmed_df["context"].map(
                lambda c: [str(m) for m in c.get("meshes", [])] if isinstance(c, dict) else []
            ),
        }
    )
    df["pair_hash"] = [pair_hash(q, e) for q, e in zip(df["question"], df["evidence"])]
    return df


# ---------------------------------------------------------------- MedHallu
def build_medhallu_pairs_v2(
    med_df: pd.DataFrame, pubmed_v2: pd.DataFrame
) -> pd.DataFrame:
    """Two rows per MedHallu question: Ground Truth (label 0) and Hallucinated
    Answer (label 1), both against the same Knowledge evidence.

    Labels are MedHallu's own (medical-hallucination labels), NOT evidence-
    faithfulness labels. pubid is attached so MedHallu and the PubMedQA probe
    can be split jointly by source question.
    """
    base = pd.DataFrame(
        {
            "medhallu_idx": np.arange(len(med_df)),
            "question": med_df["Question"].map(normalize_evidence),
            "evidence": med_df["Knowledge"].map(normalize_evidence),
            "gt": med_df["Ground Truth"].map(normalize_evidence),
            "hal": med_df["Hallucinated Answer"].map(normalize_evidence),
            "difficulty": med_df["Difficulty Level"].astype(str),
            "category": med_df["Category of Hallucination"].astype(str),
        }
    )
    base["pair_hash"] = [pair_hash(q, e) for q, e in zip(base["question"], base["evidence"])]
    base = base.merge(
        pubmed_v2[["pair_hash", "pubid"]], on="pair_hash", how="left", validate="one_to_one"
    )
    missing = int(base["pubid"].isna().sum())
    if missing:
        raise ValueError(f"{missing} MedHallu rows did not map to a PubMedQA pubid")

    rows = []
    for r in base.itertuples(index=False):
        common = dict(
            pubid=r.pubid, dataset="MedHallu", question=r.question, evidence=r.evidence,
            difficulty=r.difficulty, medhallu_idx=r.medhallu_idx,
        )
        rows.append({**common, "claim_id": f"medhallu_{r.medhallu_idx}_gt",
                     "claim": r.gt, "label": 0, "category": "ground_truth"})
        rows.append({**common, "claim_id": f"medhallu_{r.medhallu_idx}_hal",
                     "claim": r.hal, "label": 1, "category": r.category})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- checks
def check_evidence_clean(series: pd.Series) -> dict:
    """Integrity report used by the Phase 1 'done when' check."""
    s = series.astype(str)
    return {
        "n": int(len(s)),
        "empty": int((s.str.strip() == "").sum()),
        "starts_with_bracket_quote": int(s.str.match(r"^\s*\[\s*['\"]").sum()),
        "glued_sentences": int(s.str.contains(r"[a-z]{2}\.[A-Z][a-z]").sum()),
    }


def build_all_v2(project_root: str | Path) -> dict:
    """Rebuild clean clinical datasets from the raw HF copies on Drive."""
    from datasets import load_from_disk

    root = Path(project_root)
    out_dir = root / "data" / "processed_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    pubmed = load_from_disk(str(root / "data/raw/pubmedqa/pqa_labeled"))["train"].to_pandas()
    med = load_from_disk(str(root / "data/raw/medhallu/pqa_labeled"))["train"].to_pandas()

    pub_v2 = build_pubmedqa_v2(pubmed)
    med_v2 = build_medhallu_pairs_v2(med, pub_v2)

    pub_v2.to_parquet(out_dir / "pubmedqa_v2.parquet", index=False)
    med_v2.to_parquet(out_dir / "medhallu_pairs_v2.parquet", index=False)

    report = {
        "pubmedqa": check_evidence_clean(pub_v2["evidence"]),
        "medhallu": check_evidence_clean(med_v2["evidence"]),
        "medhallu_rows": int(len(med_v2)),
        "medhallu_label_counts": med_v2["label"].value_counts().sort_index().to_dict(),
        "medhallu_unique_pubids": int(med_v2["pubid"].nunique()),
    }
    with open(out_dir / "phase1_data_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    return report
