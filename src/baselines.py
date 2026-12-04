"""Baseline detectors (lean path, step 4).

SummaC-ZS (Laban et al., 2022), reimplemented: the official package pins old library
versions that conflict with the Colab environment. The method is reproduced exactly at
the granularity it defines: an NLI matrix between evidence sentences and claim
sentences, cell score = P(entail) - P(contradict), claim-sentence score = max over
evidence sentences, summary score = mean over claim sentences. Our claims are single
sentences, so the score is the max over evidence sentences. Default NLI model as in the
paper: tals/albert-xlarge-vitaminc-mnli.

Hallucination score reported: summac_halluc = (1 - zs) / 2, in [0, 1], higher = less supported.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.nli import NLIScorer, split_sentences

SUMMAC_MODEL = "tals/albert-xlarge-vitaminc-mnli"


def summac_aggregate(probs: np.ndarray, idx: dict[str, int]) -> dict[str, float]:
    """probs: (n_evidence_sentences, 3) for ONE claim."""
    cell = probs[:, idx["entailment"]] - probs[:, idx["contradiction"]]
    zs = float(cell.max()) if len(cell) else 0.0
    return {"summac_zs": zs, "summac_halluc": (1.0 - zs) / 2.0, "n_evidence_sents": int(len(cell))}


def summac_zs_frame(df: pd.DataFrame, nlp=None, model_name: str = SUMMAC_MODEL,
                    claim_col: str = "claim", evidence_col: str = "evidence", id_col: str = "claim_id",
                    batch_size: int = 64, max_length: int = 256,
                    checkpoint_path: str | Path | None = None, checkpoint_every: int = 500,
                    scorer: NLIScorer | None = None) -> pd.DataFrame:
    """Score every claim; resumable from checkpoint_path."""
    if df[id_col].duplicated().any():
        raise ValueError(f"{id_col} must be unique")
    scorer = scorer or NLIScorer(model_name, max_length=max_length, batch_size=batch_size)
    done = pd.read_parquet(checkpoint_path) if checkpoint_path and Path(checkpoint_path).exists() else pd.DataFrame()
    todo = df[~df[id_col].isin(set(done.get(id_col, [])))]
    sent_cache: dict[str, list[str]] = {}
    rows = []
    for k, r in enumerate(todo.itertuples(index=False), 1):
        ev = getattr(r, evidence_col)
        if ev not in sent_cache:
            sent_cache[ev] = split_sentences(ev, nlp) or [""]
        sents = sent_cache[ev]
        probs = scorer._probs(sents, [getattr(r, claim_col)] * len(sents))
        rows.append({id_col: getattr(r, id_col), **summac_aggregate(probs, scorer.label_idx)})
        if checkpoint_path and k % checkpoint_every == 0:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_parquet(checkpoint_path, index=False); rows = []
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    if checkpoint_path:
        done.to_parquet(checkpoint_path, index=False)
    res = df[[id_col]].merge(done, on=id_col, how="left", validate="one_to_one")
    if res["summac_zs"].isna().any():
        raise RuntimeError("Some claims were not scored")
    res.insert(1, "model", model_name)
    return res
