"""NLI support scoring (audit actions P0-2, P0-3, P0-5).

Hallucination score = 1 - max_w P(entailment | window_w, claim)
  where windows are runs of consecutive evidence sentences that fit the model's
  premise budget (one-sentence overlap). A claim counts as supported if ANY
  window entails it, matching the spec's positive class ("not supported").

The old contradiction-only score is kept as a variant (max_w P(contradiction))
so v1 results can be compared side by side.

Every output row carries claim_id, so scores are joined by key, never by order.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

_SENT_FALLBACK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


# ---------------------------------------------------------------- sentences
def split_sentences(text: str, nlp=None) -> list[str]:
    text = " ".join(str(text).split())
    if not text:
        return []
    if nlp is not None:
        return [s.text.strip() for s in nlp(text).sents if s.text.strip()]
    return [s.strip() for s in _SENT_FALLBACK.split(text) if s.strip()]


def make_windows(
    sentences: Sequence[str],
    count_tokens: Callable[[str], int],
    max_tokens: int,
    overlap: int = 1,
) -> list[str]:
    """Greedy windows of consecutive sentences, each <= max_tokens where
    possible, consecutive windows sharing `overlap` sentences. A single
    sentence longer than max_tokens becomes its own window (the tokenizer
    truncates it later). Every sentence appears in at least one window.
    """
    if not sentences:
        return [""]
    windows, start, n = [], 0, len(sentences)
    while start < n:
        end = start + 1
        while end < n and count_tokens(" ".join(sentences[start:end + 1])) <= max_tokens:
            end += 1
        windows.append(" ".join(sentences[start:end]))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return windows


# ---------------------------------------------------------------- labels
_LABEL_SYNONYMS = {"entailment": ("entail", "support"),
                   "neutral": ("neutral", "not enough", "nei"),
                   "contradiction": ("contradict", "refute")}


def resolve_label_indices(id2label: dict) -> dict[str, int]:
    """Map entailment/neutral/contradiction to model output indices by NAME.
    Also accepts VitaminC/FEVER names (SUPPORTS / NOT ENOUGH INFO / REFUTES)."""
    out = {}
    for idx, name in id2label.items():
        n = str(name).lower()
        for key, syns in _LABEL_SYNONYMS.items():
            if any(sy in n for sy in syns):
                out[key] = int(idx)
    if set(out) != {"entailment", "neutral", "contradiction"}:
        raise ValueError(f"Cannot resolve NLI labels from id2label={id2label}")
    return out


def aggregate_windows(probs: np.ndarray, idx: dict[str, int]) -> dict[str, float]:
    """probs: (n_windows, 3) softmax rows for ONE claim."""
    ent = probs[:, idx["entailment"]]
    con = probs[:, idx["contradiction"]]
    best = int(np.argmax(ent))
    return {
        "max_entailment": float(ent.max()),
        "support_score": float(1.0 - ent.max()),          # primary hallucination score
        "max_contradiction": float(con.max()),            # v1-compatible variant
        "best_window_contradiction": float(con[best]),
        "best_window": best,
        "n_windows": int(len(ent)),
    }


# ---------------------------------------------------------------- scorer
@dataclass
class NLIScorer:
    model_name: str
    max_length: int = 512
    hypothesis_reserve: int = 96   # tokens kept free for the claim
    batch_size: int = 16
    device: str | None = None
    fp16: bool = True

    def __post_init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        if self.fp16 and self.device == "cuda":
            model = model.half()
        self.model = model.to(self.device).eval()
        self.label_idx = resolve_label_indices(self.model.config.id2label)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _probs(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        torch = self.torch
        out = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tokenizer(
                premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size],
                truncation="only_first", max_length=self.max_length,
                padding=True, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits.float()
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 3))

    def score_frame(
        self,
        df: pd.DataFrame,
        claim_col: str = "claim",
        evidence_col: str = "evidence",
        id_col: str = "claim_id",
        nlp=None,
        checkpoint_path: str | Path | None = None,
        checkpoint_every: int = 500,
    ) -> pd.DataFrame:
        """Score every row; resumable from checkpoint_path (parquet)."""
        if df[id_col].duplicated().any():
            raise ValueError(f"{id_col} must be unique")
        done = pd.DataFrame()
        if checkpoint_path and Path(checkpoint_path).exists():
            done = pd.read_parquet(checkpoint_path)
        todo = df[~df[id_col].isin(set(done.get(id_col, [])))]

        budget = self.max_length - self.hypothesis_reserve
        window_cache: dict[str, list[str]] = {}
        rows = []
        for k, r in enumerate(todo.itertuples(index=False), 1):
            ev = getattr(r, evidence_col)
            if ev not in window_cache:
                window_cache[ev] = make_windows(split_sentences(ev, nlp), self.count_tokens, budget)
            wins = window_cache[ev]
            claim = getattr(r, claim_col)
            probs = self._probs(wins, [claim] * len(wins))
            rows.append({id_col: getattr(r, id_col), **aggregate_windows(probs, self.label_idx)})
            if checkpoint_path and k % checkpoint_every == 0:
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_parquet(checkpoint_path, index=False)
                rows = []
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        if checkpoint_path:
            done.to_parquet(checkpoint_path, index=False)
        result = df[[id_col]].merge(done, on=id_col, how="left", validate="one_to_one")
        if result["support_score"].isna().any():
            raise RuntimeError("Some claims were not scored")
        result.insert(1, "model", self.model_name)
        return result


# ---------------------------------------------------------------- P0-3 check
def label_mapping_check(scorer: NLIScorer, n: int = 200, seed: int = 42) -> dict:
    """Accuracy on MNLI validation_matched under the model's stated id2label,
    and under every permutation, to detect a scrambled label config.

    GLUE MNLI gold labels: 0 = entailment, 1 = neutral, 2 = contradiction.
    """
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/glue", "mnli", split="validation_matched")
    ds = ds.shuffle(seed=seed).select(range(n))
    probs = scorer._probs(list(ds["premise"]), list(ds["hypothesis"]))
    pred_idx = probs.argmax(1)
    gold = np.array(ds["label"])
    names = ["entailment", "neutral", "contradiction"]

    def acc(mapping: dict[str, int]) -> float:
        inv = {v: names.index(k) for k, v in mapping.items()}
        return float((np.vectorize(inv.get)(pred_idx) == gold).mean())

    stated = acc(scorer.label_idx)
    perms = {
        str(dict(zip(names, p))): acc(dict(zip(names, p)))
        for p in itertools.permutations(range(3))
    }
    best = max(perms, key=perms.get)
    return {
        "model": scorer.model_name,
        "n": n,
        "id2label": {int(k): v for k, v in scorer.model.config.id2label.items()},
        "accuracy_stated_mapping": round(stated, 4),
        "best_permutation": best,
        "accuracy_best_permutation": round(perms[best], 4),
        "all_permutations": {k: round(v, 4) for k, v in perms.items()},
        "passes_70pct": stated >= 0.70,
    }
