"""RAGTruth: transparent rebuild of sentence- and response-level labels (lean path, step 3).

Replaces the v1 split files, whose generating code was not in the notebook (audit K7).

* Labels: RAGTruth annotates hallucinated character spans in each response.
  Sentence label = 1 if the sentence overlaps ANY annotated span (all label types,
  including implicit_true, count: none of them is supported by the given evidence).
  Response label = 1 if the response has any span.
* Splits: RAGTruth's official train/test split. Test = official test.
  Dev = sampled from official train (train and test share no source documents).
* Quality: only responses with quality == "good" (drops truncated responses and
  incorrect refusals). Documented sampling decision.
* Evidence: Summary = source text; QA = passages (question kept separately);
  Data2txt = structured record linearised to "key: value." sentences, because NLI
  models handle raw JSON poorly.
* Sample (lean path): n_test / n_dev responses per task type, seeded.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

TASKS = ("QA", "Summary", "Data2txt")


# ---------------------------------------------------------------- evidence
def linearise(obj: Any, prefix: str = "") -> list[str]:
    """Structured record -> list of 'key: value.' strings (nested keys joined by ' ')."""
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix} {k}".strip().replace("_", " ")
            out.extend(linearise(v, key))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(linearise(item, prefix))
    else:
        if obj is None or (isinstance(obj, str) and not obj.strip()):
            return out
        val = str(obj).strip()
        s = f"{prefix}: {val}" if prefix else val
        out.append(s if s.endswith((".", "!", "?")) else s + ".")
    return out


def _maybe_json(x: Any) -> Any:
    if isinstance(x, str):
        t = x.strip()
        if t[:1] in "{[":
            try:
                return json.loads(t)
            except json.JSONDecodeError:
                return x
    return x


def evidence_and_question(task_type: str, source_info: Any) -> tuple[str, str]:
    info = _maybe_json(source_info)
    if task_type == "QA" and isinstance(info, dict):
        q = str(info.get("question", "")).strip()
        passages = info.get("passages", "")
        if isinstance(passages, (list, tuple)):
            passages = " ".join(map(str, passages))
        return " ".join(str(passages).split()), q
    if task_type == "Data2txt" and isinstance(info, (dict, list)):
        return " ".join(linearise(info)), ""
    if isinstance(info, (dict, list)):
        return " ".join(linearise(info)), ""
    return " ".join(str(info).split()), ""


# ---------------------------------------------------------------- labels
def _spans(labels: Any) -> list[tuple[int, int]]:
    labels = _maybe_json(labels)
    if labels is None or (isinstance(labels, float)):
        return []
    out = []
    for lab in labels:
        lab = _maybe_json(lab)
        if isinstance(lab, dict) and "start" in lab and "end" in lab:
            out.append((int(lab["start"]), int(lab["end"])))
    return out


def label_sentences(response: str, spans: list[tuple[int, int]], nlp) -> list[dict]:
    """Split a response into sentences with char offsets; label by span overlap."""
    doc = nlp(response)
    rows = []
    for k, s in enumerate(doc.sents):
        text = s.text.strip()
        if not text:
            continue
        a, b = s.start_char, s.end_char
        hit = any(sa < b and sb > a for sa, sb in spans)      # half-open overlap
        rows.append({"sent_idx": k, "claim": text, "claim_start": a, "claim_end": b,
                     "label": int(hit)})
    return rows


# ---------------------------------------------------------------- build
def load_raw(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    resp = pd.read_json(raw_dir / "response.jsonl", lines=True)
    src = pd.read_json(raw_dir / "source_info.jsonl", lines=True)
    df = resp.merge(src, on="source_id", how="left", validate="many_to_one")
    if df["task_type"].isna().any():
        raise ValueError("responses without a source record")
    return df


def sample_responses(df: pd.DataFrame, n_test: int = 200, n_dev: int = 100,
                     seed: int = 42) -> pd.DataFrame:
    good = df[df["quality"] == "good"]
    rng = random.Random(seed)
    picks = []
    for task in TASKS:
        for split_name, official, n in (("test", "test", n_test), ("dev", "train", n_dev)):
            pool = good[(good.task_type == task) & (good.split == official)]
            ids = sorted(pool["id"].tolist())
            rng.shuffle(ids)
            chosen = set(ids[:n])
            picks.append(pool[pool["id"].isin(chosen)].assign(eval_split=split_name))
    out = pd.concat(picks, ignore_index=True)
    assert not (set(out[out.eval_split == "dev"].source_id) & set(out[out.eval_split == "test"].source_id)), \
        "dev and test share a source"
    return out


def build_claims(sample: pd.DataFrame, nlp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (claims, responses)."""
    claim_rows, resp_rows = [], []
    for r in sample.itertuples(index=False):
        evidence, question = evidence_and_question(r.task_type, r.source_info)
        spans = _spans(r.labels)
        sents = label_sentences(str(r.response), spans, nlp)
        resp_rows.append({"response_id": int(r.id), "source_id": int(r.source_id),
                          "task_type": r.task_type, "model": r.model, "split": r.eval_split,
                          "n_spans": len(spans), "response_label": int(bool(spans)),
                          "n_sentences": len(sents)})
        for s in sents:
            claim_rows.append({"claim_id": f"rt_{int(r.id)}_s{s['sent_idx']}",
                               "response_id": int(r.id), "source_id": int(r.source_id),
                               "task_type": r.task_type, "model": r.model, "split": r.eval_split,
                               "claim": s["claim"], "claim_start": s["claim_start"],
                               "claim_end": s["claim_end"], "label": s["label"],
                               "evidence": evidence, "question": question})
    claims, responses = pd.DataFrame(claim_rows), pd.DataFrame(resp_rows)
    assert claims.claim_id.is_unique
    # a response is positive iff at least one of its sentences is (spans inside the text)
    agg = claims.groupby("response_id").label.max()
    responses["any_sentence_label"] = responses.response_id.map(agg).fillna(0).astype(int)
    return claims, responses
