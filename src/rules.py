"""Rule-based faithfulness signals (spec: lightweight, interpretable baselines).

For each claim we find the evidence sentence with the highest content-word
overlap, then flag three mismatches:

* neg_mismatch    - claim and best evidence sentence differ in negation
* hedge_mismatch  - best evidence sentence is hedged, claim is not
* num_unsupported - fraction of the claim's numbers that appear nowhere in the
                    evidence (after normalising commas, %, trailing zeros and
                    small number words)

Caveat for the write-up: the numerical probe was built so that the new number
never occurs in the evidence, so num_unsupported is near-perfect there by
construction. Report it, but do not read it as a fair win.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

import pandas as pd

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_STOP = set("""a an the of in on at to for from by with and or but as is are was were be been
being this that these those it its which who whom whose than then there their they we our
he she his her has have had do does did into over under between among after before during
also such can will would should""".split())

_NEG = re.compile(r"\b(?:not|no|never|none|neither|nor|without|cannot|absence|lack(?:s|ed|ing)?)\b"
                  r"|n't\b|\bfail(?:s|ed)? to\b", re.I)
_HEDGE = re.compile(r"\b(?:may|might|could|possibl[ey]|likely|unlikely|probabl[ey]|perhaps|"
                    r"suggest(?:s|ed|ing)?|appear(?:s|ed)?|seem(?:s|ed)?|potential(?:ly)?|"
                    r"putative|presumabl[ey])\b", re.I)
_NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")
_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_WORDS.update({"twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "hundred": "100"})
_WORD_NUM = re.compile(r"\b(" + "|".join(_WORDS) + r")\b", re.I)


def split_evidence(text: str) -> list[str]:
    text = (text or "").strip()
    return [s for s in _SENT_SPLIT.split(text) if s.strip()] or ([text] if text else [])


def content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall((text or "").lower()) if t not in _STOP and len(t) > 1}


def has_negation(text: str) -> bool:
    return bool(_NEG.search(text or ""))


def has_hedge(text: str) -> bool:
    return bool(_HEDGE.search(text or ""))


def _norm_number(s: str) -> str:
    try:
        d = Decimal(s.replace(",", ""))
    except InvalidOperation:
        return s
    d = d.normalize()
    return format(d, "f")


def numbers(text: str) -> set[str]:
    text = text or ""
    found = {_norm_number(m.group(0)) for m in _NUMBER.finditer(text)}
    found |= {_WORDS[m.group(1).lower()] for m in _WORD_NUM.finditer(text)}
    return found


def best_sentence(claim: str, sentences: list[str]) -> tuple[int, float]:
    """Index and overlap (share of claim content words covered) of the best sentence."""
    c = content_tokens(claim)
    if not sentences:
        return -1, 0.0
    if not c:
        return 0, 0.0
    scores = [len(c & content_tokens(s)) / len(c) for s in sentences]
    i = max(range(len(scores)), key=scores.__getitem__)
    return i, scores[i]


def rule_signals(claim: str, evidence: str) -> dict:
    sents = split_evidence(evidence)
    i, overlap = best_sentence(claim, sents)
    best = sents[i] if i >= 0 else ""
    neg = int(has_negation(claim) != has_negation(best))
    hedge = int(has_hedge(best) and not has_hedge(claim))
    # Numbers: digits only in the claim (number words like "one" are too often not counts),
    # but the evidence may express them as digits or words.
    claim_nums = {_norm_number(m.group(0)) for m in _NUMBER.finditer(claim or "")}
    ev_nums = numbers(evidence)
    unsup = len(claim_nums - ev_nums) / len(claim_nums) if claim_nums else 0.0
    return {
        "neg_mismatch": neg,
        "hedge_mismatch": hedge,
        "num_unsupported": unsup,
        "n_claim_numbers": len(claim_nums),
        "best_overlap": overlap,
        "rule_any": int(neg or hedge or unsup > 0),
        "rule_score": (neg + hedge + unsup) / 3 + 1e-3 * (1 - overlap),  # tie-break on overlap
    }


def rule_frame(df: pd.DataFrame, claim_col: str = "claim", evidence_col: str = "evidence",
               id_col: str = "claim_id") -> pd.DataFrame:
    rows = [{id_col: cid, **rule_signals(c, e)}
            for cid, c, e in zip(df[id_col], df[claim_col], df[evidence_col])]
    out = pd.DataFrame(rows)
    out.insert(1, "model", "rules")
    return out
