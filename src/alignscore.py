"""AlignScore baseline (Zha et al., 2023), loaded directly from the official checkpoint.

The official package pins old dependencies, so we rebuild its inference path:
* model      = RoBERTa-large encoder + pooler, then the 3-way head `tri_layer`
               (index 0 = ALIGNED, as in the official `nli_sp` mode)
* chunking   = evidence split into sentence-aligned chunks of <= 350 words
               (the official default chunk size)
* aggregation= max over chunks of P(aligned); our claims are single sentences,
               so the official mean over claim sentences is the identity here.
Output: alignscore (P aligned, higher = supported) and alignscore_halluc = 1 - alignscore.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.nli import split_sentences

ALIGNSCORE_REPO = "yzha/AlignScore"
ALIGNSCORE_CKPT = "AlignScore-large.ckpt"
ALIGNSCORE_BASE = "roberta-large"
ALIGNED = 0


def chunk_evidence(text: str, chunk_words: int = 350, nlp=None) -> list[str]:
    """Pack whole sentences into chunks of at most `chunk_words` words."""
    chunks, cur, n = [], [], 0
    for s in split_sentences(text, nlp):
        w = len(s.split())
        if cur and n + w > chunk_words:
            chunks.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks or [""]


def split_state_dict(sd: dict) -> tuple[dict, dict]:
    """Lightning state_dict -> (RoBERTa encoder weights, tri_layer weights)."""
    base = {k[len("base_model."):]: v for k, v in sd.items() if k.startswith("base_model.")}
    tri = {k[len("tri_layer."):]: v for k, v in sd.items() if k.startswith("tri_layer.")}
    if not base or set(tri) != {"weight", "bias"}:
        raise KeyError("checkpoint does not look like AlignScore (base_model.* / tri_layer.*)")
    return base, tri


def aggregate_chunks(p_aligned: np.ndarray) -> dict:
    a = float(np.max(p_aligned))
    return {"alignscore": a, "alignscore_halluc": 1.0 - a,
            "best_chunk": int(np.argmax(p_aligned)), "n_chunks": int(len(p_aligned))}


class AlignScorer:
    def __init__(self, ckpt_path=None, device=None, fp16=True, batch_size=32, max_length=512):
        import torch
        from transformers import AutoTokenizer, RobertaConfig, RobertaModel

        if ckpt_path is None:
            from huggingface_hub import hf_hub_download
            ckpt_path = hf_hub_download(ALIGNSCORE_REPO, ALIGNSCORE_CKPT)
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size, self.max_length = batch_size, max_length
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        base_sd, tri_sd = split_state_dict(ck["state_dict"])
        del ck

        self.tok = AutoTokenizer.from_pretrained(ALIGNSCORE_BASE)
        self.base = RobertaModel(RobertaConfig.from_pretrained(ALIGNSCORE_BASE), add_pooling_layer=True)
        missing, unexpected = self.base.load_state_dict(base_sd, strict=False)
        bad = [k for k in list(missing) + list(unexpected) if "position_ids" not in k]
        if bad:
            raise RuntimeError(f"AlignScore weights did not load cleanly: {bad[:10]}")
        self.tri = torch.nn.Linear(self.base.config.hidden_size, 3)
        self.tri.load_state_dict(tri_sd)
        dtype = torch.float16 if (fp16 and self.device == "cuda") else torch.float32
        self.base.to(self.device, dtype).eval()
        self.tri.to(self.device, dtype).eval()

    def p_aligned(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(premises), self.batch_size):
                p, h = premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size]
                try:
                    enc = self.tok(p, h, truncation="only_first", max_length=self.max_length,
                                   padding=True, return_tensors="pt")
                except Exception:
                    enc = self.tok(p, h, truncation="longest_first", max_length=self.max_length,
                                   padding=True, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                pooled = self.base(**enc).pooler_output
                probs = torch.softmax(self.tri(pooled).float(), dim=-1)[:, ALIGNED]
                out.append(probs.cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def score_frame(self, df: pd.DataFrame, claim_col="claim", evidence_col="evidence",
                    id_col="claim_id", nlp=None, checkpoint_path=None, checkpoint_every=500,
                    chunk_words=350) -> pd.DataFrame:
        done = pd.DataFrame()
        if checkpoint_path and Path(checkpoint_path).exists():
            done = pd.read_parquet(checkpoint_path)
        todo = df[~df[id_col].isin(set(done[id_col]) if len(done) else set())]
        rows = done.to_dict("records")
        for start in range(0, len(todo), checkpoint_every):
            block = todo.iloc[start:start + checkpoint_every]
            pairs = []  # (row position in block, chunk, claim)
            for j, (c, e) in enumerate(zip(block[claim_col], block[evidence_col])):
                pairs += [(j, ch, c) for ch in chunk_evidence(e, chunk_words, nlp)]
            order = sorted(range(len(pairs)), key=lambda k: len(pairs[k][1]))  # length-sorted batches
            probs = np.empty(len(pairs))
            probs[order] = self.p_aligned([pairs[k][1] for k in order], [pairs[k][2] for k in order])
            owner = np.array([p[0] for p in pairs])
            for j, cid in enumerate(block[id_col]):
                rows.append({id_col: cid, "model": "alignscore-large", **aggregate_chunks(probs[owner == j])})
            if checkpoint_path:
                pd.DataFrame(rows).to_parquet(checkpoint_path, index=False)
            print(f"  {len(rows)}/{len(df)}", flush=True)
        out = pd.DataFrame(rows)
        return df[[id_col]].merge(out, on=id_col, how="left", validate="one_to_one")
