"""Unit tests for the RAGTruth label rebuild (spec R23)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
spacy = pytest.importorskip("spacy")
try:
    NLP = spacy.load("en_core_web_sm")
except OSError:  # pragma: no cover
    pytest.skip("en_core_web_sm not installed", allow_module_level=True)

from src.ragtruth import (  # noqa: E402
    build_claims, evidence_and_question, label_sentences, linearise, sample_responses, _spans,
)

RESP = "The cafe opens at 9 am. It offers free parking for guests. Reviews praise the coffee."


def test_sentence_label_by_span_overlap():
    start = RESP.index("free parking")
    rows = label_sentences(RESP, [(start, start + len("free parking"))], NLP)
    assert [r["label"] for r in rows] == [0, 1, 0]
    assert rows[1]["claim"] == "It offers free parking for guests."


def test_span_crossing_sentence_boundary_labels_both():
    a = RESP.index("9 am")
    b = RESP.index("free")
    rows = label_sentences(RESP, [(a, b)], NLP)
    assert [r["label"] for r in rows] == [1, 1, 0]


def test_no_spans_all_zero_and_adjacent_span_does_not_leak():
    rows = label_sentences(RESP, [], NLP)
    assert all(r["label"] == 0 for r in rows)
    end_first = rows[0]["claim_end"]
    rows2 = label_sentences(RESP, [(end_first, end_first)], NLP)       # empty span at boundary
    assert all(r["label"] == 0 for r in rows2)


def test_spans_parsed_from_json_string_and_list():
    labs = [{"start": 3, "end": 9, "label_type": "Evident Baseless Info"}]
    assert _spans(json.dumps(labs)) == [(3, 9)]
    assert _spans(labs) == [(3, 9)]
    assert _spans([]) == []


def test_linearise_data2txt_record():
    rec = {"name": "Cafe Nero", "attributes": {"WiFi": "free", "OutdoorSeating": False},
           "review_info": [{"review_text": "Great coffee", "stars": 5}]}
    out = linearise(rec)
    assert "name: Cafe Nero." in out
    assert "attributes WiFi: free." in out
    assert "attributes OutdoorSeating: False." in out
    assert "review info review text: Great coffee." in out


def test_evidence_and_question_per_task():
    ev, q = evidence_and_question("QA", {"question": "When?", "passages": "Passage one.\n Passage two."})
    assert q == "When?" and ev == "Passage one. Passage two."
    ev, q = evidence_and_question("Summary", "Some   news text.")
    assert ev == "Some news text." and q == ""
    ev, _ = evidence_and_question("Data2txt", json.dumps({"name": "X", "city": "Y"}))
    assert ev == "name: X. city: Y."


def _toy_raw():
    rows = []
    for i in range(12):
        task = ["QA", "Summary", "Data2txt"][i % 3]
        split = "test" if i < 6 else "train"
        rows.append({"id": i, "source_id": 100 + i, "model": "m", "split": split, "quality": "good",
                     "labels": [] if i % 2 else [{"start": 0, "end": 4}],
                     "response": RESP, "task_type": task,
                     "source_info": {"question": "Q?", "passages": "P."} if task == "QA" else "Text."})
    rows.append({**rows[0], "id": 99, "quality": "truncated"})
    return pd.DataFrame(rows)


def test_sampling_is_per_task_quality_filtered_and_source_disjoint():
    s = sample_responses(_toy_raw(), n_test=2, n_dev=2)
    assert 99 not in set(s["id"])
    assert set(s.groupby(["task_type", "eval_split"]).size()) == {2}
    assert not set(s[s.eval_split == "dev"].source_id) & set(s[s.eval_split == "test"].source_id)


def test_build_claims_ids_and_response_label_consistent():
    s = sample_responses(_toy_raw(), n_test=2, n_dev=2)
    claims, responses = build_claims(s, NLP)
    assert claims.claim_id.is_unique
    assert (responses.response_label == responses.any_sentence_label).all()
    assert set(claims.split) == {"dev", "test"}
