"""Unit tests for the LLM judge helpers (model-free parts)."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.llm_judge import (DEFAULT_QUESTION, answer_messages, judge_messages,  # noqa: E402
                           surprisal_summary, two_way)


def test_prompts_contain_inputs():
    m = judge_messages("Aspirin works.", "Aspirin was tested.")
    assert m[0]["role"] == "system" and "Aspirin works." in m[1]["content"]
    assert "Answer with only Yes or No" in m[1]["content"]
    assert DEFAULT_QUESTION in answer_messages("ev", None)[1]["content"]
    assert DEFAULT_QUESTION in answer_messages("ev", float("nan"))[1]["content"]
    assert "Does it work?" in answer_messages("ev", "Does it work?")[1]["content"]


def test_two_way_probability():
    r = two_way(0.0, 0.0, math.log(0.4), math.log(0.4))
    assert r["judge_p_no"] == pytest.approx(0.5) and r["judge_mass"] == pytest.approx(0.8)
    assert two_way(5.0, -5.0, 0, -10)["judge_p_no"] < 0.001
    assert two_way(1000.0, 999.0, 0, -1)["judge_p_no"] == pytest.approx(1 / (1 + math.e))  # no overflow


def test_surprisal_summary():
    s = surprisal_summary([-0.1, -2.0, -0.3])
    assert s["unc_mean_nll"] == pytest.approx(0.8) and s["unc_max_nll"] == pytest.approx(2.0)
    assert s["n_claim_tokens"] == 3
    assert surprisal_summary([])["n_claim_tokens"] == 0
