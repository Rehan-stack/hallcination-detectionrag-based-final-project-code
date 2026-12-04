"""Unit tests for the rule-based signals."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rules import numbers, rule_frame, rule_signals, split_evidence  # noqa: E402

EV = ("Patients were randomised to aspirin or placebo. Aspirin reduced stroke by 25% in 1,200 patients. "
      "The drug may lower mortality. There was no difference in bleeding.")


def test_split_evidence():
    assert len(split_evidence(EV)) == 4


def test_number_normalisation():
    assert {"1200", "25"} <= numbers(EV)
    assert numbers("0.50 and 5.0 and three") == {"0.5", "5", "3"}


def test_faithful_claim_has_no_flags():
    s = rule_signals("Aspirin reduced stroke by 25% in 1,200 patients.", EV)
    assert (s["neg_mismatch"], s["hedge_mismatch"], s["num_unsupported"]) == (0, 0, 0.0)
    assert s["rule_any"] == 0


def test_negation_flip():
    s = rule_signals("Aspirin did not reduce stroke by 25% in 1,200 patients.", EV)
    assert s["neg_mismatch"] == 1
    s2 = rule_signals("There was a difference in bleeding.", EV)
    assert s2["neg_mismatch"] == 1


def test_dehedge():
    assert rule_signals("The drug lowers mortality.", EV)["hedge_mismatch"] == 1
    assert rule_signals("The drug may lower mortality.", EV)["hedge_mismatch"] == 0


def test_changed_number():
    s = rule_signals("Aspirin reduced stroke by 40% in 1,200 patients.", EV)
    assert s["num_unsupported"] == pytest.approx(0.5)
    assert s["rule_score"] > rule_signals("Aspirin reduced stroke by 25% in 1,200 patients.", EV)["rule_score"]


def test_rule_frame_columns():
    df = pd.DataFrame({"claim_id": ["a", "b"], "claim": ["x 3", "y"], "evidence": ["x 3.", ""]})
    out = rule_frame(df)
    assert list(out.columns[:2]) == ["claim_id", "model"] and out.claim_id.is_unique
    assert out.loc[0, "num_unsupported"] == 0.0
