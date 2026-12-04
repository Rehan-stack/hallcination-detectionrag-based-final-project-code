"""Phase 2 unit tests: one test group per perturbation rule + builder + split."""
import random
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

from src.perturb import (  # noqa: E402
    Perturbation, apply_spot_check, build_probe, change_number, dehedge,
    make_spot_check_sheet, negate, pubid_split, semantic_type, swap_entity, third_person,
    validity_checks, _is_plural_term,
)


# ---------------------------------------------------------------- negation
@pytest.mark.parametrize("src,expected,rule", [
    ("Cyclosporine A treatment resulted in fewer perforations compared to controls.",
     "Cyclosporine A treatment did not result in fewer perforations compared to controls.",
     "negation:insert_do_support"),
    ("A significant improvement was observed in the FOSQ score after six months.",
     "A significant improvement was not observed in the FOSQ score after six months.",
     "negation:insert_after_aux"),
    ("There was no significant difference in mortality between the two groups.",
     "There was a significant difference in mortality between the two groups.",
     "negation:no_to_article"),
    ("The intervention did not improve reading scores in the first grade.",
     "The intervention did improve reading scores in the first grade.",
     "negation:remove_not"),
])
def test_negation_rules(src, expected, rule):
    p = negate(src, NLP)
    assert p is not None and p.perturbed == expected and p.rule == rule
    assert validity_checks(src, p, src, "negation") == []


def test_negation_skips_doubly_negated_sentence():
    assert negate("No patient had no response to treatment in this cohort.", NLP) is None


# ---------------------------------------------------------------- numerical
def test_number_changed_to_value_absent_from_evidence():
    s = "Twelve patients and 43 controls were included in the final analysis."
    ev = s + " Of these, 64 completed follow-up."
    p = change_number(s, ev, random.Random(0))
    assert p is not None and p.span_before == "43"
    assert p.span_after not in {"43", "64"}
    assert validity_checks(s, p, ev, "numerical") == []


def test_decimal_places_preserved():
    s = "The mean score improved from 12.9 at baseline in the treated group."
    p = change_number(s, s, random.Random(0))
    assert p is not None and len(p.span_after.split(".")[1]) == 1


def test_years_and_type_numbers_skipped():
    assert change_number("Patients with type 2 diabetes were recruited in 2005 for the trial.",
                         "", random.Random(0)) is None


# ---------------------------------------------------------------- hedging
@pytest.mark.parametrize("src,expected,rule", [
    ("These results may be associated with lower mortality in elderly patients.",
     "These results are associated with lower mortality in elderly patients.", "hedging:modal"),
    ("The drug may reduce hepatic fibrosis in rats with bile duct ligation.",
     "The drug reduces hepatic fibrosis in rats with bile duct ligation.", "hedging:modal"),
    ("The findings suggest that vitamin D deficiency is related to fatigue.",
     "The findings show that vitamin D deficiency is related to fatigue.", "hedging:suggest_to_show"),
    ("This approach appears to be safe and effective in young children.",
     "This approach is safe and effective in young children.", "hedging:appear_to_be"),
    ("Telmisartan possibly reduces hepatic fibrosis in rats with bile duct ligation.",
     "Telmisartan reduces hepatic fibrosis in rats with bile duct ligation.", "hedging:drop_adverb"),
])
def test_hedging_rules(src, expected, rule):
    p = dehedge(src, NLP)
    assert p is not None and p.perturbed == expected and p.rule == rule
    assert validity_checks(src, p, src, "hedging") == []


def test_unhedged_sentence_returns_none():
    assert dehedge("CPAP improved sleep quality in all twelve patients.", NLP) is None


def test_third_person():
    assert [third_person(v) for v in ["reduce", "carry", "fix", "be", "play"]] == \
        ["reduces", "carries", "fixes", "is", "plays"]


# ---------------------------------------------------------------- entity control
def test_entity_swap_uses_other_abstract_same_type_and_keeps_case():
    s = "CPAP improves sleep quality in patients with idiopathic pulmonary fibrosis."
    vocab = [("p1", "Sleep Apnea", "disease"), ("p2", "Metformin", "drug"),
             ("p2", "Liver Cirrhosis", "disease")]
    p = swap_entity(s, s, "p1", ["Idiopathic Pulmonary Fibrosis", "Humans"], vocab, random.Random(0))
    assert p.span_before == "idiopathic pulmonary fibrosis"
    assert p.span_after == "liver cirrhosis" and p.rule == "entity:disease_swap"
    assert validity_checks(s, p, s, "entity") == []


def test_entity_check_tags_places_and_organs_never_swapped():
    s = "Humans in the United States had liver biopsies in this small pilot experiment."
    vocab = [("p2", "Asthma", "disease")]
    assert swap_entity(s, s, "p1", ["Humans", "United States", "Liver"], vocab, random.Random(0)) is None


@pytest.mark.parametrize("term,expected", [
    ("Hepatitis C", "disease"), ("Diabetes Mellitus", "disease"), ("Depression", "disease"),
    ("Breast Neoplasms", "disease"), ("Osteoporosis", "disease"), ("Metformin", "drug"),
    ("Vitamin D", "drug"), ("Anti-Bacterial Agents", "drug"), ("United States", None),
    ("Liver", None), ("Comorbidity", None), ("Health Education", None), ("Diagnosis", None),
    ("Stroke Volume", None), ("Control Groups", None),
    ("Vitamin D Deficiency", "disease"), ("Hepatitis B Vaccines", "drug"),
])
def test_semantic_type(term, expected):
    assert semantic_type(term) == expected


def test_negation_plural_no_is_dropped_not_replaced_by_article():
    s = "There were no significant differences comparing outcomes by age group."
    p = negate(s, NLP)
    assert p.perturbed == "There were significant differences comparing outcomes by age group."


def test_hedging_skips_subordinate_clause_and_could():
    assert dehedge("To ascertain whether this association could be replicated, it was "
                   "re-examined in 300 individuals.", NLP) is None
    assert dehedge("We could identify three subgroups of patients in the registry.", NLP) is None


def test_numbers_in_ranges_and_ci_skipped_and_percent_capped():
    assert change_number("Adults aged 40-65 were enrolled in the national screening trial.",
                         "", random.Random(0)) is None
    for seed in range(20):
        p = change_number("Overall agreement was 78% for the four-view reading protocol.",
                          "", random.Random(seed))
        assert float(p.span_after) <= 100


def test_spacing_artifact_only_counts_new_artifacts():
    s = "Rates were 26. 1% vs 40% in the two groups of patients overall."
    p = Perturbation("Rates were 26. 1% vs 52% in the two groups of patients overall.", "x", "40", "52")
    assert "spacing_artifact" not in validity_checks(s, p, s, "numerical")


# ---------------------------------------------------------------- validity
def test_validity_flags_multi_region_edit_and_unchanged():
    s = "Mortality was lower in the treated group than in controls overall."
    p = Perturbation("Mortality was higher in the treated group than in patients overall.", "x", "", "")
    assert any(r.startswith("edit_regions") for r in validity_checks(s, p, s, "entity"))
    assert "unchanged" in validity_checks(s, Perturbation(s, "x", "", ""), s, "entity")


# ---------------------------------------------------------------- split + builder
def test_pubid_split_deterministic_and_disjoint():
    a = pubid_split(range(1000))
    b = pubid_split(map(str, range(1000)))
    assert a.equals(b)
    assert 0.25 < (a.split == "dev").mean() < 0.35


ABSTRACTS = [
    ("1", "CPAP improves sleep quality in patients with idiopathic pulmonary fibrosis. "
          "Twelve patients and 43 controls were included in the final analysis. "
          "These results may be associated with lower mortality in elderly patients.",
     ["Idiopathic Pulmonary Fibrosis", "Humans", "Metformin"]),
    ("2", "There was no significant difference in mortality between the two groups of children. "
          "The findings suggest that vitamin D deficiency is related to chronic fatigue. "
          "The mean fatigue score fell from 12.9 to 9.4 after six weeks of treatment.",
     ["Fatigue", "Vitamin D Deficiency", "Chronic Fatigue Syndrome"]),
    ("3", "Liver cirrhosis was diagnosed by biopsy in 58 of the 131 patients studied. "
          "Telmisartan possibly reduces hepatic fibrosis in rats with bile duct ligation. "
          "The intervention did not improve liver function in the first month.",
     ["Liver Cirrhosis", "Telmisartan", "Hepatitis C"]),
]


def _pub_df():
    return pd.DataFrame([{"pubid": p, "evidence": e, "question": f"Q{p}?", "meshes": m}
                         for p, e, m in ABSTRACTS])


def test_build_probe_end_to_end():
    pairs, excl = build_probe(_pub_df(), NLP, n_per_type=3)
    assert set(pairs.perturbation_type) == {"negation", "numerical", "hedging", "entity"}
    assert pairs.claim_id.is_unique
    g = pairs.groupby("pair_id")
    assert (g.size() == 2).all()
    assert (g.expected_label.sum() == 1).all()
    orig = pairs[pairs.record_type == "original"]
    assert all(c in e for c, e in zip(orig.claim, orig.evidence))      # originals are verbatim evidence
    pert = pairs[pairs.record_type == "perturbed"]
    assert not any(c in e for c, e in zip(pert.claim, pert.evidence))
    assert pairs.groupby(["pubid", "perturbation_type"]).pair_id.nunique().max() == 1


def test_spot_check_roundtrip():
    pairs, _ = build_probe(_pub_df(), NLP, n_per_type=3)
    sheet = make_spot_check_sheet(pairs, frac=1.0)
    sheet["accept"] = "Y"
    sheet.loc[0, ["accept", "reason"]] = ["N", "ungrammatical"]
    kept, excl, rate = apply_spot_check(pairs, sheet)
    assert len(excl) == 1 and excl.iloc[0].pair_id not in set(kept.pair_id)
    assert len(kept) == len(pairs) - 2
    with pytest.raises(ValueError):
        apply_spot_check(pairs, sheet.assign(accept=""))


# ---------------------------------------------------------------- round-3 fixes
def test_generic_one_word_mesh_heading_not_swapped():
    s = "Four patients presented with TUR syndrome without a significant difference."
    vocab = [("p2", "Athletic Injuries", "disease")]
    assert swap_entity(s, s, "p1", ["Syndrome"], vocab, random.Random(0)) is None


def test_indicate_in_non_epistemic_sense_is_not_a_hedge():
    assert dehedge("The physician completed the scale and indicated the figure that best "
                   "represented the patient.", NLP) is None


def test_epistemic_suggest_with_results_subject_is_a_hedge():
    p = dehedge("These results suggest a role for vitamin D in chronic fatigue.", NLP)
    assert p is not None and p.perturbed.startswith("These results show")


def test_number_one_is_never_changed():
    assert change_number("So far, 1 year after the diagnosis she is still alive and well.",
                         "", random.Random(0)) is None


# ---------------------------------------------------------------- round-4 fixes (from review round 1)
def test_indicate_is_not_a_hedge():
    assert dehedge("Results indicated no significant difference between the two conditions.", NLP) is None


def test_have_suggested_becomes_have_shown():
    p = dehedge("Several studies have suggested a protective effect of folic acid on heart anomalies.", NLP)
    assert p.perturbed == "Several studies have shown a protective effect of folic acid on heart anomalies."


def test_singular_s_noun_agreement():
    p = dehedge("Type 2 diabetes may be present for several years before the diagnosis.", NLP)
    assert p.perturbed.startswith("Type 2 diabetes is present")


def test_coordinated_subject_is_skipped():
    assert dehedge("Occlusion of the aorta and infusion of hemoglobin may improve the efficacy "
                   "of cardiac life support.", NLP) is None


def test_p_values_stay_below_one():
    for seed in range(30):
        p = change_number("Complications were similar in the two groups (37% vs 31%; p = 0.6).",
                          "", random.Random(seed))
        if p and p.rule == "numerical:p_value":
            assert float(p.span_after) < 1


def test_dates_and_allele_names_skipped():
    s = "Women delivering from January 1997 through December 31, 1998 carried CYP2D6*4 alleles."
    assert change_number(s, "", random.Random(0)) is None


def test_entity_not_swapped_inside_proper_name_compound_or_after_domain_adjective():
    vocab = [("p2", "Tenosynovitis", "disease"), ("p2", "Crohn Disease", "disease")]
    for s, term in [
        ("The International Study of Asthma and Allergies in Childhood questionnaire was used.", "Asthma"),
        ("A search was conducted on dexamethasone in the treatment of asthma exacerbations in children.", "Asthma"),
        ("Expression was detected in all three uveal melanoma lines in this experiment.", "Melanoma"),
    ]:
        assert swap_entity(s, s, "p1", [term], vocab, random.Random(0), NLP) is None, s


def test_entity_free_standing_swap_still_works_with_parser():
    s = "Health care providers who care for patients with asthma in the clinic were surveyed."
    p = swap_entity(s, s, "p1", ["Asthma"], [("p2", "Osteoporosis", "disease")], random.Random(0), NLP)
    assert p is not None and p.span_after == "osteoporosis"


def test_scores_and_resistance_are_not_entities():
    assert semantic_type("Injury Severity Score") is None
    assert semantic_type("Methicillin Resistance") is None


# ---------------------------------------------------------------- round-5 fixes (from review round 2)
def test_diagnosis_and_groups_are_not_entities():
    assert semantic_type("Diagnosis-Related Groups") is None
    assert semantic_type("Delayed Diagnosis") is None


def test_entity_not_swapped_after_noun_modifier_or_next_to_slash():
    vocab = [("p2", "Dissociative Disorders", "disease"), ("p2", "Pancreatic Diseases", "disease")]
    for s, term in [
        ("Patients admitted with ST elevation myocardial infarction were studied here.", "Myocardial Infarction"),
        ("Diffuse low grade astrocytoma showed a staining pattern similar to control tissue.", "Astrocytoma"),
        ("Vitamin D deficiency/insufficiency is common in patients with kidney disease.", "Vitamin D Deficiency"),
    ]:
        assert swap_entity(s, s, "p1", [term], vocab, random.Random(0), NLP) is None, s


def test_replacement_keeps_acronyms_when_lowercased():
    s = "Strategies for the prevention of paraplegia remain poorly understood today."
    p = swap_entity(s, s, "p1", ["Paraplegia"], [("p2", "ST Elevation Myocardial Infarction", "disease")],
                    random.Random(0), NLP)
    assert p.span_after == "ST elevation myocardial infarction"


# ---------------------------------------------------------------- round-6 fixes (from review round 3)
def test_replacement_matches_grammatical_number():
    s = "In six practices the vaccines were exposed to subzero temperatures overnight."
    vocab = [("p2", "Paclitaxel", "drug"), ("p2", "Glucocorticoids", "drug")]
    for seed in range(10):
        p = swap_entity(s, s, "p1", ["Vaccines"], vocab, random.Random(seed), NLP)
        assert p is not None and p.span_after == "glucocorticoids"
    s2 = "Warfarin increases the mortality of intracerebral hemorrhage in older patients."
    vocab2 = [("p2", "Pneumococcal Vaccines", "drug"), ("p2", "Heparin", "drug")]
    for seed in range(10):
        p = swap_entity(s2, s2, "p1", ["Warfarin"], vocab2, random.Random(seed), NLP)
        assert p is not None and p.span_after == "Heparin"


def test_no_swap_after_indefinite_article():
    s = "ADR was defined as the proportion of colonoscopies with an adenoma at screening."
    assert swap_entity(s, s, "p1", ["Adenoma"], [("p2", "Melanoma", "disease")], random.Random(0), NLP) is None


def test_proteins_and_susceptibility_are_not_entities():
    assert semantic_type("Tumor Suppressor Protein p53") is None
    assert semantic_type("Disease Susceptibility") is None


def test_plural_detection():
    assert _is_plural_term("Pneumococcal Vaccines") and _is_plural_term("Cardiovascular Diseases")
    assert not any(_is_plural_term(t) for t in ["Warfarin", "Diabetes Mellitus", "Sepsis", "Hepatitis C",
                                                "Adenoma", "Diabetes", "Osteoporosis"])
