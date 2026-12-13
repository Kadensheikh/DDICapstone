"""Offline tests for src/ddi/data/filters.py (WO-004).

Every test uses a few made-up rows and a tiny made-up drug table, so the
whole file runs in about a second and never touches the 287 MB edge file.
The drug IDs (1, 2, 3, ...) are made up; the sentences imitate real label text.
"""

import pandas as pd
import pytest

from ddi.data import filters

# ---------------------------------------------------------------------------
# A tiny drug table (like data/processed/drugs.csv)
# ---------------------------------------------------------------------------

WARFARIN, ASPIRIN, NOREPINEPHRINE, CALCIUM, METHAMIDOPHOS = 1, 2, 3, 4, 5
MPA, HYDROCODONE, ACETAMINOPHEN, DEXTROAMPHETAMINE, AMPHETAMINE = 6, 7, 8, 9, 10
ESTRADIOL_VALERATE, DIENOGEST, LIDOCAINE, EPINEPHRINE, RITONAVIR, LEVOTHYROXINE = 11, 12, 13, 14, 15, 16

DRUGS = pd.DataFrame([
    {"drug_id": WARFARIN, "name": "Warfarin", "all_names": "WARFARIN SODIUM;Warfarin", "has_label": True},
    {"drug_id": ASPIRIN, "name": "Aspirin", "all_names": "ASPIRIN;Aspirin", "has_label": True},
    {"drug_id": NOREPINEPHRINE, "name": "Norepinephrine", "all_names": "LEVOPHED;Norepinephrine", "has_label": True},
    {"drug_id": CALCIUM, "name": "Calcium", "all_names": "Calcium", "has_label": False},
    {"drug_id": METHAMIDOPHOS, "name": "Methamidophos", "all_names": "Methamidophos", "has_label": False},
    {"drug_id": MPA, "name": "MEDROXYPROGESTERONE ACETATE", "all_names": "MEDROXYPROGESTERONE ACETATE",
     "has_label": True},
    {"drug_id": HYDROCODONE, "name": "HYDROCODONE", "all_names": "HYDROCODONE;HYDROCODONE BITARTRATE",
     "has_label": True},
    {"drug_id": ACETAMINOPHEN, "name": "ACETAMINOPHEN", "all_names": "ACETAMINOPHEN", "has_label": True},
    {"drug_id": DEXTROAMPHETAMINE, "name": "DEXTROAMPHETAMINE",
     "all_names": "DEXTROAMPHETAMINE;DEXTROAMPHETAMINE SULFATE", "has_label": True},
    {"drug_id": AMPHETAMINE, "name": "AMPHETAMINE", "all_names": "AMPHETAMINE;AMPHETAMINE SULFATE",
     "has_label": True},
    {"drug_id": ESTRADIOL_VALERATE, "name": "ESTRADIOL VALERATE", "all_names": "ESTRADIOL VALERATE",
     "has_label": True},
    {"drug_id": DIENOGEST, "name": "DIENOGEST", "all_names": "DIENOGEST", "has_label": True},
    {"drug_id": LIDOCAINE, "name": "LIDOCAINE", "all_names": "LIDOCAINE;LIDOCAINE HYDROCHLORIDE", "has_label": True},
    {"drug_id": EPINEPHRINE, "name": "Epinephrine", "all_names": "EPINEPHRINE BITARTRATE;Epinephrine",
     "has_label": True},
    {"drug_id": RITONAVIR, "name": "Ritonavir", "all_names": "RITONAVIR;Ritonavir", "has_label": True},
    {"drug_id": LEVOTHYROXINE, "name": "Levothyroxine", "all_names": "Levothyroxine;Thyroid, porcine",
     "has_label": True},
])
NAMES_BY_DRUG = filters.drug_names_lower(DRUGS)
DRUG_OF_NAME = filters.drug_by_lower_name(DRUGS)

ROW_DEFAULTS = {
    "drug1_cid": 0, "drug2_cid": 0, "interaction_label": "drug_exposure", "sentence": "",
    "section": "7 DRUG INTERACTIONS", "zip_entry": "label.xml", "source_interaction_id": "id",
    "combo_expanded_flag": "no", "drug_1_active_ingredients": "", "drug1_standardized_name": "",
    "drug2_standardized_name": "", "drug_2_raw_mention": "",
}


def make_rows(records):
    """Build edge rows that already have canonical drugs (as after add_canonical_drugs).

    Each record needs drug1_id and drug2_id; every other column has a default.
    """
    rows = pd.DataFrame([{**ROW_DEFAULTS, **record} for record in records])
    rows.insert(0, "row_id", range(len(rows)))
    rows["drug_a"] = rows[["drug1_id", "drug2_id"]].min(axis=1)
    rows["drug_b"] = rows[["drug1_id", "drug2_id"]].max(axis=1)
    return rows


def lower(rows):
    """Lowercase the sentences, as the script does once for every text rule."""
    return rows["sentence"].str.lower()


# ---------------------------------------------------------------------------
# Reading, mapping, effect and sentence_norm
# ---------------------------------------------------------------------------


def test_read_edge_rows_keeps_12_columns_and_numbers_rows(tmp_path):
    columns = filters.EDGE_COLUMNS + ["drug1_atc_codes"]  # an extra column we must not read
    table = pd.DataFrame([{**ROW_DEFAULTS, "drug1_cid": 10, "drug2_cid": 20, "drug1_atc_codes": "B01AA03"},
                          {**ROW_DEFAULTS, "drug1_cid": 30, "drug2_cid": 40, "drug1_atc_codes": ""}])[columns]
    path = tmp_path / "edges.csv"
    table.to_csv(path, index=False)
    rows = filters.read_edge_rows(path)
    assert list(rows.columns) == ["row_id"] + filters.EDGE_COLUMNS
    assert rows["row_id"].tolist() == [0, 1]
    assert rows["drug_1_active_ingredients"].tolist() == ["", ""]  # empty stays "", not NaN


def test_add_canonical_drugs_merges_salts_and_orders_the_pair():
    cid_to_drug = pd.DataFrame({"cid": [100, 101, 200], "drug_id": [1, 1, 2]})
    rows = pd.DataFrame({"drug1_cid": [200, 101], "drug2_cid": [100, 100]})
    mapped = filters.add_canonical_drugs(rows, cid_to_drug)
    assert mapped["drug1_id"].tolist() == [2, 1]
    assert mapped["drug_a"].tolist() == [1, 1]   # the smaller drug_id first
    assert mapped["drug_b"].tolist() == [2, 1]   # second row: a salt and its parent -> one drug


def test_add_canonical_drugs_rejects_an_unknown_cid():
    cid_to_drug = pd.DataFrame({"cid": [100], "drug_id": [1]})
    with pytest.raises(ValueError):
        filters.add_canonical_drugs(pd.DataFrame({"drug1_cid": [100], "drug2_cid": [999]}), cid_to_drug)


def test_effect_from_labels_drops_only_the_direction_word():
    labels = pd.Series(["increase_drug_exposure", "avoid_qt_prolongation", "bleeding_risk",
                        "risk_seizure_risk", "decrease_hypotension"])
    assert filters.effect_from_labels(labels).tolist() == [
        "drug_exposure", "qt_prolongation", "bleeding_risk", "seizure_risk", "hypotension"]


def test_normalize_sentences_lowercases_and_collapses_punctuation():
    sentences = pd.Series(["Did NOT affect,  the AUC (12%).", "120.6 ng•hr/mL", "a_b"])
    assert filters.normalize_sentences(sentences).tolist() == ["did not affect the auc 12", "120 6 ng hr ml", "a b"]


# ---------------------------------------------------------------------------
# Names and hand lists
# ---------------------------------------------------------------------------


def test_find_drug_id_by_name_uses_name_then_all_names():
    assert filters.find_drug_id_by_name(DRUGS, "warfarin") == WARFARIN          # name, any case
    assert filters.find_drug_id_by_name(DRUGS, "Thyroid, porcine") == LEVOTHYROXINE  # all_names
    with pytest.raises(ValueError):
        filters.find_drug_id_by_name(DRUGS, "Not a drug")
    twins = pd.DataFrame({"drug_id": [1, 2], "name": ["Same", "same"], "all_names": ["Same", "same"]})
    with pytest.raises(ValueError):
        filters.find_drug_id_by_name(twins, "Same")


def test_generous_names_adds_long_first_words():
    names = filters.generous_names(["medroxyprogesterone acetate", "thyroid, porcine", "d&c yellow no. 10"])
    assert {"medroxyprogesterone", "thyroid"} <= names
    assert "d&c" not in names  # shorter than 4 characters


def test_drug_by_lower_name_leaves_out_shared_names():
    drugs = pd.DataFrame({"drug_id": [1, 2], "name": ["A", "B"], "all_names": ["Alpha;Shared", "Beta;shared"]})
    lookup = filters.drug_by_lower_name(drugs)
    assert lookup == {"alpha": 1, "beta": 2}


def test_resolve_hand_lists():
    assert filters.resolve_false_match_drugs(DRUGS, {"Methamidophos": "from 'Monitor'"}) == {
        METHAMIDOPHOS: "Methamidophos"}
    resolved = filters.resolve_class_phrases(DRUGS, {"Norepinephrine": {"extra_names": ["noradrenaline"],
                                                                         "phrases": ["x"]}})
    assert resolved[NOREPINEPHRINE] == (["levophed", "noradrenaline", "norepinephrine"], ["x"])


def test_first_text_found_takes_leftmost_then_longest():
    sentences = pd.Series(["no change in auc; did not affect", "did not affect; no change in auc", "nothing"])
    found = filters.first_text_found(sentences, ["no change", "no change in", "did not affect"])
    assert found.tolist() == ["no change in", "did not affect", ""]


# ---------------------------------------------------------------------------
# The removing rules
# ---------------------------------------------------------------------------


def test_self_pair_rule():
    rows = make_rows([{"drug1_id": WARFARIN, "drug2_id": WARFARIN, "drug_2_raw_mention": "Warfarin"},
                      {"drug1_id": WARFARIN, "drug2_id": ASPIRIN}])
    result = filters.self_pair_rule(rows, dict(zip(DRUGS["drug_id"], DRUGS["name"])))
    assert result.removes.tolist() == [True, False]
    assert result.detail.tolist() == ["Warfarin", ""]


def test_false_match_rule_checks_both_sides():
    rows = make_rows([{"drug1_id": WARFARIN, "drug2_id": METHAMIDOPHOS},
                      {"drug1_id": METHAMIDOPHOS, "drug2_id": WARFARIN},
                      {"drug1_id": WARFARIN, "drug2_id": ASPIRIN}])
    result = filters.false_match_rule(rows, {METHAMIDOPHOS: "Methamidophos"})
    assert result.removes.tolist() == [True, True, False]
    assert result.detail.tolist() == ["Methamidophos", "Methamidophos", ""]


CLASS_DRUGS = filters.resolve_class_phrases(DRUGS)


def test_class_phrase_removes_name_only_inside_the_phrase():
    rows = make_rows([
        {"drug1_id": ASPIRIN, "drug2_id": NOREPINEPHRINE,
         "sentence": "Monitor patients taking SSRIs and serotonin norepinephrine reuptake inhibitors (SNRIs)."},
        {"drug1_id": WARFARIN, "drug2_id": CALCIUM,
         "sentence": "Use with calcium channel blockers may cause hypotension."},
        {"drug1_id": WARFARIN, "drug2_id": NOREPINEPHRINE,
         "sentence": "Serotonin and noradrenaline reuptake inhibitors (SNRIs) increase bleeding."},
    ])
    result = filters.class_phrase_rule(rows, lower(rows), CLASS_DRUGS)
    assert result.removes.tolist() == [True, True, True]
    assert result.detail.tolist() == ["serotonin norepinephrine reuptake", "calcium channel",
                                      "serotonin and noradrenaline reuptake"]


def test_class_phrase_keeps_name_also_used_outside_the_phrase():
    rows = make_rows([
        # the name is also used on its own: a real mention, so the row is kept
        {"drug1_id": ASPIRIN, "drug2_id": NOREPINEPHRINE,
         "sentence": "Norepinephrine and serotonin norepinephrine reuptake inhibitors may raise blood pressure."},
        {"drug1_id": WARFARIN, "drug2_id": CALCIUM,
         "sentence": "Calcium supplements and calcium channel blockers were studied."},
        # no phrase at all: kept
        {"drug1_id": ASPIRIN, "drug2_id": NOREPINEPHRINE,
         "sentence": "Local anesthetic solutions containing epinephrine or norepinephrine should be avoided."},
    ])
    result = filters.class_phrase_rule(rows, lower(rows), CLASS_DRUGS)
    assert result.removes.tolist() == [False, False, False]


def test_class_phrase_touches_only_listed_drug_2():
    rows = make_rows([
        # drug 2 is aspirin (not listed), even though an SNRI phrase is present
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN,
         "sentence": "Aspirin and serotonin norepinephrine reuptake inhibitors increase bleeding."},
        # D30: "thyroid hormones" is a class that levothyroxine belongs to; not listed, kept
        {"drug1_id": WARFARIN, "drug2_id": LEVOTHYROXINE,
         "sentence": "Thyroid hormones increase the response to oral anticoagulants."},
    ])
    result = filters.class_phrase_rule(rows, lower(rows), CLASS_DRUGS)
    assert result.removes.tolist() == [False, False]


def test_abbreviation_rule():
    abbreviations = filters.resolve_abbreviations(DRUGS, {"Medroxyprogesterone acetate": {
        "full_name": "medroxyprogesterone", "other_drug_text": "mycophenol", "reason": "MPA = mycophenolic acid"}})
    rows = make_rows([
        {"drug1_id": WARFARIN, "drug2_id": MPA,
         "sentence": "Omeprazole reduces exposure to mycophenolic acid (MPA)."},
        {"drug1_id": WARFARIN, "drug2_id": MPA,
         "sentence": "Medroxyprogesterone was given with mycophenolate mofetil."},   # full name present
        {"drug1_id": WARFARIN, "drug2_id": MPA, "sentence": "MPA levels were measured."},  # no "mycophenol"
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN,
         "sentence": "Aspirin and mycophenolic acid (MPA)."},                       # other drug 2
    ])
    result = filters.abbreviation_rule(rows, lower(rows), abbreviations)
    assert result.removes.tolist() == [True, False, False, False]
    assert result.detail.tolist()[0] == "MPA = mycophenolic acid"


def test_no_effect_rule_and_mixed_guard():
    rows = make_rows([
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN, "sentence": "Aspirin did not affect warfarin pharmacokinetics."},
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN,
         "sentence": "Cimetidine did not affect X, except for a small increase in the AUC of aspirin."},
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN, "sentence": "Aspirin increased the AUC of warfarin."},
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN,
         "sentence": "Aspirin may potentiate warfarin, although the INR was not affected in one study."},
    ])
    removed = filters.no_effect_rule(lower(rows))
    mixed = filters.no_effect_mixed_rows(lower(rows))
    assert removed.removes.tolist() == [True, False, False, False]
    assert removed.detail.tolist()[0] == "did not affect"
    assert mixed.removes.tolist() == [False, True, False, True]
    assert mixed.detail.tolist()[1] == "did not affect + increase"


def test_lab_section_rule_and_joined_titles():
    rows = make_rows([
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN, "section": "Drug/Laboratory Test Interactions"},
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN, "section": "5.24 DRUG/LABORATORY TEST INTERACTIONS"},
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN, "section": "7 DRUG INTERACTIONS"},
        {"drug1_id": WARFARIN, "drug2_id": ASPIRIN, "section": "DRUG & OR LABORATORY TEST INTERACTIONS SECTION"},
    ])
    assert filters.lab_section_rule(rows).removes.tolist() == [True, True, False, False]
    assert filters.lab_title_kept_rows(rows).removes.tolist() == [False, False, False, True]


def test_split_ingredients_uses_semicolon_space_only():
    assert filters.split_ingredients("HYDROCODONE BITARTRATE; ACETAMINOPHEN") == [
        "hydrocodone bitartrate", "acetaminophen"]
    assert filters.split_ingredients("ESTROGENS, CONJUGATED; MEDROXYPROGESTERONE ACETATE") == [
        "estrogens, conjugated", "medroxyprogesterone acetate"]


def combination_row(drug1_id, drug2_id, ingredients, sentence, flag="yes"):
    """One ingredient row of a combination product."""
    return {"drug1_id": drug1_id, "drug2_id": drug2_id, "combo_expanded_flag": flag,
            "drug_1_active_ingredients": ingredients, "sentence": sentence}


def run_combination(records):
    """Apply the combination rule to a few made-up rows."""
    rows = make_rows(records)
    return filters.combination_other_ingredient_rule(rows, lower(rows), NAMES_BY_DRUG, DRUG_OF_NAME)


def test_combination_removes_sentence_about_another_ingredient():
    result = run_combination([combination_row(
        ACETAMINOPHEN, RITONAVIR, "HYDROCODONE BITARTRATE; ACETAMINOPHEN",
        "Ritonavir may increase hydrocodone plasma concentrations.")])
    assert result.removes.tolist() == [True]
    assert result.detail.tolist() == ["names 'hydrocodone', not drug 1"]


def test_combination_keeps_sentence_naming_drug_1():
    result = run_combination([combination_row(
        HYDROCODONE, RITONAVIR, "HYDROCODONE BITARTRATE; ACETAMINOPHEN",
        "Ritonavir may increase hydrocodone plasma concentrations.")])
    assert result.removes.tolist() == [False]


def test_combination_keeps_sentence_naming_no_ingredient():
    # "the whole product": we can't tell which ingredient is meant (D31)
    result = run_combination([combination_row(
        ACETAMINOPHEN, RITONAVIR, "HYDROCODONE BITARTRATE; ACETAMINOPHEN",
        "Ritonavir may increase the effects of this product.")])
    assert result.removes.tolist() == [False]


def test_combination_ignores_rows_that_are_not_combination_rows():
    result = run_combination([combination_row(
        ACETAMINOPHEN, RITONAVIR, "", "Ritonavir may increase hydrocodone plasma concentrations.", flag="no")])
    assert result.removes.tolist() == [False]


def test_combination_generous_drug_1_name_without_salt_word():
    # "estradiol" counts as naming ESTRADIOL VALERATE, so the row is kept
    result = run_combination([combination_row(
        ESTRADIOL_VALERATE, RITONAVIR, "ESTRADIOL VALERATE; DIENOGEST",
        "Ritonavir increased the AUC of dienogest and estradiol.")])
    assert result.removes.tolist() == [False]


def test_combination_keeps_ingredient_name_inside_drug_1_name():
    # Adderall: "amphetamine" may mean the whole product, dextroamphetamine included
    result = run_combination([combination_row(
        DEXTROAMPHETAMINE, RITONAVIR, "DEXTROAMPHETAMINE SULFATE; AMPHETAMINE SULFATE",
        "Ritonavir may increase blood levels and potentiate the action of amphetamine.")])
    assert result.removes.tolist() == [False]


def test_combination_ingredient_name_must_start_a_word():
    result = run_combination([
        # "epinephrine" only inside "norepinephrine": no ingredient named -> kept
        combination_row(LIDOCAINE, RITONAVIR, "LIDOCAINE HYDROCHLORIDE; EPINEPHRINE BITARTRATE",
                        "Avoid norepinephrine with ritonavir."),
        # "epinephrine" as a word -> another ingredient named -> removed
        combination_row(LIDOCAINE, RITONAVIR, "LIDOCAINE HYDROCHLORIDE; EPINEPHRINE BITARTRATE",
                        "Avoid epinephrine with ritonavir."),
    ])
    assert result.removes.tolist() == [False, True]


def test_combination_counts_an_unmapped_ingredient_by_its_text():
    # "caffeine" is not a drug in our table, but its text still names an ingredient
    result = run_combination([combination_row(
        ACETAMINOPHEN, RITONAVIR, "ACETAMINOPHEN; CAFFEINE", "Ritonavir may raise caffeine levels.")])
    assert result.removes.tolist() == [True]


# ---------------------------------------------------------------------------
# False-match candidates
# ---------------------------------------------------------------------------


def test_false_match_candidates_need_no_label_and_no_atc():
    drugs = pd.DataFrame({"drug_id": [1, 2, 3, 4], "name": ["Drug A", "Junk B", "Real C", "Drug D"],
                          "all_names": ["Drug A", "Junk B", "Real C", "Drug D"],
                          "has_label": [True, False, False, True]})
    cid_to_drug = pd.DataFrame({"cid": [10, 20, 30, 40], "drug_id": [1, 2, 3, 4]})
    atc_lookup = pd.DataFrame({"pubchem_cid": [10, 20, 30, 40], "atc_codes": ["A01", "", "N02", ""]})
    rows = make_rows([
        {"drug1_id": 1, "drug2_id": 2, "sentence": "Monitor patients."},
        {"drug1_id": 1, "drug2_id": 2, "sentence": "Monitor patients."},
        {"drug1_id": 4, "drug2_id": 2, "sentence": "Another sentence."},
        {"drug1_id": 1, "drug2_id": 3, "sentence": "Real C is a real drug."},   # C has ATC
        {"drug1_id": 2, "drug2_id": 4, "sentence": "Drug D has a label."},      # D has a label
    ])
    table = filters.false_match_candidates(rows, drugs, cid_to_drug, atc_lookup, {2: "Junk B"})
    assert table["drug_id"].tolist() == [2]
    line = table.iloc[0]
    assert (line["partners"], line["rows"], line["on_hand_list"]) == (2, 3, True)
    assert (line["example_sentence_1"], line["example_sentence_2"]) == ("Monitor patients.", "Another sentence.")


def test_top_sentences_orders_by_count_then_text_and_pads():
    sentences = pd.Series(["b", "a", "b", "c" * 300])
    assert filters.top_sentences(sentences) == ["b", "a"]
    assert filters.top_sentences(pd.Series(["only"]), how_many=2) == ["only", ""]
    assert len(filters.top_sentences(pd.Series(["c" * 300]))[0]) == 200


# ---------------------------------------------------------------------------
# Combining: log, summary, samples, reports
# ---------------------------------------------------------------------------


def rule_result(removes, detail_text="hit"):
    """A made-up RuleResult from a list of bools."""
    removes = pd.Series(removes)
    detail = pd.Series([detail_text if hit else "" for hit in removes], dtype=object)
    return filters.RuleResult(removes, detail, detail.copy())


def test_build_removal_log_lists_every_matching_rule():
    rows = make_rows([{"drug1_id": 1, "drug2_id": 2}, {"drug1_id": 1, "drug2_id": 3}, {"drug1_id": 2, "drug2_id": 3}])
    results = {"rule_x": rule_result([True, False, True], "x"), "rule_y": rule_result([True, False, False], "y")}
    log = filters.build_removal_log(rows, results)
    assert log["row_id"].tolist() == [0, 2]   # row 1 is kept, so it is not in the log
    assert log["rules"].tolist() == ["rule_x;rule_y", "rule_x"]
    assert log["detail"].tolist() == ["rule_x: x | rule_y: y", "rule_x: x"]


def test_pair_counts_skip_self_pairs():
    rows = make_rows([{"drug1_id": 1, "drug2_id": 2}, {"drug1_id": 2, "drug2_id": 1},
                      {"drug1_id": 1, "drug2_id": 3}, {"drug1_id": 4, "drug2_id": 4}])
    touched, fully = filters.pair_counts(rows, pd.Series([True, False, True, True]))
    assert (touched, fully) == (2, 1)   # pair 1-2 touched (1 of 2 rows), pair 1-3 fully; 4-4 isn't a pair
    assert filters.count_pairs(rows) == 2


def test_build_removal_summary_counts():
    rows = make_rows([{"drug1_id": 1, "drug2_id": 2}, {"drug1_id": 1, "drug2_id": 2},
                      {"drug1_id": 1, "drug2_id": 3}, {"drug1_id": 3, "drug2_id": 3}])
    results = {"rule_x": rule_result([True, True, False, False]),
               "rule_y": rule_result([True, False, True, True])}
    summary = filters.build_removal_summary(rows, results, {"review": pd.Series([False, False, True, False])},
                                            {"report": pd.Series([True, False, False, False])})
    lines = summary.set_index("rule")
    assert lines.loc["rule_x", ["rows_matched", "rows_removed_only_by_this_rule",
                                "pairs_touched", "pairs_fully_removed"]].tolist() == [2, 1, 1, 1]
    assert lines.loc["rule_y", ["rows_matched", "rows_removed_only_by_this_rule",
                                "pairs_touched", "pairs_fully_removed"]].tolist() == [3, 2, 2, 1]
    assert lines.loc["total (any rule)", ["rows_matched", "rows_removed_only_by_this_rule",
                                          "pairs_touched", "pairs_fully_removed"]].tolist() == [4, 3, 2, 2]
    assert lines.loc["review", "action"] == "kept, listed for review"
    assert pd.isna(lines.loc["review", "rows_removed_only_by_this_rule"])
    assert lines.loc["report", "rows_matched"] == 1


def test_sentence_window_centres_on_the_anchor():
    sentence = "a" * 400 + " did not affect " + "b" * 400
    window = filters.sentence_window(sentence, "did not affect", width=100)
    assert "did not affect" in window
    assert window.startswith("...") and window.endswith("...")
    assert len(window) == 106   # 100 characters plus the two "..."
    assert filters.sentence_window("Short\nsentence.", "") == "Short sentence."
    assert filters.sentence_window("x" * 400, "missing", width=100).startswith("x")


def test_build_review_samples_is_capped_and_repeatable():
    rows = make_rows([{"drug1_id": 1, "drug2_id": 2, "sentence": f"Sentence {i}."} for i in range(40)])
    results = {"rule_x": rule_result([True] * 30 + [False] * 10), "rule_y": rule_result([i < 3 for i in range(40)])}
    first = filters.build_review_samples(rows, results, sample_size=25, seed=42)
    second = filters.build_review_samples(rows, results, sample_size=25, seed=42)
    assert first.equals(second)
    assert (first["rule"] == "rule_x").sum() == 25 and (first["rule"] == "rule_y").sum() == 3
    assert first.loc[first["rule"] == "rule_x", "row_id"].max() < 30   # only matched rows
    assert first.loc[first["rule"] == "rule_y", "other_rules"].tolist() == ["rule_x"] * 3


def test_no_effect_phrase_report():
    rows = make_rows([
        {"drug1_id": 1, "drug2_id": 2, "sentence": "A did not affect B."},
        {"drug1_id": 1, "drug2_id": 2, "sentence": "A did not affect B and had no effect on C."},
        {"drug1_id": 1, "drug2_id": 2, "sentence": "A did not affect B but increased C."},
    ])
    removes = filters.no_effect_rule(lower(rows)).removes
    report = filters.no_effect_phrase_report(lower(rows), removes, pd.Series([True, False, False]))
    line = report.set_index("phrase").loc["did not affect"]
    assert line.tolist() == [3, 2, 1, 0]   # with phrase, removed, alone, back if dropped


def test_combination_drug_report():
    rows = make_rows([{"drug1_id": 1, "drug2_id": 2}, {"drug1_id": 2, "drug2_id": 3}, {"drug1_id": 1, "drug2_id": 3}])
    involved, table = filters.combination_drug_report(rows, pd.Series([True, False, True]), {2},
                                                      {1: "A", 2: "Combo", 3: "C"})
    assert involved.tolist() == [True, True, False]
    assert table.iloc[0].tolist() == [2, "Combo", 2, 1, 1]


def test_combination_drug_ids_reads_the_flag():
    cid_to_drug = pd.DataFrame({"cid": [1, 2, 3], "drug_id": [10, 20, 20], "flag": ["", "combination", ""]})
    assert filters.combination_drug_ids(cid_to_drug) == {20}


def test_build_clean_edges_keeps_unremoved_rows_in_order():
    rows = make_rows([{"drug1_id": 1, "drug2_id": 2, "sentence": "One."},
                      {"drug1_id": 1, "drug2_id": 1, "sentence": "Two."},
                      {"drug1_id": 2, "drug2_id": 3, "sentence": "Three."}])
    rows["effect"] = filters.effect_from_labels(rows["interaction_label"])
    rows["sentence_norm"] = filters.normalize_sentences(rows["sentence"])
    clean = filters.build_clean_edges(rows, pd.Series([False, True, False]))
    assert list(clean.columns) == filters.CLEAN_COLUMNS
    assert clean["row_id"].tolist() == [0, 2]
    assert clean["sentence_norm"].tolist() == ["one", "three"]
