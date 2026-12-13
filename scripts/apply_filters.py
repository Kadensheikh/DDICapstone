"""Apply the T3 noise filters to the evidence rows and log every removal.

Work order WO-004 (roadmap task T3). Run it from the repo root:

    .venv\\Scripts\\python.exe scripts\\apply_filters.py

What it does, in order:
1. Reads 12 columns of the edge file, numbers the rows (row_id), maps both
   CIDs to canonical drugs (WO-003's cid_to_drug.csv) and adds the effect and
   the normalised sentence.
2. Runs the rules in src/ddi/data/filters.py. A row is removed if any rule
   matches; the log lists every rule that matched.
3. Writes, in data/interim/:
   - edges_clean.parquet      the kept rows;
   - removal_log.csv          one line per removed row, with its rules;
   - removal_summary.csv      per-rule counts;
   - false_match_candidates.csv   drugs with no label and no ATC (for review);
   - t3_review_samples.csv    25 random rows per rule and review list (seed 42),
                              for a hand check;
   - no_effect_mixed_review.csv   "no effect" rows kept by the D31 guard.
   (The 20 rows kept under a joined "drug & laboratory" title are all in
   t3_review_samples.csv, as lab_section_joined_title.)
4. Prints a summary and the known-case checks. Exits with code 1 if a check fails.

No network: everything comes from files already on disk.
"""

import platform
import sys
from pathlib import Path

import pandas as pd
import pyarrow

from ddi.data import filters

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Paths are built from the repo root (the folder above scripts/).
REPO_ROOT = Path(__file__).resolve().parent.parent
EDGE_CSV = REPO_ROOT / "data" / "raw" / "ddi_pubchem_resolved_qc_with_atc.csv"
ATC_LOOKUP_CSV = REPO_ROOT / "data" / "raw" / "drug_atc_lookup.csv"
CID_TO_DRUG_CSV = REPO_ROOT / "data" / "interim" / "cid_to_drug.csv"
DRUGS_CSV = REPO_ROOT / "data" / "processed" / "drugs.csv"
INTERIM = REPO_ROOT / "data" / "interim"
CLEAN_PARQUET = INTERIM / "edges_clean.parquet"
REMOVAL_LOG_CSV = INTERIM / "removal_log.csv"
REMOVAL_SUMMARY_CSV = INTERIM / "removal_summary.csv"
CANDIDATES_CSV = INTERIM / "false_match_candidates.csv"
REVIEW_SAMPLES_CSV = INTERIM / "t3_review_samples.csv"
MIXED_REVIEW_CSV = INTERIM / "no_effect_mixed_review.csv"

# The published row count (final_dataset_counts.csv), confirmed in T1.
EXPECTED_ROWS = 399021

# Review samples: rows per rule, and the fixed seed (work order, requirement 3).
SAMPLE_SIZE = 25
SEED = 42

# Known cases (work order, acceptance checks).
TRAMADOL_CIDS = {33741, 63013}            # Tramadol / TRAMADOL HYDROCHLORIDE
THYROID_PORCINE_CID = 23670461            # edge name "Thyroid, porcine", now levothyroxine
SNRI_TEXT = "serotonin norepinephrine reuptake"
LOCAL_ANESTHETIC_TEXT = "local anesthetic solutions containing epinephrine or norepinephrine"
THYROID_HORMONE_TEXT = "thyroid hormone"
FLURBIPROFEN_TEXT = "pretreatment with cimetidine or ranitidine did not affect flurbiprofen pharmacokinetics"
TAZAROTENE_TEXTS = ["tazarotene", "did not affect the pharmacokinetics of norethindrone and ethinyl estradiol"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def print_heading(title):
    """Print a section title underlined with '-'.

    Input: title (str). Output: none (prints).
    """
    print()
    print(title)
    print("-" * len(title))


def write_csv(table, path):
    """Write a table as UTF-8 CSV with "\\n" line endings (as in WO-003).

    Fixed line endings make the file byte-identical on Windows and Linux, so a
    rerun anywhere can be compared with a hash.

    Inputs: table (DataFrame); path (Path). Output: none (writes the file).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"  wrote {path.relative_to(REPO_ROOT)}: {len(table)} rows")


def write_parquet(table, path):
    """Write a table as Parquet (pyarrow), without the pandas index.

    The rows are already in row_id order, so the file is the same every run.

    Inputs: table (DataFrame); path (Path). Output: none (writes the file).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False, engine="pyarrow")
    print(f"  wrote {path.relative_to(REPO_ROOT)}: {len(table)} rows")


def pass_fail(passed):
    """Return "PASS" or "FAIL".

    Input: passed (bool). Output: str.
    """
    return "PASS" if passed else "FAIL"


# ---------------------------------------------------------------------------
# Loading and preparing the rows
# ---------------------------------------------------------------------------


def load_rows(cid_to_drug):
    """Read the edge rows and add canonical drugs, effect and normalised sentence.

    Input: cid_to_drug (DataFrame).
    Output: (rows, lower_sentences): the prepared rows and their lowercased
    sentences (used by every text rule).
    Raises: ValueError if the row count isn't the published 399,021.
    """
    rows = filters.read_edge_rows(EDGE_CSV)
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} rows, read {len(rows)}")
    rows = filters.add_canonical_drugs(rows, cid_to_drug)
    rows["effect"] = filters.effect_from_labels(rows["interaction_label"])
    rows["sentence_norm"] = filters.normalize_sentences(rows["sentence"])
    return rows, rows["sentence"].str.lower()


def print_inputs(rows):
    """Print the row count, the effects found and the ingredient separator.

    Input: rows (DataFrame). Output: none.
    """
    print_heading("Inputs")
    print(f"  rows: {len(rows)}   distinct sentences: {rows['sentence'].nunique()}")
    effects = sorted(rows["effect"].unique())
    print(f"  effects after removing the direction word: {len(effects)} (expected 20)")
    combo = rows.loc[rows["combo_expanded_flag"] == "yes", "drug_1_active_ingredients"].drop_duplicates()
    no_space = combo.str.contains(";(?! )", regex=True).sum()
    print(f"  combination ingredient separator: {filters.INGREDIENT_SEPARATOR!r}"
          f" ({len(combo)} distinct ingredient lists; {no_space} with a ';' not followed by a space)")


# ---------------------------------------------------------------------------
# Hand lists
# ---------------------------------------------------------------------------


def print_hand_lists(rows, drugs, false_match_ids, class_drugs, abbreviation_drugs, candidate_ids):
    """Print which drug every hand-list name matched, with its row counts.

    Inputs: rows, drugs (DataFrames); false_match_ids, class_drugs,
    abbreviation_drugs (resolved hand lists); candidate_ids (set: drugs that
    pass the no-label + no-ATC test). Output: none.
    """
    names = drugs.set_index("drug_id")["name"]
    print_heading(f"FALSE_MATCH_DRUGS: {len(false_match_ids)} names matched in drugs.csv")
    for drug_id, name in false_match_ids.items():
        involved = (rows["drug_a"] == drug_id) | (rows["drug_b"] == drug_id)
        partners = pd.concat([rows.loc[involved, "drug_a"], rows.loc[involved, "drug_b"]]).nunique() - 1
        candidate = "candidate" if drug_id in candidate_ids else "NOT a candidate (has label or ATC)"
        print(f"  {name[:40]:<40} -> drug {drug_id:>9} {names[drug_id][:28]:<28}"
              f" rows {int(involved.sum()):>6}  partners {partners:>4}  {candidate}")
    print_heading("CLASS_PHRASES: drugs matched in drugs.csv")
    for drug_id, (search_names, phrases) in class_drugs.items():
        print(f"  drug {drug_id} {names[drug_id]}: {len(phrases)} phrases; names searched: {', '.join(search_names)}")
    print_heading("ABBREVIATION_COLLISIONS: drugs matched in drugs.csv")
    for drug_id, (full_name, other_text, reason) in abbreviation_drugs.items():
        print(f"  drug {drug_id} {names[drug_id]}: full name {full_name!r}, other drug {other_text!r} ({reason})")


# ---------------------------------------------------------------------------
# Printing the results
# ---------------------------------------------------------------------------


def print_counts(rows, removed):
    """Print rows and canonical non-self pairs, before and after.

    Inputs: rows (DataFrame); removed (bool Series). Output: none.
    """
    print_heading("Rows and pairs")
    kept = int((~removed).sum())
    print(f"  rows:  {len(rows)} -> {kept} kept ({int(removed.sum())} removed,"
          f" {100 * removed.mean():.1f}%)")
    before, after = filters.count_pairs(rows), filters.count_pairs(rows[~removed])
    print(f"  canonical non-self pairs: {before} -> {after} ({before - after} gone)")


def print_summary_table(summary):
    """Print removal_summary.csv as an aligned table.

    Input: summary (DataFrame). Output: none.
    """
    print_heading("Per rule (removal_summary.csv)")
    print(f"  {'rule':<30} {'action':<24} {'rows':>7} {'only':>7} {'pairs':>6} {'pairs':>6}")
    print(f"  {'':<30} {'':<24} {'matched':>7} {'this':>7} {'touch':>6} {'fully':>6}")
    for _, line in summary.iterrows():
        cells = ["" if pd.isna(line[column]) else str(line[column]) for column in filters.SUMMARY_COLUMNS[2:]]
        print(f"  {line['rule']:<30} {line['action']:<24} {cells[0]:>7} {cells[1]:>7} {cells[2]:>6} {cells[3]:>6}")


def print_rule_details(results, mixed):
    """Print the detail counts of the rules that have several entries.

    Inputs: results (dict {rule: RuleResult}); mixed (RuleResult). Output: none.
    """
    for rule in [filters.RULE_FALSE_MATCH, filters.RULE_CLASS_PHRASE, filters.RULE_ABBREVIATION,
                 filters.RULE_LAB_SECTION]:
        result = results[rule]
        print_heading(f"{rule}: rows per entry")
        for detail, count in result.detail[result.removes].value_counts().sort_index().items():
            print(f"  {count:>6}  {detail[:100]}")
    print_heading(f"{filters.REVIEW_NO_EFFECT_MIXED}: kept rows per change word")
    change_words = mixed.detail[mixed.removes].str.split(" \\+ ").str[1]
    for word, count in change_words.value_counts().sort_index().items():
        print(f"  {count:>6}  {word}")


def print_phrase_report(report):
    """Print the no_effect per-phrase table.

    Input: report (DataFrame from filters.no_effect_phrase_report). Output: none.
    """
    print_heading("no_effect: rows per phrase")
    print(f"  {'phrase':<28} {'with':>6} {'removed':>8} {'alone':>6} {'back if':>8}")
    print(f"  {'':<28} {'phrase':>6} {'':>8} {'':>6} {'dropped':>8}")
    for _, line in report.iterrows():
        print(f"  {line['phrase']:<28} {line['rows_with_phrase']:>6} {line['rows_removed']:>8}"
              f" {line['removed_by_this_phrase_alone']:>6} {line['back_if_dropped']:>8}")


def print_combination_report(rows, involved, kept, table):
    """Print the report-only combination_drug numbers and the top 10.

    Inputs: rows (DataFrame); involved, kept (bool Series); table (DataFrame).
    Output: none.
    """
    print_heading("combination_drug (report only, nothing removed)")
    print(f"  rows with a combination drug on either side: {int(involved.sum())} of all rows,"
          f" {int((involved & kept).sum())} of the kept rows")
    print(f"  canonical non-self pairs: {filters.count_pairs(rows[involved])} before,"
          f" {filters.count_pairs(rows[involved & kept])} after the filters")
    print(f"  top {len(table)} by rows:")
    for _, line in table.iterrows():
        print(f"    {line['drug_id']:>9} {line['name'][:45]:<45} rows {line['rows']:>5}"
              f"  kept {line['rows_kept']:>5}  pairs kept {line['pairs_kept']:>4}")


# ---------------------------------------------------------------------------
# Known-case checks
# ---------------------------------------------------------------------------


def known_case_checks(rows, lower, results, mixed, removed, false_match_ids, norepinephrine):
    """Run and print the work order's known-case checks.

    Inputs: rows (DataFrame); lower (lowercased sentences); results (dict
    {rule: RuleResult}); mixed (RuleResult); removed (bool Series);
    false_match_ids (dict {drug_id: name}); norepinephrine (its drug_id).
    Output: True if every check passed.
    """
    print_heading("Known cases")
    checks = []
    false_match = results[filters.RULE_FALSE_MATCH].removes
    class_phrase = results[filters.RULE_CLASS_PHRASE].removes
    no_effect = results[filters.RULE_NO_EFFECT].removes

    methamidophos = [drug_id for drug_id, name in false_match_ids.items() if name == "Methamidophos"][0]
    is_meth = (rows["drug_a"] == methamidophos) | (rows["drug_b"] == methamidophos)
    checks.append((f"every Methamidophos row removed: {int((is_meth & false_match).sum())} of {int(is_meth.sum())}",
                   is_meth.any() and bool(false_match[is_meth].all())))

    is_ne = rows["drug2_id"] == norepinephrine
    snri = is_ne & lower.str.contains(SNRI_TEXT, regex=False)
    checks.append((f"norepinephrine + '{SNRI_TEXT}' removed by class_phrase: {int((snri & class_phrase).sum())} of {int(snri.sum())}",
                   snri.any() and bool(class_phrase[snri].all())))
    anesthetic = is_ne & lower.str.contains(LOCAL_ANESTHETIC_TEXT, regex=False)
    checks.append((f"norepinephrine + 'local anesthetic solutions...' kept: {int((anesthetic & ~removed).sum())}"
                   f" of {int(anesthetic.sum())} kept, {int((anesthetic & class_phrase).sum())} matched by class_phrase",
                   anesthetic.any() and not class_phrase[anesthetic].any() and bool((~removed)[anesthetic].any())))

    is_tramadol = (rows["drug1_cid"].isin(TRAMADOL_CIDS) & rows["drug2_cid"].isin(TRAMADOL_CIDS)
                   & (rows["drug1_cid"] != rows["drug2_cid"]))
    self_pair = results[filters.RULE_SELF_PAIR].removes
    checks.append((f"every tramadol / tramadol HCl row removed as self_pair: {int((is_tramadol & self_pair).sum())}"
                   f" of {int(is_tramadol.sum())}", is_tramadol.any() and bool(self_pair[is_tramadol].all())))

    thyroid = (rows["drug2_cid"] == THYROID_PORCINE_CID) & lower.str.contains(THYROID_HORMONE_TEXT, regex=False)
    other_rules = filters.match_table(results)[thyroid].sum()
    other_text = ", ".join(f"{rule} {int(count)}" for rule, count in other_rules.items() if count) or "none"
    checks.append((f"'Thyroid, porcine' + 'thyroid hormone' rows not removed as class or false matches:"
                   f" {int((thyroid & (class_phrase | false_match)).sum())} of {int(thyroid.sum())} matched;"
                   f" kept {int((thyroid & ~removed).sum())}; rules on the others: {other_text}",
                   thyroid.any() and not (class_phrase | false_match)[thyroid].any()))

    flurbiprofen = lower.str.contains(FLURBIPROFEN_TEXT, regex=False)
    checks.append((f"flurbiprofen spot-check sentence kept and listed as no_effect_mixed:"
                   f" {int((flurbiprofen & ~removed & mixed.removes).sum())} of {int(flurbiprofen.sum())}",
                   flurbiprofen.any() and bool((~removed & mixed.removes & ~no_effect)[flurbiprofen].all())))

    tazarotene = lower.str.contains(TAZAROTENE_TEXTS[0], regex=False) & lower.str.contains(TAZAROTENE_TEXTS[1], regex=False)
    checks.append((f"tazarotene spot-check sentence removed as no_effect: {int((tazarotene & no_effect).sum())}"
                   f" of {int(tazarotene.sum())}", tazarotene.any() and bool(no_effect[tazarotene].all())))

    for description, passed in checks:
        print(f"  {pass_fail(passed)}  {description}")
    return all(passed for _, passed in checks)


def accounting_checks(rows, removed, log):
    """Check that kept + removed = all rows and that every removal has a rule.

    Inputs: rows (DataFrame); removed (bool Series); log (removal log DataFrame).
    Output: True if both checks pass (also printed).
    """
    print_heading("Accounting")
    kept = int((~removed).sum())
    adds_up = kept + len(log) == len(rows) == EXPECTED_ROWS
    every_logged = bool((log["rules"] != "").all()) and set(log["row_id"]) == set(rows.loc[removed, "row_id"])
    print(f"  {pass_fail(adds_up)}  kept {kept} + removed {len(log)} = {kept + len(log)} (expected {EXPECTED_ROWS})")
    print(f"  {pass_fail(every_logged)}  every removed row is in the log with at least one rule")
    return adds_up and every_logged


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_mixed_review(rows, mixed, removed_rules_text):
    """The no_effect_mixed review list: every row with a "no effect" phrase and a change word.

    Inputs: rows (DataFrame); mixed (RuleResult); removed_rules_text (Series:
    the log's rules for removed rows, "" for kept rows).
    Output: a DataFrame sorted by row_id; removed_by is "" for the rows the
    filters keep.
    """
    picked = rows[mixed.removes]
    table = pd.DataFrame({
        "row_id": picked["row_id"], "drug_a": picked["drug_a"], "drug_b": picked["drug_b"],
        "drug_1": picked["drug1_standardized_name"], "drug_2": picked["drug2_standardized_name"],
        "phrase_and_change_word": mixed.detail[mixed.removes],
        "removed_by": removed_rules_text[mixed.removes], "sentence": picked["sentence"],
    })
    return table.sort_values("row_id").reset_index(drop=True)


def main():
    """Apply the filters, write the outputs and print the summary.

    Output: the exit code (int): 0 if every check passed, otherwise 1.
    """
    print("Noise filters (WO-004)")
    print(f"Python {platform.python_version()}, pandas {pd.__version__}, pyarrow {pyarrow.__version__}")

    cid_to_drug = filters.read_cid_to_drug(CID_TO_DRUG_CSV)
    drugs = filters.read_drugs(DRUGS_CSV)
    atc_lookup = filters.read_atc_lookup(ATC_LOOKUP_CSV)
    rows, lower = load_rows(cid_to_drug)
    print_inputs(rows)

    # Hand lists -> drug IDs, and the false-match candidates for review.
    names_by_drug = filters.drug_names_lower(drugs)
    drug_name_of = dict(zip(drugs["drug_id"], drugs["name"]))
    false_match_ids = filters.resolve_false_match_drugs(drugs)
    class_drugs = filters.resolve_class_phrases(drugs)
    abbreviation_drugs = filters.resolve_abbreviations(drugs)
    candidates = filters.false_match_candidates(rows, drugs, cid_to_drug, atc_lookup, false_match_ids)
    print_hand_lists(rows, drugs, false_match_ids, class_drugs, abbreviation_drugs, set(candidates["drug_id"]))

    # The removing rules, in log order.
    results = {
        filters.RULE_SELF_PAIR: filters.self_pair_rule(rows, drug_name_of),
        filters.RULE_FALSE_MATCH: filters.false_match_rule(rows, false_match_ids),
        filters.RULE_CLASS_PHRASE: filters.class_phrase_rule(rows, lower, class_drugs),
        filters.RULE_ABBREVIATION: filters.abbreviation_rule(rows, lower, abbreviation_drugs),
        filters.RULE_NO_EFFECT: filters.no_effect_rule(lower),
        filters.RULE_LAB_SECTION: filters.lab_section_rule(rows),
        filters.RULE_COMBINATION: filters.combination_other_ingredient_rule(
            rows, lower, names_by_drug, filters.drug_by_lower_name(drugs)),
    }
    removed = filters.match_table(results).any(axis=1)
    log = filters.build_removal_log(rows, results)

    # Not removing: the D31 review lists and the combination-drug report.
    mixed = filters.no_effect_mixed_rows(lower)
    lab_kept = filters.lab_title_kept_rows(rows)
    involved, combination_top = filters.combination_drug_report(
        rows, ~removed, filters.combination_drug_ids(cid_to_drug), drug_name_of)
    review_lists = {filters.REVIEW_NO_EFFECT_MIXED: mixed, filters.REVIEW_LAB_JOINED_TITLE: lab_kept}
    summary = filters.build_removal_summary(rows, results,
                                            {name: result.removes for name, result in review_lists.items()},
                                            {filters.REPORT_COMBINATION_DRUG: involved})
    removed_by_others = filters.match_table(results).drop(columns=filters.RULE_NO_EFFECT).any(axis=1)
    phrase_report = filters.no_effect_phrase_report(lower, results[filters.RULE_NO_EFFECT].removes, removed_by_others)
    rules_text = pd.Series("", index=rows.index, dtype=object)
    rules_text.loc[removed] = log["rules"].to_numpy()  # the log is in row_id order, like rows
    mixed_review = build_mixed_review(rows, mixed, rules_text)
    review = filters.build_review_samples(rows, {**results, **review_lists}, SAMPLE_SIZE, SEED)

    print_counts(rows, removed)
    print_summary_table(summary)
    print_rule_details(results, mixed)
    print_phrase_report(phrase_report)
    print_combination_report(rows, involved, ~removed, combination_top)
    print_heading("false_match_candidates.csv")
    print(f"  {len(candidates)} candidates (no label + no ATC), {int(candidates['on_hand_list'].sum())} on the hand list")
    accounts_ok = accounting_checks(rows, removed, log)
    known_ok = known_case_checks(rows, lower, results, mixed, removed, false_match_ids,
                                 filters.find_drug_id_by_name(drugs, "Norepinephrine"))

    print_heading("Files")
    write_parquet(filters.build_clean_edges(rows, removed), CLEAN_PARQUET)
    write_csv(log, REMOVAL_LOG_CSV)
    write_csv(summary, REMOVAL_SUMMARY_CSV)
    write_csv(candidates, CANDIDATES_CSV)
    write_csv(review, REVIEW_SAMPLES_CSV)
    write_csv(mixed_review, MIXED_REVIEW_CSV)
    return 0 if accounts_ok and known_ok else 1


if __name__ == "__main__":
    sys.exit(main())
