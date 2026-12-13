"""Build the canonical drug table: every edge-file CID -> exactly one drug.

Work order WO-003 (roadmap task T2). Run it from the repo root:

    .venv\\Scripts\\python.exe scripts\\build_drug_table.py

What it does, in order:
1. Reads data/interim/cid_parent_map.csv (WO-002) and 4 columns of the edge
   file (drug1_cid, drug2_cid and the two standardized names).
2. Runs the merge steps in src/ddi/data/canonical.py:
   A salts -> PubChem parent; B parentless salts -> strip counter-ions;
   C mirror-image forms -> D24's "own label" rule; then the hand-checked
   manual merges.
3. Writes data/interim/cid_to_drug.csv, data/processed/drugs.csv and
   data/interim/merge_review.csv.
4. Prints a summary and the checks (warfarin, the 7 salt pairs, esomeprazole,
   citalopram, the carbonates, formoterol, the manual merges). Exits with
   code 1 if a check fails.

No network: everything comes from files already on disk.
"""

import platform
import sys
from pathlib import Path

import pandas as pd
import rdkit
from rdkit import RDLogger

from ddi.data import canonical

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Paths are built from the repo root (the folder above scripts/).
REPO_ROOT = Path(__file__).resolve().parent.parent
PARENT_MAP_CSV = REPO_ROOT / "data" / "interim" / "cid_parent_map.csv"
EDGE_CSV = REPO_ROOT / "data" / "raw" / "ddi_pubchem_resolved_qc_with_atc.csv"
CID_TO_DRUG_CSV = REPO_ROOT / "data" / "interim" / "cid_to_drug.csv"
MERGE_REVIEW_CSV = REPO_ROOT / "data" / "interim" / "merge_review.csv"
DRUGS_CSV = REPO_ROOT / "data" / "processed" / "drugs.csv"

# T1 counted 1,685 distinct CIDs (docs/data/data_findings.md, §3.1).
EXPECTED_CID_COUNT = 1685

# The cases the summary checks (work order WO-003, requirement 6).
WARFARIN_CIDS = [54678486, 16204922, 54684598, 54688261]
SALT_PARENT_PAIRS = [           # (parent, salt), from T1's top 10 pairs
    (33741, 63013),             # Tramadol / TRAMADOL HYDROCHLORIDE
    (3121, 23663956),           # VALPROIC ACID / DIVALPROEX SODIUM
    (3033, 5018304),            # DICLOFENAC / DICLOFENAC SODIUM
    (446157, 5282455),          # ROSUVASTATIN / ROSUVASTATIN CALCIUM
    (4946, 62882),              # Propranolol / PROPRANOLOL HYDROCHLORIDE
    (4091, 14219),              # Metformin / METFORMIN HYDROCHLORIDE
    (2477, 36431),              # BUSPIRONE / BUSPIRONE HYDROCHLORIDE
]
ESOMEPRAZOLE_CIDS = [9568614, 9568613, 16048656, 23674541, 17747012]
OMEPRAZOLE_CID = 4594
CITALOPRAM_CIDS = [2771, 77995]
ESCITALOPRAM_CIDS = [146570, 146571]
LITHIUM_CARBONATE_CID = 11125
CALCIUM_CARBONATE_CID = 10112
FORMOTEROL_CID = 3410
FORMOTEROL_FUMARATE_CID = 53477580
ARFORMOTEROL_TARTRATE_CID = 9827062
ARFORMOTEROL_CID = 3083544

# How many of the largest merge groups to print.
TOP_GROUPS = 5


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
    """Write a table as UTF-8 CSV with "\\n" line endings.

    Fixed line endings make the file byte-identical on Windows and Linux
    (the cluster), so a rerun anywhere can be compared with a hash.

    Inputs: table (DataFrame); path (Path). Output: none (writes the file).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"  wrote {path.relative_to(REPO_ROOT)}: {len(table)} rows")


def make_title_lookup(parent_map):
    """Map every CID we may print (edge CIDs and their parents) to a PubChem title.

    Input: parent_map (DataFrame). Output: a dict {cid: title}.
    """
    titles = {}
    with_parent = parent_map[parent_map["parent_cid"].notna()]
    for parent_cid, parent_title in zip(with_parent["parent_cid"], with_parent["parent_title"]):
        titles[int(parent_cid)] = parent_title
    for cid, cid_title in zip(parent_map["cid"], parent_map["cid_title"]):
        titles[int(cid)] = cid_title  # an edge CID's own title wins
    return titles


def drug_ids_of(cid_to_drug, cids):
    """Look up the drug_id of each CID.

    Inputs: cid_to_drug (DataFrame); cids (list of int).
    Output: a list of int, in the order of cids.
    """
    by_cid = cid_to_drug.set_index("cid")["drug_id"]
    return [int(by_cid[cid]) for cid in cids]


# ---------------------------------------------------------------------------
# Printing each step
# ---------------------------------------------------------------------------


def print_step_a_lists(results, patterns):
    """Print the CIDs behind the D25 lists and the counter-ion list used in step B.

    Inputs: results (dict from canonical.run_all_steps); patterns. Output: none.
    """
    print_heading("Step A: counter-ion acid parents (D25), found from parent_title")
    for title, cid in results["counter_ion_parents"].items():
        print(f"  {cid:>8}  {title}")
    print_heading("Step A: manual keeps (D25), found from cid_title")
    for title, cid in results["manual_keeps"].items():
        print(f"  {cid:>8}  {title}")
    n_default = len(patterns) - len(canonical.EXTRA_COUNTER_IONS)
    print_heading("Step B: counter-ion list")
    print(f"  RDKit SaltRemover default patterns: {n_default}")
    print(f"  added by us ({len(canonical.EXTRA_COUNTER_IONS)}): {', '.join(canonical.EXTRA_COUNTER_IONS)}")


def print_hand_checked(titles):
    """Print the hand-checked CID lists with their PubChem titles, so they can be verified.

    Input: titles (dict {cid: title}). Output: none.
    """
    print_heading("Hand-checked lists (WO-003 build)")
    print("  one drug made of several molecules (flag 'mixture'):")
    for cid, why in canonical.ONE_DRUG_SEVERAL_MOLECULES.items():
        print(f"    {cid:>10}  {titles.get(cid, '(not in data)'):<25}  {why}")
    print("  mirror-image forms kept separate (flag 'isomer_ambiguous'):")
    for cid, why in canonical.ISOMERS_KEPT_SEPARATE.items():
        print(f"    {cid:>10}  {titles.get(cid, '(not in data)'):<25}  {why}")


def print_step_b(outcomes, titles):
    """Print the outcome of step B for every multi-piece parentless CID.

    Inputs: outcomes (DataFrame from step B); titles (dict). Output: none.
    """
    print_heading(f"Step B: the {len(outcomes)} parentless multi-piece CIDs")
    for outcome, count in outcomes["outcome"].value_counts().sort_index().items():
        print(f"  {count:>3}  {outcome}")
    print()
    for _, row in outcomes.sort_values(["outcome", "cid"]).iterrows():
        if row["rule"] == canonical.RULE_FRAGMENT_MATCH:
            detail = f"-> {row['base']} {titles.get(row['base'], '')}"
        else:
            detail = f"{len(row['drug_pieces'])} drug piece(s)"
        removed = ", ".join(name.replace("RDKit default ", "") for name in row["counter_ions"]) or "-"
        print(f"  {row['cid']:>10}  {row['cid_title'][:42]:<42}  {row['outcome'][:36]:<36}"
              f"  removed: {removed[:40]:<40}  {detail}")


def print_step_c(isomer_groups, titles):
    """Print every connectivity key shared by 2 or more bases, and what D24 decided.

    Inputs: isomer_groups (DataFrame from step C); titles (dict). Output: none.
    """
    n_keys = isomer_groups["base_key"].nunique()
    print_heading(f"Step C: {n_keys} connectivity keys shared by 2 or more bases (D24)")
    for key, group in isomer_groups.groupby("base_key", sort=True):
        print(f"  {key}")
        for _, row in group.iterrows():
            label = "label" if row["has_label"] else "no label"
            print(f"     base {row['base']:>10} {titles.get(row['base'], '')[:34]:<34} {label:<8}"
                  f" -> drug {row['drug_id']:>10}  {row['decision']}")


def print_manual_merges(manual_merges, drugs, titles):
    """Print every manual merge (after step C), and the possible merges left alone.

    Inputs: manual_merges (report DataFrame from canonical.apply_manual_merges);
    drugs (DataFrame); titles (dict). Output: none.
    """
    names = drugs.set_index("drug_id")["name"]
    print_heading(f"Manual merges after step C ({len(manual_merges)} CIDs)")
    for _, row in manual_merges.sort_values(["to_drug", "cid"]).iterrows():
        print(f"  {row['cid']:>10} {row['cid_title'][:30]:<30} drug {row['from_drug']:>10}"
              f" -> {row['to_drug']:>10} {names[row['to_drug']][:22]:<22} {row['reason']}")
    print("  possible, not merged:")
    for drug_a, drug_b, note in canonical.POSSIBLE_MERGES_NOT_MADE:
        print(f"    drug {drug_a} {names[drug_a]!r} and drug {drug_b} {names[drug_b]!r}: {note}")


def print_counts(cid_to_drug, drugs):
    """Print the number of canonical drugs and the counts per rule and per flag.

    Inputs: cid_to_drug, drugs (DataFrames). Output: none.
    """
    print_heading("Result")
    print(f"  CIDs: {len(cid_to_drug)}   canonical drugs: {len(drugs)}"
          f"   CIDs merged away: {len(cid_to_drug) - len(drugs)}")
    print("  CIDs per rule:")
    for rule, count in cid_to_drug["rule"].value_counts().sort_index().items():
        print(f"    {rule:<17} {count:>5}")
    print("  CIDs per flag:")
    flags = cid_to_drug["flag"].replace("", "(none)")
    for flag, count in flags.value_counts().sort_index().items():
        print(f"    {flag:<17} {count:>5}")
    print(f"  CIDs in a mirror-image group (in_isomer_group): {int(cid_to_drug['in_isomer_group'].sum())}")


def print_largest_groups(drugs):
    """Print the drugs that collected the most CIDs.

    Input: drugs (DataFrame). Output: none.
    """
    print_heading(f"The {TOP_GROUPS} largest merge groups")
    largest = drugs.sort_values(["n_cids", "drug_id"], ascending=[False, True]).head(TOP_GROUPS)
    for _, row in largest.iterrows():
        print(f"  {row['drug_id']:>10} {row['name'][:28]:<28} {row['n_cids']} CIDs: {row['cids']}")


# ---------------------------------------------------------------------------
# The summary checks
# ---------------------------------------------------------------------------


def summary_checks(cid_to_drug, titles):
    """Run and print the work order's checks.

    Inputs: cid_to_drug (DataFrame); titles (dict).
    Output: True if every check passed.
    """
    print_heading("Checks")
    results = []

    warfarin = drug_ids_of(cid_to_drug, WARFARIN_CIDS)
    for cid, drug_id in zip(WARFARIN_CIDS, warfarin):
        print(f"  warfarin {cid:>9} {titles[cid]:<16} -> drug {drug_id}")
    results.append(("warfarin's 4 CIDs -> 1 drug", len(set(warfarin)) == 1))

    n_merged = 0
    for parent, salt in SALT_PARENT_PAIRS:
        parent_drug, salt_drug = drug_ids_of(cid_to_drug, [parent, salt])
        n_merged += parent_drug == salt_drug
        print(f"  pair {parent:>8} {titles[parent][:14]:<14} -> {parent_drug:>8} |"
              f" {salt:>9} {titles[salt][:26]:<26} -> {salt_drug:>8}")
    results.append((f"{n_merged} of {len(SALT_PARENT_PAIRS)} salt pairs merged", n_merged == len(SALT_PARENT_PAIRS)))

    esomeprazole = set(drug_ids_of(cid_to_drug, ESOMEPRAZOLE_CIDS))
    omeprazole = drug_ids_of(cid_to_drug, [OMEPRAZOLE_CID])[0]
    print(f"  esomeprazole's 5 CIDs -> {sorted(esomeprazole)}; omeprazole -> {omeprazole}")
    results.append(("esomeprazole 5 -> 1 drug, not omeprazole",
                    len(esomeprazole) == 1 and omeprazole not in esomeprazole))

    citalopram = set(drug_ids_of(cid_to_drug, CITALOPRAM_CIDS))
    escitalopram = set(drug_ids_of(cid_to_drug, ESCITALOPRAM_CIDS))
    print(f"  citalopram -> {sorted(citalopram)}; escitalopram -> {sorted(escitalopram)}")
    results.append(("citalopram and escitalopram: two separate drugs",
                    len(citalopram) == 1 and len(escitalopram) == 1 and citalopram != escitalopram))

    lithium, calcium = drug_ids_of(cid_to_drug, [LITHIUM_CARBONATE_CID, CALCIUM_CARBONATE_CID])
    print(f"  lithium carbonate -> {lithium}; calcium carbonate -> {calcium}")
    results.append(("lithium carbonate != calcium carbonate", lithium != calcium))

    fumarate, tartrate = drug_ids_of(cid_to_drug, [FORMOTEROL_FUMARATE_CID, ARFORMOTEROL_TARTRATE_CID])
    print(f"  formoterol fumarate -> {fumarate}; arformoterol tartrate -> {tartrate}")
    results.append(("formoterol fumarate -> formoterol 3410, arformoterol stays 3083544",
                    fumarate == FORMOTEROL_CID and tartrate == ARFORMOTEROL_CID))

    sources = list(canonical.MANUAL_MERGES)
    n_in_place = sum(drug_id == canonical.MANUAL_MERGES[cid][0]
                     for cid, drug_id in zip(sources, drug_ids_of(cid_to_drug, sources)))
    results.append((f"{n_in_place} of {len(sources)} manual merges in place", n_in_place == len(sources)))

    print()
    for description, passed in results:
        print(f"  {'PASS' if passed else 'FAIL'}  {description}")
    return all(passed for _, passed in results)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Build the three tables, write them and print the summary.

    Output: the exit code (int): 0 if every check passed, otherwise 1.
    """
    RDLogger.DisableLog("rdApp.*")  # RDKit's InChI warnings would flood the summary
    print("Canonical drug table (WO-003)")
    print(f"Python {platform.python_version()}, pandas {pd.__version__}, RDKit {rdkit.__version__}")

    parent_map = canonical.read_parent_map(PARENT_MAP_CSV)
    edges = canonical.read_edge_columns(EDGE_CSV)
    edge_cids = sorted(set(edges["drug1_cid"]) | set(edges["drug2_cid"]))
    print(f"Edge rows: {len(edges)}   distinct CIDs: {len(edge_cids)}   parent-map rows: {len(parent_map)}")
    if len(edge_cids) != EXPECTED_CID_COUNT or set(edge_cids) != set(parent_map["cid"]):
        raise ValueError("the edge file's CIDs and the parent map's CIDs must be the same 1,685")

    labelled_cids = canonical.labelled_cids_from_edges(edges)
    name_rows = canonical.name_rows_from_edges(edges)
    patterns = canonical.counter_ion_patterns()
    titles = make_title_lookup(parent_map)

    results = canonical.run_all_steps(parent_map, labelled_cids, patterns)
    work = results["work"]
    cid_to_drug = canonical.build_cid_to_drug(work)
    canonical.check_one_drug_per_cid(cid_to_drug, edge_cids)
    drugs = canonical.build_drug_table(work, name_rows, labelled_cids)
    review = canonical.build_merge_review(work, drugs, name_rows, labelled_cids)

    print_step_a_lists(results, patterns)
    print_hand_checked(titles)
    print_step_b(results["salt_outcomes"], titles)
    print_step_c(results["isomer_groups"], titles)
    print_manual_merges(results["manual_merges"], drugs, titles)
    print_counts(cid_to_drug, drugs)
    print_largest_groups(drugs)
    all_passed = summary_checks(cid_to_drug, titles)

    print_heading("Files")
    write_csv(cid_to_drug, CID_TO_DRUG_CSV)
    write_csv(drugs, DRUGS_CSV)
    write_csv(review, MERGE_REVIEW_CSV)
    print(f"  merge_review: {len(review)} CIDs, {review['drug_id'].nunique()} drugs")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
