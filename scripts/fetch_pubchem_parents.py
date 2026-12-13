"""Look up the PubChem parent compound of every drug CID in the edge file.

Work order WO-002 (roadmap task T2). Run it from the repo root:

    .venv\\Scripts\\python.exe scripts\\fetch_pubchem_parents.py

What it does, in order:
1. Reads drug1_cid and drug2_cid from the main edge file and takes every
   distinct CID (it expects 1,685 and stops if the count is different).
2. Asks PubChem for each CID's parent compound (one request per CID).
3. Asks PubChem for Title, InChIKey and SMILES of every CID, then of any
   parent that isn't in the edge file (batches of 100 CIDs).
4. Writes data/interim/cid_parent_map.csv, one row per CID.
5. Prints a summary: parent_status counts, warfarin, the 7 salt-parent
   pairs from T1, and how many HTTP requests this run made.

Every answer is cached under data/interim/pubchem_cache/, so a second run
makes 0 requests. Failed lookups are not cached; rerun the script to retry them.
It doesn't merge any drugs; it only collects the facts for Kaden's merge rule.
"""

import datetime
import sys
from pathlib import Path

import requests

from ddi.data import pubchem

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Paths are built from the repo root (the folder above scripts/).
REPO_ROOT = Path(__file__).resolve().parent.parent
EDGE_CSV = REPO_ROOT / "data" / "raw" / "ddi_pubchem_resolved_qc_with_atc.csv"
CACHE_DIR = REPO_ROOT / "data" / "interim" / "pubchem_cache"
OUTPUT_CSV = REPO_ROOT / "data" / "interim" / "cid_parent_map.csv"

# T1 counted 1,685 distinct CIDs (docs/data/data_findings.md, §3.1).
EXPECTED_CID_COUNT = 1685

# Print a progress line every this many parent lookups.
PROGRESS_EVERY = 100

# The 4 warfarin CIDs found in T1 (data_findings.md, "Warfarin has 4 CIDs").
WARFARIN_CIDS = [54678486, 16204922, 54684598, 54688261]

# The 7 salt-parent pairs among T1's 10 most-repeated pairs (parent, salt).
SALT_PARENT_PAIRS = [
    (33741, 63013),      # Tramadol / TRAMADOL HYDROCHLORIDE
    (3121, 23663956),    # VALPROIC ACID / DIVALPROEX SODIUM
    (3033, 5018304),     # DICLOFENAC / DICLOFENAC SODIUM
    (446157, 5282455),   # ROSUVASTATIN / ROSUVASTATIN CALCIUM
    (4946, 62882),       # Propranolol / PROPRANOLOL HYDROCHLORIDE
    (4091, 14219),       # Metformin / METFORMIN HYDROCHLORIDE
    (2477, 36431),       # BUSPIRONE / BUSPIRONE HYDROCHLORIDE
]


# ---------------------------------------------------------------------------
# Summary printing
# ---------------------------------------------------------------------------


def print_heading(title):
    """Print a section title underlined with '-'.

    Input: title (str). Output: none (prints).
    """
    print()
    print(title)
    print("-" * len(title))


def print_status_counts(table):
    """Print how many CIDs have each parent_status, plus the distinct-key counts.

    Input: table (DataFrame from pubchem.build_parent_map). Output: none (prints).
    """
    print_heading("parent_status counts")
    counts = table["parent_status"].value_counts()
    for status in [pubchem.STATUS_SELF, pubchem.STATUS_FOUND, pubchem.STATUS_NONE,
                   pubchem.STATUS_MULTIPLE, pubchem.STATUS_FAILED]:
        print(f"  {status:<9} {counts.get(status, 0):>5}")
    print(f"  {'total':<9} {len(table):>5}")

    # parent_cid is filled for "self" (the CID itself) and "found" rows.
    distinct_parents = table["parent_cid"].dropna().nunique()
    keys = table["connectivity_key"]
    distinct_keys = keys[keys != ""].nunique()
    print(f"  distinct parent_cid values      : {distinct_parents}")
    print(f"  distinct connectivity_key values: {distinct_keys}"
          f"  (rows with no key: {(keys == '').sum()})")


def print_cid_rows(table, cids, title):
    """Print cid, title, parent, status and connectivity key for a few CIDs.

    Inputs: table (DataFrame); cids (list of int); title (str), the heading.
    Output: none (prints).
    """
    print_heading(title)
    rows = table.set_index("cid").loc[cids].reset_index()
    columns = ["cid", "cid_title", "parent_status", "parent_cid", "parent_title", "connectivity_key"]
    print(rows[columns].to_string(index=False))


def print_salt_pairs(table):
    """Print, for each of the 7 salt-parent pairs, whether both share a parent_cid.

    Input: table (DataFrame). Output: none (prints).
    """
    print_heading("The 7 salt-parent pairs from T1's top 10")
    by_cid = table.set_index("cid")
    shared_count = 0
    for parent_side, salt_side in SALT_PARENT_PAIRS:
        shares = pubchem.pair_shares_parent(table, parent_side, salt_side)
        shared_count += shares
        print(
            f"  {parent_side:>9} {by_cid.at[parent_side, 'cid_title'][:22]:<22}"
            f" (parent {by_cid.at[parent_side, 'parent_cid']})  |"
            f" {salt_side:>9} {by_cid.at[salt_side, 'cid_title'][:30]:<30}"
            f" (parent {by_cid.at[salt_side, 'parent_cid']})"
            f"  -> {'SAME parent' if shares else 'DIFFERENT'}"
        )
    print(f"  {shared_count} of {len(SALT_PARENT_PAIRS)} pairs share a parent_cid")


def print_failures(parent_errors, failed_batches):
    """Print every failed lookup, so a rerun can be checked.

    Inputs: parent_errors (dict cid -> error); failed_batches (list of
    (first_cid, last_cid, error)). Output: none (prints).
    """
    print_heading("Failures (not cached; rerun the script to retry)")
    if not parent_errors and not failed_batches:
        print("  none")
        return
    for cid, error in sorted(parent_errors.items()):
        print(f"  parent lookup CID {cid}: {error}")
    for first_cid, last_cid, error in failed_batches:
        print(f"  property batch {first_cid}..{last_cid}: {error}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Run all the lookups, write the CSV and print the summary.

    Output: the exit code (int): 0 if nothing failed, otherwise 1.
    """
    print("PubChem parent lookup (WO-002)")
    print(f"Run date         : {datetime.date.today().isoformat()}")
    print(f"requests version : {requests.__version__}")
    print(f"Cache folder     : {CACHE_DIR.relative_to(REPO_ROOT)}")

    cids = pubchem.read_unique_edge_cids(EDGE_CSV, expected_count=EXPECTED_CID_COUNT)
    print(f"Distinct CIDs in edge file: {len(cids)}")

    client = pubchem.PubChemClient(CACHE_DIR)

    print_heading("Step 1: parent lookups (one per CID)")
    parents_by_cid, parent_errors = pubchem.look_up_parents(client, cids, PROGRESS_EVERY)
    print(f"  done; HTTP requests so far: {client.request_count}")

    print_heading("Step 2: properties (Title, InChIKey, SMILES)")
    properties_by_cid, failed_batches = pubchem.look_up_properties(client, cids)
    extra_parents = pubchem.parent_cids_needing_properties(parents_by_cid, set(cids))
    print(f"  parents not in the edge file: {len(extra_parents)}")
    extra_properties, extra_failed = pubchem.look_up_properties(client, extra_parents)
    properties_by_cid.update(extra_properties)
    failed_batches += extra_failed
    print(f"  done; HTTP requests so far: {client.request_count}")

    table = pubchem.build_parent_map(cids, parents_by_cid, properties_by_cid)
    if len(table) != EXPECTED_CID_COUNT or table["cid"].duplicated().any():
        raise ValueError("output table must have one row per CID")
    table.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {OUTPUT_CSV.relative_to(REPO_ROOT)}: {len(table)} rows, "
          f"{table['cid'].nunique()} unique cid")

    print_status_counts(table)
    print_cid_rows(table, WARFARIN_CIDS, "Warfarin's 4 CIDs")
    print_salt_pairs(table)
    print_failures(parent_errors, failed_batches)

    print(f"\nHTTP requests made in this run: {client.request_count}")
    return 0 if not parent_errors and not failed_batches else 1


if __name__ == "__main__":
    sys.exit(main())
