"""Offline tests for src/ddi/data/canonical.py (WO-003).

The tests use a tiny made-up "parent map" of about 20 CIDs instead of the real
1,685. The SMILES are real molecules, so RDKit computes real InChIKeys and the
fragment matching in step B works exactly as on the real data. The CIDs
themselves (1, 2, 3, ...) are made up.
"""

import pandas as pd
import pytest
from rdkit import Chem

from ddi.data import canonical
from ddi.data.pubchem import connectivity_key

# ---------------------------------------------------------------------------
# Test molecules (SMILES)
# ---------------------------------------------------------------------------

WARFARIN = "CC(=O)CC(C1=CC=CC=C1)C2=C(C3=CC=CC=C3OC2=O)O"
R_WARFARIN = "CC(=O)C[C@H](C1=CC=CC=C1)C2=C(C3=CC=CC=C3OC2=O)O"
S_WARFARIN = "CC(=O)C[C@@H](C1=CC=CC=C1)C2=C(C3=CC=CC=C3OC2=O)O"
WARFARIN_SODIUM = "CC(=O)CC(C1=CC=CC=C1)C2=C(C3=CC=CC=C3OC2=O)[O-].[Na+]"
OMEPRAZOLE = "CC1=CN=C(C(=C1OC)C)CS(=O)C2=NC3=C(N2)C=C(C=C3)OC"
ESOMEPRAZOLE = "CC1=CN=C(C(=C1OC)C)C[S@](=O)C2=NC3=C(N2)C=C(C=C3)OC"
ESOMEPRAZOLE_MG = ESOMEPRAZOLE + ".[Mg+2]"
CARBONIC_ACID = "C(=O)(O)O"
LITHIUM_CARBONATE = "[Li+].[Li+].C(=O)([O-])[O-]"
CALCIUM_CARBONATE = "C(=O)([O-])[O-].[Ca+2]"
ESTRONE_SULFATE = "C[C@]12CCC3C(C1CCC2=O)CCC4=C3C=CC(=C4)OS(=O)(=O)O"
CONJUGATED_ESTROGENS = "C[C@]12CCC3C(C1CCC2=O)CCC4=C3C=CC(=C4)OS(=O)(=O)[O-].[Na+]"
IMIPRAMINE = "CN(C)CCCN1C2=CC=CC=C2CCC3=CC=CC=C31"
PAMOIC_ACID = "C1=CC=C2C(=C1)C=C(C(=C2CC3=C(C(=CC4=CC=CC=C43)C(=O)O)O)O)C(=O)O"
IMIPRAMINE_PAMOATE = f"{IMIPRAMINE}.{IMIPRAMINE}.{PAMOIC_ACID}"
LEVODOPA = "C1=CC(=C(C=C1C[C@@H](C(=O)O)N)O)O"
CARBIDOPA_LEVODOPA = "CC(CC1=CC(=C(C=C1)O)O)(C(=O)O)NN." + LEVODOPA
POTASSIUM_CHLORIDE = "[Cl-].[K+]"
RIZATRIPTAN = "CN(C)CCC1=CNC2=C1C=C(C=C2)CN3C=NC=N3"
RIZATRIPTAN_BENZOATE = RIZATRIPTAN + ".C1=CC=C(C=C1)C(=O)O"
SORBITOL = "C([C@H]([C@H]([C@@H]([C@H](CO)O)O)O)O)O"
MANNITOL = "C([C@H]([C@H]([C@@H]([C@@H](CO)O)O)O)O)O"
R_IBUPROFEN = "CC(C)CC1=CC=C(C=C1)[C@@H](C)C(=O)O"
S_IBUPROFEN = "CC(C)CC1=CC=C(C=C1)[C@H](C)C(=O)O"
TETRABENAZINE = "CC(C)CC1CN2CCC3=CC(=C(C=C3C2CC1=O)OC)OC"
DEUTETRABENAZINE = "[2H]C([2H])([2H])OC1=C(C=C2C3CC(=O)C(CN3CCC2=C1)CC(C)C)OC([2H])([2H])[2H]"
OXALIPLATIN = "C1CC[C@H]([C@@H](C1)[NH-])[NH-].C(=O)(C(=O)O)O.[Pt+2]"
LEVODOPA_CARBIDOPA = LEVODOPA + ".CC(CC1=CC(=C(C=C1)O)O)(C(=O)O)NN"  # same product, pieces swapped
FORMOTEROL = "CC(CC1=CC=C(C=C1)OC)NCC(C2=CC(=C(C=C2)O)NC=O)O"
ARFORMOTEROL = "C[C@H](CC1=CC=C(C=C1)OC)NC[C@@H](C2=CC(=C(C=C2)O)NC=O)O"
ARFORMOTEROL_TARTRATE = ARFORMOTEROL + ".[C@@H]([C@H](C(=O)O)O)(C(=O)O)O"
FORMOTEROL_FUMARATE_RR = ARFORMOTEROL + ".C(=C/C(=O)O)\\C(=O)O"  # PubChem draws it with (R,R) stereo

# ---------------------------------------------------------------------------
# Building a tiny parent map
# ---------------------------------------------------------------------------


def inchikey(smiles):
    """Return RDKit's standard InChIKey for a SMILES (what PubChem would give)."""
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))


def parent_map_row(cid, title, smiles, status, parent_cid=None, parent_title="", parent_smiles=""):
    """Make one row of a fake cid_parent_map.csv, filled in like WO-002 does.

    status is "self", "found" or "none". For "self" the parent is the CID itself.
    """
    if status == "self":
        parent_cid, parent_title, parent_smiles = cid, title, smiles
    own_key = inchikey(smiles)
    parent_key = inchikey(parent_smiles) if parent_smiles else ""
    return {
        "cid": cid, "cid_title": title, "cid_inchikey": own_key, "cid_smiles": smiles,
        "parent_cid": parent_cid, "n_parents": 0 if parent_cid is None else 1,
        "parent_status": status, "parent_title": parent_title,
        "parent_inchikey": parent_key, "parent_smiles": parent_smiles,
        "connectivity_key": connectivity_key(parent_key or own_key),
    }


def make_parent_map(rows):
    """Turn a list of parent_map_row dicts into a DataFrame with WO-002's types."""
    table = pd.DataFrame(rows)
    table["parent_cid"] = table["parent_cid"].astype("Int64")
    return table


TOY_ROWS = [
    parent_map_row(1, "Warfarin", WARFARIN, "self"),
    parent_map_row(2, "Warfarin Sodium", WARFARIN_SODIUM, "found", 1, "Warfarin", WARFARIN),
    parent_map_row(3, "(R)-Warfarin", R_WARFARIN, "self"),
    parent_map_row(4, "(S)-Warfarin", S_WARFARIN, "self"),
    parent_map_row(10, "Omeprazole", OMEPRAZOLE, "self"),
    parent_map_row(11, "Esomeprazole", ESOMEPRAZOLE, "self"),
    parent_map_row(12, "Esomeprazole Magnesium", ESOMEPRAZOLE_MG, "found", 11, "Esomeprazole", ESOMEPRAZOLE),
    parent_map_row(20, "Lithium Carbonate", LITHIUM_CARBONATE, "found", 767, "Carbonic Acid", CARBONIC_ACID),
    parent_map_row(21, "Calcium Carbonate", CALCIUM_CARBONATE, "found", 767, "Carbonic Acid", CARBONIC_ACID),
    parent_map_row(30, "Estrogens, Conjugated", CONJUGATED_ESTROGENS, "found", 31, "estrone sulfate", ESTRONE_SULFATE),
    parent_map_row(40, "Imipramine", IMIPRAMINE, "self"),
    parent_map_row(41, "Imipramine Pamoate", IMIPRAMINE_PAMOATE, "none"),
    parent_map_row(50, "Levodopa", LEVODOPA, "self"),
    parent_map_row(51, "Carbidopa; Levodopa", CARBIDOPA_LEVODOPA, "none"),
    parent_map_row(60, "Potassium Chloride", POTASSIUM_CHLORIDE, "none"),
    parent_map_row(61, "Rizatriptan Benzoate", RIZATRIPTAN_BENZOATE, "none"),
    parent_map_row(70, "Sorbitol", SORBITOL, "self"),
    parent_map_row(71, "Mannitol", MANNITOL, "self"),
    parent_map_row(80, "(R)-Ibuprofen", R_IBUPROFEN, "self"),
    parent_map_row(81, "(S)-Ibuprofen", S_IBUPROFEN, "self"),
    # a duplicate CID of the carbidopa/levodopa product (like the 2 Augmentin CIDs)
    parent_map_row(52, "Levodopa; Carbidopa", LEVODOPA_CARBIDOPA, "none"),
    # formoterol: PubChem gives the fumarate salt the (R,R) parent, arformoterol (92)
    parent_map_row(90, "Formoterol", FORMOTEROL, "self"),
    parent_map_row(91, "Arformoterol Tartrate", ARFORMOTEROL_TARTRATE, "found", 92, "Arformoterol", ARFORMOTEROL),
    parent_map_row(93, "Formoterol Fumarate", FORMOTEROL_FUMARATE_RR, "found", 92, "Arformoterol", ARFORMOTEROL),
]

# CIDs that appear as drug 1 (have their own label) in the toy world.
TOY_LABELLED = {2, 10, 12, 20, 21, 41, 51, 52, 71, 90, 91, 93}
TOY_COUNTER_ION_PARENTS = {767}
TOY_MANUAL_KEEPS = {30}
TOY_MANUAL_MERGES = {
    52: (51, "a second CID for the same carbidopa/levodopa product"),
    93: (90, "PubChem's parent carries (R,R) stereo"),
}


@pytest.fixture(scope="module")
def patterns():
    """The real counter-ion list (RDKit defaults + our extras)."""
    return canonical.counter_ion_patterns()


@pytest.fixture(scope="module")
def toy_parent_map():
    """The tiny parent map above, as a DataFrame."""
    return make_parent_map(TOY_ROWS)


@pytest.fixture(scope="module")
def toy_steps(toy_parent_map, patterns):
    """Run steps A, B and C and the manual merges on the toy parent map.

    Output: a dict with the working table after step B ("after_b", indexed by
    cid), the final table ("work", indexed by cid), "outcomes" (step B),
    "groups" (step C) and "merges" (manual-merge report).
    """
    work = canonical.step_a_salt_merge(toy_parent_map, TOY_COUNTER_ION_PARENTS, TOY_MANUAL_KEEPS, patterns)
    after_b, outcomes = canonical.step_b_parentless_salts(work, toy_parent_map, patterns, one_drug_several_molecules={})
    work, groups = canonical.step_c_mirror_images(after_b, TOY_LABELLED, kept_separate={})
    work, merges = canonical.apply_manual_merges(work, TOY_MANUAL_MERGES)
    return {"after_b": after_b.set_index("cid", drop=False), "work": work.set_index("cid", drop=False),
            "outcomes": outcomes, "groups": groups, "merges": merges}


@pytest.fixture(scope="module")
def toy_result(toy_steps):
    """The final toy results: (working table indexed by cid, step B outcomes, step C report)."""
    return toy_steps["work"], toy_steps["outcomes"], toy_steps["groups"]


# ---------------------------------------------------------------------------
# Step A
# ---------------------------------------------------------------------------


def test_salt_step_decision_covers_every_rule():
    """Each step-A rule fires in the right case, in the right order."""
    decide = canonical.salt_step_decision
    counter, manual = {767}, {30}
    assert decide(1, "self", 1, counter, manual) == (1, canonical.RULE_SELF)
    assert decide(2, "found", 1, counter, manual) == (1, canonical.RULE_SALT_PARENT)
    assert decide(20, "found", 767, counter, manual) == (20, canonical.RULE_COUNTER_ION_KEPT)
    assert decide(30, "found", 31, counter, manual) == (30, canonical.RULE_MANUAL_KEEP)
    assert decide(60, "none", None, counter, manual) == (60, canonical.RULE_NO_PARENT_KEPT)
    assert decide(61, "multiple", None, counter, manual) == (61, canonical.RULE_NO_PARENT_KEPT)
    # the counter-ion acid itself (e.g. citric acid) is its own drug
    assert decide(767, "self", 767, counter, manual) == (767, canonical.RULE_SELF)


def test_salt_step_decision_refuses_failed_lookups():
    """A failed PubChem lookup must be rerun, not silently kept."""
    with pytest.raises(ValueError):
        canonical.salt_step_decision(5, "failed", None, set(), set())


def test_find_cids_by_title(toy_parent_map):
    """Titles are turned into CIDs, and a missing title is an error."""
    found = canonical.find_cids_by_title(toy_parent_map, "parent_title", "parent_cid", ["Carbonic Acid"])
    assert found == {"Carbonic Acid": 767}
    with pytest.raises(ValueError):
        canonical.find_cids_by_title(toy_parent_map, "cid_title", "cid", ["Not A Drug"])


def test_counter_ion_parent_does_not_merge_carbonates(toy_result):
    """D25: lithium carbonate and calcium carbonate share the parent carbonic
    acid, but must stay two drugs, each with its own connectivity key."""
    work, _, _ = toy_result
    assert work.at[20, "drug_id"] == 20
    assert work.at[21, "drug_id"] == 21
    assert work.at[20, "rule"] == canonical.RULE_COUNTER_ION_KEPT
    assert work.at[20, "base_key"] != work.at[21, "base_key"]
    # the drug is the whole salt, so its feature SMILES is the whole SMILES
    assert work.at[20, "feature_smiles"] == LITHIUM_CARBONATE


def test_manual_keep_and_salt_parent(toy_result):
    """Conjugated estrogens keeps its ID; warfarin sodium joins warfarin."""
    work, _, _ = toy_result
    assert (work.at[30, "drug_id"], work.at[30, "rule"]) == (30, canonical.RULE_MANUAL_KEEP)
    assert (work.at[2, "drug_id"], work.at[2, "rule"]) == (1, canonical.RULE_SALT_PARENT)
    assert work.at[1, "rule"] == canonical.RULE_SELF


# ---------------------------------------------------------------------------
# Molecule helpers
# ---------------------------------------------------------------------------


def test_counter_ion_must_cover_the_whole_piece(patterns):
    """A lone chloride is a counter-ion; a drug that contains chlorine is not."""
    chloride = Chem.MolFromSmiles("[Cl-]")
    chlorobenzene = Chem.MolFromSmiles("Clc1ccccc1")
    assert canonical.matching_counter_ion(chloride, patterns) is not None
    assert canonical.matching_counter_ion(chlorobenzene, patterns) is None


def test_extra_counter_ions_match_charged_and_neutral_forms(patterns):
    """Citrate is found both as citric acid and as a charged citrate."""
    citric_acid = Chem.MolFromSmiles("C(C(=O)O)C(CC(=O)O)(C(=O)O)O")
    citrate = Chem.MolFromSmiles("C(C(=O)[O-])C(CC(=O)[O-])(C(=O)[O-])O")
    assert canonical.matching_counter_ion(citric_acid, patterns) == "citrate"
    assert canonical.matching_counter_ion(citrate, patterns) == "citrate"


def test_pamoate_is_bigger_than_imipramine_but_is_removed(patterns):
    """The trap from T2 Step 5: "largest piece" alone would pick pamoic acid."""
    assert Chem.MolFromSmiles(PAMOIC_ACID).GetNumAtoms() > Chem.MolFromSmiles(IMIPRAMINE).GetNumAtoms()
    pieces = canonical.find_salt_pieces(IMIPRAMINE_PAMOATE, patterns)
    assert pieces.counter_ions == ["pamoate"]
    assert len(pieces.drug_pieces) == 1  # the two imipramine copies count once
    assert inchikey(pieces.drug_pieces[0]) == inchikey(IMIPRAMINE)


def test_drug_piece_smiles(patterns):
    """One piece: unchanged. Salt: the drug piece. Nothing organic or a metal left: whole SMILES."""
    assert canonical.drug_piece_smiles(IMIPRAMINE, patterns) == IMIPRAMINE
    assert inchikey(canonical.drug_piece_smiles(RIZATRIPTAN_BENZOATE, patterns)) == inchikey(RIZATRIPTAN)
    assert canonical.drug_piece_smiles(POTASSIUM_CHLORIDE, patterns) == POTASSIUM_CHLORIDE
    assert canonical.drug_piece_smiles(OXALIPLATIN, patterns) == OXALIPLATIN


def test_neutral_inchikey_matches_the_uncharged_drug():
    """A carboxylate piece gets the same InChIKey as the neutral acid."""
    charged = Chem.MolFromSmiles("CC(C)CC1=CC=C(C=C1)C(C)C(=O)[O-]")
    assert canonical.neutral_inchikey(charged) == inchikey("CC(C)CC1=CC=C(C=C1)C(C)C(=O)O")


# ---------------------------------------------------------------------------
# Step B
# ---------------------------------------------------------------------------


def test_parentless_salt_joins_its_drug(toy_result):
    """Imipramine pamoate's drug piece is imipramine, which is in the data."""
    work, outcomes, _ = toy_result
    assert work.at[41, "drug_id"] == 40
    assert work.at[41, "rule"] == canonical.RULE_FRAGMENT_MATCH
    assert work.at[41, "feature_smiles"] == IMIPRAMINE
    assert work.at[41, "base_key"] == work.at[40, "base_key"]
    outcome = outcomes.set_index("cid").at[41, "outcome"]
    assert outcome == canonical.OUTCOME_FRAGMENT_MATCH


def test_two_fragment_combination_stays_separate(toy_result):
    """Carbidopa; levodopa keeps its own ID even though levodopa is in the data."""
    work, outcomes, _ = toy_result
    assert work.at[51, "drug_id"] == 51
    assert work.at[51, "flag"] == canonical.FLAG_COMBINATION
    assert work.at[51, "rule"] == canonical.RULE_NO_PARENT_KEPT
    assert outcomes.set_index("cid").at[51, "outcome"] == canonical.OUTCOME_COMBINATION


def test_inorganic_only_and_no_match_keep_their_id(toy_result):
    """Potassium chloride has no drug piece; rizatriptan isn't in the toy data."""
    work, outcomes, _ = toy_result
    by_cid = outcomes.set_index("cid")
    assert (work.at[60, "drug_id"], work.at[60, "flag"]) == (60, canonical.FLAG_NONE)
    assert by_cid.at[60, "outcome"] == canonical.OUTCOME_INORGANIC
    assert work.at[61, "drug_id"] == 61
    assert by_cid.at[61, "outcome"] == canonical.OUTCOME_NO_MATCH
    assert inchikey(work.at[61, "feature_smiles"]) == inchikey(RIZATRIPTAN)
    assert set(outcomes["cid"]) == {41, 51, 52, 60, 61}  # only the multi-piece "none" rows


def test_mixture_list_gives_mixture_flag(patterns):
    """A hand-checked multi-molecule drug is flagged "mixture", not "combination"."""
    result = canonical.classify_parentless_salt(51, CARBIDOPA_LEVODOPA, patterns, {}, {51: "test"})
    assert (result["outcome"], result["flag"]) == (canonical.OUTCOME_MIXTURE, canonical.FLAG_MIXTURE)


def test_metal_complex_is_kept_whole(patterns):
    """Oxaliplatin: the platinum isn't a counter-ion, so no fragment matching."""
    diaminocyclohexane = "N[C@@H]1CCCC[C@H]1N"
    known = {inchikey(diaminocyclohexane): 999}
    result = canonical.classify_parentless_salt(5, OXALIPLATIN, patterns, known, {})
    assert result["outcome"] == canonical.OUTCOME_METAL_COMPLEX
    assert result["base"] == 5


# ---------------------------------------------------------------------------
# Step C helpers: stereo relations
# ---------------------------------------------------------------------------


def test_stereo_relation():
    """The InChI comparison tells apart the cases D24 cares about."""
    assert canonical.stereo_relation(WARFARIN, R_WARFARIN) == canonical.RELATION_SAME
    assert canonical.stereo_relation(R_WARFARIN, S_WARFARIN) == canonical.RELATION_MIRROR
    assert canonical.stereo_relation(SORBITOL, MANNITOL) == canonical.RELATION_DIASTEREOMERS
    assert canonical.stereo_relation(TETRABENAZINE, DEUTETRABENAZINE) == canonical.RELATION_DIFFERENT
    assert canonical.stereo_relation(WARFARIN_SODIUM, WARFARIN) == canonical.RELATION_DIFFERENT


def test_exactly_one_labelled_base_merges_the_others():
    """Warfarin's case: (R)- and (S)-warfarin have no label, warfarin has one."""
    smiles = {1: WARFARIN, 3: R_WARFARIN, 4: S_WARFARIN}
    decisions = canonical.decide_isomer_group([1, 3, 4], {1}, smiles, kept_separate={})
    assert {base: drug_id for base, (drug_id, _, _) in decisions.items()} == {1: 1, 3: 1, 4: 1}
    assert not any(flagged for _, flagged, _ in decisions.values())


def test_two_labelled_bases_stay_separate():
    """Esomeprazole and omeprazole both have labels, so both stay."""
    smiles = {10: OMEPRAZOLE, 11: ESOMEPRAZOLE}
    decisions = canonical.decide_isomer_group([10, 11], {10, 11}, smiles, kept_separate={})
    assert decisions[10][0] == 10 and decisions[11][0] == 11
    assert not decisions[10][1] and not decisions[11][1]


def test_no_labelled_base_flags_everything():
    """With no labelled form there is nothing to merge into: all flagged."""
    smiles = {80: R_IBUPROFEN, 81: S_IBUPROFEN}
    decisions = canonical.decide_isomer_group([80, 81], set(), smiles, kept_separate={})
    assert decisions == {80: (80, True, "unlabelled, no labelled form"),
                         81: (81, True, "unlabelled, no labelled form")}


def test_diastereomer_and_hand_list_are_not_merged():
    """Sorbitol isn't a mirror image of mannitol; a hand-listed isomer stays too."""
    decisions = canonical.decide_isomer_group([70, 71], {71}, {70: SORBITOL, 71: MANNITOL}, kept_separate={})
    assert decisions[70][:2] == (70, True)
    smiles = {1: WARFARIN, 3: R_WARFARIN}
    decisions = canonical.decide_isomer_group([1, 3], {1}, smiles, kept_separate={3: "test"})
    assert decisions[3][:2] == (3, True)


# ---------------------------------------------------------------------------
# Step C on the toy data
# ---------------------------------------------------------------------------


def test_warfarin_four_cids_become_one_drug(toy_result):
    """All 4 warfarin CIDs end up as drug 1, with the expected rules."""
    work, _, _ = toy_result
    assert set(work.loc[[1, 2, 3, 4], "drug_id"]) == {1}
    assert list(work.loc[[1, 2, 3, 4], "rule"]) == [
        canonical.RULE_SELF, canonical.RULE_SALT_PARENT,
        canonical.RULE_ISOMER_MERGED, canonical.RULE_ISOMER_MERGED]


def test_esomeprazole_stays_apart_from_omeprazole(toy_result):
    """Esomeprazole + its magnesium salt = one drug, different from omeprazole.
    Step C looked at them (in_isomer_group) but didn't change their drug, so
    the rules are still step A's."""
    work, _, groups = toy_result
    assert work.at[12, "drug_id"] == work.at[11, "drug_id"] == 11
    assert work.at[10, "drug_id"] == 10
    assert list(work.loc[[10, 11, 12], "rule"]) == [
        canonical.RULE_SELF, canonical.RULE_SELF, canonical.RULE_SALT_PARENT]
    assert work.loc[[10, 11, 12], "in_isomer_group"].all()
    assert set(work.loc[[10, 11, 12], "flag"]) == {canonical.FLAG_NONE}
    assert set(groups["base"]) >= {10, 11}


def test_isomer_flags_on_toy_data(toy_result):
    """Sorbitol and both ibuprofen forms get the isomer_ambiguous flag; mannitol doesn't."""
    work, _, _ = toy_result
    flagged = set(work.index[work["flag"] == canonical.FLAG_ISOMER_AMBIGUOUS])
    assert flagged == {70, 80, 81}


# ---------------------------------------------------------------------------
# Manual merges (after step C) and the rule column
# ---------------------------------------------------------------------------


def test_manual_merge_joins_duplicate_product(toy_steps):
    """Two labelled CIDs of one combination product: D24 keeps them apart,
    the manual list joins them. The CID keeps its combination flag."""
    work = toy_steps["work"]
    assert toy_steps["after_b"].at[52, "base"] == 52  # step B kept it as its own drug
    assert work.at[52, "drug_id"] == 51
    assert work.at[52, "rule"] == canonical.RULE_MANUAL_MERGE
    assert work.at[52, "flag"] == canonical.FLAG_COMBINATION
    assert work.at[51, "rule"] == canonical.RULE_NO_PARENT_KEPT  # the target didn't move


def test_formoterol_override(toy_steps):
    """Formoterol fumarate's PubChem parent is arformoterol; the manual list
    moves it to formoterol, while arformoterol tartrate stays with arformoterol."""
    work, merges = toy_steps["work"], toy_steps["merges"].set_index("cid")
    assert toy_steps["after_b"].at[93, "base"] == 92  # step A followed PubChem's parent
    assert (work.at[93, "drug_id"], work.at[93, "rule"]) == (90, canonical.RULE_MANUAL_MERGE)
    assert (work.at[91, "drug_id"], work.at[91, "rule"]) == (92, canonical.RULE_SALT_PARENT)
    assert (work.at[90, "drug_id"], work.at[90, "rule"]) == (90, canonical.RULE_SELF)
    assert (merges.at[93, "from_drug"], merges.at[93, "to_drug"]) == (92, 90)


def test_rule_column_says_which_step_decided(toy_steps):
    """rule = the step that decided the drug_id: the step-A/B rule if the drug
    didn't change later, "isomer_merged" if step C changed it, "manual_merge"
    if the manual list changed it. Step C's look shows in in_isomer_group."""
    after_b, work = toy_steps["after_b"], toy_steps["work"]
    for cid in work.index:
        base_after_b = after_b.at[cid, "base"]
        if cid in TOY_MANUAL_MERGES:
            expected = canonical.RULE_MANUAL_MERGE
        elif work.at[cid, "drug_id"] != base_after_b:
            expected = canonical.RULE_ISOMER_MERGED
        else:
            expected = after_b.at[cid, "rule"]
        assert work.at[cid, "rule"] == expected, cid
    assert set(work.index[work["rule"] == canonical.RULE_ISOMER_MERGED]) == {3, 4}
    in_group = set(work.index[work["in_isomer_group"]])
    assert in_group == {1, 2, 3, 4, 10, 11, 12, 51, 52, 70, 71, 80, 81, 90, 91, 93}


def test_manual_merge_checks_catch_bad_entries(toy_steps):
    """Typos in the manual list stop the build instead of fusing or splitting drugs."""
    work = toy_steps["work"].reset_index(drop=True)
    bad_lists = [
        {999: (1, "CID not in the data")},
        {3: (999, "target is not a drug")},
        {3: (10, "chain"), 10: (11, "chain")},
        {2: (1, "already in that drug")},
        {1: (10, "warfarin's own CID would leave its salt behind")},
    ]
    for bad in bad_lists:
        with pytest.raises(ValueError):
            canonical.apply_manual_merges(work, bad)


# ---------------------------------------------------------------------------
# One drug per CID, and the output tables
# ---------------------------------------------------------------------------


def test_every_cid_maps_to_exactly_one_drug(toy_result):
    """The T2 promise: each CID appears once, with a drug_id."""
    work, _, _ = toy_result
    cid_to_drug = canonical.build_cid_to_drug(work.reset_index(drop=True))
    canonical.check_one_drug_per_cid(cid_to_drug, [row["cid"] for row in TOY_ROWS])
    assert len(cid_to_drug) == len(TOY_ROWS)
    assert cid_to_drug["cid"].is_unique
    assert list(cid_to_drug.columns) == canonical.CID_TO_DRUG_COLUMNS


def test_check_one_drug_per_cid_catches_problems():
    """A repeated CID, a missing CID and an empty drug_id are all errors."""
    good = pd.DataFrame({"cid": [1, 2], "drug_id": [1, 1]})
    canonical.check_one_drug_per_cid(good, [1, 2])
    with pytest.raises(ValueError):
        canonical.check_one_drug_per_cid(pd.DataFrame({"cid": [1, 1], "drug_id": [1, 2]}), [1])
    with pytest.raises(ValueError):
        canonical.check_one_drug_per_cid(good, [1, 2, 3])
    with pytest.raises(ValueError):
        canonical.check_one_drug_per_cid(pd.DataFrame({"cid": [1], "drug_id": [None]}), [1])


def test_name_rows_count_both_sides():
    """A name's rows add up over drug 1 and drug 2."""
    edges = pd.DataFrame({
        "drug1_cid": [1, 1, 2], "drug2_cid": [2, 3, 1],
        "drug1_standardized_name": ["Warfarin", "Warfarin", "WARFARIN SODIUM"],
        "drug2_standardized_name": ["WARFARIN SODIUM", "(R)-warfarin", "Warfarin"],
    })
    rows = canonical.name_rows_from_edges(edges).set_index(["cid", "name"])["rows"]
    assert rows[(1, "Warfarin")] == 3
    assert rows[(2, "WARFARIN SODIUM")] == 2
    assert canonical.labelled_cids_from_edges(edges) == {1, 2}


def test_choose_drug_name():
    """The drug_id's own name wins; otherwise the most frequent; ties alphabetical."""
    name_rows = pd.DataFrame({"cid": [1, 2, 2, 5, 6],
                              "name": ["Warfarin", "WARFARIN SODIUM", "Coumadin", "B name", "A name"],
                              "rows": [1, 50, 70, 3, 3]})
    assert canonical.choose_drug_name(1, [1, 2], name_rows) == "Warfarin"
    assert canonical.choose_drug_name(9, [2], name_rows) == "Coumadin"
    assert canonical.choose_drug_name(9, [5, 6], name_rows) == "A name"
    assert canonical.choose_drug_name(9, [7], name_rows) == ""


def test_drug_table_and_review(toy_result):
    """drugs.csv has one row per drug; the review lists multi-CID drugs and flags."""
    work, _, _ = toy_result
    work = work.reset_index(drop=True)
    work["rule_before_step_c"] = work["rule"]
    name_rows = pd.DataFrame({"cid": [1, 2, 3], "name": ["Warfarin", "WARFARIN SODIUM", "(R)-warfarin"],
                              "rows": [5, 9, 1]})
    drugs = canonical.build_drug_table(work, name_rows, TOY_LABELLED).set_index("drug_id")
    assert drugs["n_cids"].sum() == len(TOY_ROWS)
    assert drugs.at[1, "name"] == "Warfarin"
    assert drugs.at[1, "cids"] == "1;2;3;4"
    assert drugs.at[1, "all_names"] == "(R)-warfarin;Warfarin;WARFARIN SODIUM"
    assert bool(drugs.at[1, "has_label"]) is True
    assert drugs.at[1, "feature_smiles"] == WARFARIN
    review = canonical.build_merge_review(work, drugs.reset_index(), name_rows, TOY_LABELLED)
    assert list(review.columns) == canonical.REVIEW_COLUMNS
    assert {1, 2, 3, 4, 51, 70}.issubset(set(review["cid"]))
    assert 60 not in set(review["cid"])  # a plain single-CID drug with no flag
    assert list(review["drug_id"]) == sorted(review["drug_id"])


def test_read_parent_map_keeps_text_like_none(tmp_path):
    """Only empty cells are missing: a title "None" stays text, blanks become ""."""
    csv_path = tmp_path / "map.csv"
    columns = ["cid", "cid_title", "cid_inchikey", "cid_smiles", "parent_cid", "n_parents",
               "parent_status", "parent_title", "parent_inchikey", "parent_smiles", "connectivity_key"]
    csv_path.write_text(",".join(columns) + "\n" + "7,None,KEY,C,,0,none,,,,KEYKEYKEYKEYKE\n", encoding="utf-8")
    table = canonical.read_parent_map(csv_path)
    assert table.at[0, "cid_title"] == "None"
    assert table.at[0, "parent_title"] == ""
    assert pd.isna(table.at[0, "parent_cid"])
