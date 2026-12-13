"""Offline tests for src/ddi/data/pubchem.py (WO-002).

No test touches the network. A FakeSession stands in for requests.Session:
it hands out prepared responses (or raises prepared errors) and counts
how often it was called. Waiting is replaced by a function that only
records how long it was asked to sleep, so the tests run instantly.
"""

import json

import pandas as pd
import pytest
import requests

from ddi.data import pubchem

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

NOT_FOUND_BODY = {"Fault": {"Code": "PUGREST.NotFound", "Message": "No CIDs found for the given type"}}


class FakeResponse:
    """A minimal stand-in for requests.Response."""

    def __init__(self, status_code, body, headers=None):
        """Store the status code, the JSON body (or None for non-JSON) and headers."""
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}

    def json(self):
        """Return the body, or raise ValueError like requests does for non-JSON."""
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


class FakeSession:
    """Hands out the prepared answers in order; an Exception in the list is raised."""

    def __init__(self, answers):
        """answers: a list of FakeResponse objects or exceptions to raise."""
        self.answers = list(answers)
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        """Record the call and return (or raise) the next prepared answer."""
        self.calls.append(url)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class SleepRecorder:
    """Replaces time.sleep: remembers each requested wait instead of waiting."""

    def __init__(self):
        """Start with no recorded waits."""
        self.waits = []

    def __call__(self, seconds):
        """Record one wait."""
        self.waits.append(seconds)


def make_client(tmp_path, answers, clock=None):
    """Build a PubChemClient with a fake session and fake sleep, caching under tmp_path."""
    session = FakeSession(answers)
    sleep = SleepRecorder()
    client = pubchem.PubChemClient(
        tmp_path / "cache",
        session=session,
        sleep=sleep,
        clock=clock or (lambda: 1000.0),
        min_seconds_between_requests=0.0,  # rate limit tested separately
    )
    return client, session, sleep


def parent_body(*cids):
    """Build a PubChem parent-lookup answer listing the given CIDs."""
    return {"IdentifierList": {"CID": list(cids)}}


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def test_cache_is_reused_so_no_second_request(tmp_path):
    client, session, _ = make_client(tmp_path, [FakeResponse(200, parent_body(3033))])
    url = pubchem.parent_url(5018304)
    cache_file = pubchem.parent_cache_file(client.cache_dir, 5018304)

    first = client.fetch(url, cache_file)
    second = client.fetch(url, cache_file)

    assert len(session.calls) == 1          # only the first fetch hit "PubChem"
    assert client.request_count == 1
    assert first.from_cache is False and second.from_cache is True
    assert pubchem.parse_parent_cids(second) == [3033]


def test_new_client_reads_existing_cache_without_requests(tmp_path):
    client, _, _ = make_client(tmp_path, [FakeResponse(200, parent_body(3033))])
    cache_file = pubchem.parent_cache_file(client.cache_dir, 5018304)
    client.fetch(pubchem.parent_url(5018304), cache_file)

    rerun_client, rerun_session, _ = make_client(tmp_path, [])  # no answers prepared
    result = rerun_client.fetch(pubchem.parent_url(5018304), cache_file)

    assert rerun_session.calls == [] and rerun_client.request_count == 0
    assert pubchem.parse_parent_cids(result) == [3033]


def test_cache_file_stores_url_status_and_body(tmp_path):
    client, _, _ = make_client(tmp_path, [FakeResponse(200, parent_body(3033))])
    cache_file = pubchem.parent_cache_file(client.cache_dir, 5018304)
    client.fetch(pubchem.parent_url(5018304), cache_file)

    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    assert saved == {"url": pubchem.parent_url(5018304), "status_code": 200, "body": parent_body(3033)}
    assert not cache_file.with_suffix(".tmp").exists()


def test_404_is_cached_and_reported_as_none(tmp_path):
    client, session, _ = make_client(tmp_path, [FakeResponse(404, NOT_FOUND_BODY)])
    cache_file = pubchem.parent_cache_file(client.cache_dir, 5460341)

    result = client.fetch(pubchem.parent_url(5460341), cache_file)
    again = client.fetch(pubchem.parent_url(5460341), cache_file)

    assert result.outcome == pubchem.OUTCOME_NOT_FOUND
    assert cache_file.is_file()
    assert again.from_cache and again.outcome == pubchem.OUTCOME_NOT_FOUND
    assert len(session.calls) == 1
    parents = pubchem.parse_parent_cids(again)
    assert parents == []
    assert pubchem.classify_parent_status(5460341, parents) == ("none", None, 0)


def test_404_without_pubchem_fault_is_not_cached(tmp_path):
    client, _, _ = make_client(tmp_path, [FakeResponse(404, None)])  # e.g. an HTML error page
    cache_file = pubchem.parent_cache_file(client.cache_dir, 1)

    result = client.fetch(pubchem.parent_url(1), cache_file)

    assert result.outcome == pubchem.OUTCOME_FAILED
    assert not cache_file.exists()


# ---------------------------------------------------------------------------
# Retries and failures
# ---------------------------------------------------------------------------


def test_timeouts_are_retried_then_failed_and_not_cached(tmp_path):
    timeouts = [requests.Timeout("read timed out")] * pubchem.MAX_ATTEMPTS
    client, session, sleep = make_client(tmp_path, timeouts)
    cache_file = pubchem.parent_cache_file(client.cache_dir, 3033)

    result = client.fetch(pubchem.parent_url(3033), cache_file)

    assert result.outcome == pubchem.OUTCOME_FAILED
    assert len(session.calls) == pubchem.MAX_ATTEMPTS
    assert sleep.waits == [2.0, 4.0, 8.0]           # increasing waits
    assert not cache_file.exists()                   # a failure is not an answer
    assert pubchem.parse_parent_cids(result) is None
    assert pubchem.classify_parent_status(3033, None) == ("failed", None, None)


def test_503_is_retried_then_failed_and_not_cached(tmp_path):
    busy = [FakeResponse(503, {"Fault": {"Code": "PUGREST.ServerBusy"}})] * pubchem.MAX_ATTEMPTS
    client, session, _ = make_client(tmp_path, busy)
    cache_file = pubchem.parent_cache_file(client.cache_dir, 3033)

    result = client.fetch(pubchem.parent_url(3033), cache_file)

    assert result.outcome == pubchem.OUTCOME_FAILED
    assert "HTTP 503" in result.error
    assert len(session.calls) == pubchem.MAX_ATTEMPTS
    assert not cache_file.exists()


def test_failed_lookup_is_tried_again_on_the_next_run(tmp_path):
    client, _, _ = make_client(tmp_path, [requests.ConnectionError("offline")] * pubchem.MAX_ATTEMPTS)
    cache_file = pubchem.parent_cache_file(client.cache_dir, 3033)
    client.fetch(pubchem.parent_url(3033), cache_file)

    rerun_client, rerun_session, _ = make_client(tmp_path, [FakeResponse(200, parent_body(3033))])
    result = rerun_client.fetch(pubchem.parent_url(3033), cache_file)

    assert len(rerun_session.calls) == 1
    assert result.outcome == pubchem.OUTCOME_OK and cache_file.is_file()


def test_503_then_success_returns_the_answer(tmp_path):
    answers = [FakeResponse(503, None), FakeResponse(200, parent_body(3033))]
    client, session, sleep = make_client(tmp_path, answers)

    result = client.fetch(pubchem.parent_url(3033), pubchem.parent_cache_file(client.cache_dir, 3033))

    assert result.outcome == pubchem.OUTCOME_OK
    assert len(session.calls) == 2 and sleep.waits == [2.0]


def test_400_is_not_retried_and_not_cached(tmp_path):
    client, session, _ = make_client(tmp_path, [FakeResponse(400, {"Fault": {"Code": "PUGREST.BadRequest"}})])
    cache_file = pubchem.parent_cache_file(client.cache_dir, 3033)

    result = client.fetch(pubchem.parent_url(3033), cache_file)

    assert result.outcome == pubchem.OUTCOME_FAILED
    assert len(session.calls) == 1
    assert not cache_file.exists()


# ---------------------------------------------------------------------------
# Rate limit and throttling header
# ---------------------------------------------------------------------------


def test_rate_limit_waits_for_the_rest_of_the_gap(tmp_path):
    # The clock is read once for the first request, then twice for the second
    # (once to measure the gap, once to record the new start time).
    times = iter([10.00, 10.05, 10.05])
    client = pubchem.PubChemClient(
        tmp_path, session=FakeSession([]), sleep=SleepRecorder(), clock=lambda: next(times),
        min_seconds_between_requests=0.22,
    )
    client._wait_for_rate_limit()  # first request: no wait
    client._wait_for_rate_limit()  # 0.05 s later: must wait the other 0.17 s

    assert client.sleep.waits == [pytest.approx(0.17)]


def test_throttle_is_high():
    assert pubchem.throttle_is_high("Request Count status: Red (80%), Service status: Green (10%)")
    assert pubchem.throttle_is_high("Request Count status: Black (100%)")
    assert not pubchem.throttle_is_high("Request Count status: Green (0%), Service status: Yellow (60%)")
    assert not pubchem.throttle_is_high(None)


# ---------------------------------------------------------------------------
# Parsing and classification
# ---------------------------------------------------------------------------


def ok(body):
    """Wrap a body as a successful FetchResult."""
    return pubchem.FetchResult(pubchem.OUTCOME_OK, body, from_cache=False, error="")


def test_parse_parent_cids_zero_one_and_several():
    assert pubchem.parse_parent_cids(ok(parent_body())) == []
    assert pubchem.parse_parent_cids(ok({})) == []
    assert pubchem.parse_parent_cids(ok(parent_body(3033))) == [3033]
    assert pubchem.parse_parent_cids(ok(parent_body(962, 5234, 962))) == [962, 5234]


def test_classify_parent_status_every_case():
    assert pubchem.classify_parent_status(54678486, [54678486]) == ("self", 54678486, 1)
    assert pubchem.classify_parent_status(16204922, [54678486]) == ("found", 54678486, 1)
    assert pubchem.classify_parent_status(5460341, []) == ("none", None, 0)
    assert pubchem.classify_parent_status(24856, [962, 5234]) == ("multiple", None, 2)
    assert pubchem.classify_parent_status(1, None) == ("failed", None, None)


def test_connectivity_key():
    assert pubchem.connectivity_key("PJVWKTKQMONHTI-OAHLLOKOSA-N") == "PJVWKTKQMONHTI"
    assert pubchem.connectivity_key("PJVWKTKQMONHTI-UHFFFAOYSA-N") == "PJVWKTKQMONHTI"
    assert pubchem.connectivity_key("") == ""
    assert pubchem.connectivity_key(None) == ""
    assert pubchem.connectivity_key("TOOSHORT-X-N") == ""


def test_parse_properties_handles_missing_fields():
    body = {"PropertyTable": {"Properties": [
        {"CID": 54678486, "Title": "Warfarin", "InChIKey": "PJVWKTKQMONHTI-UHFFFAOYSA-N", "SMILES": "CCO"},
        {"CID": 999999999},
    ]}}
    parsed = pubchem.parse_properties(ok(body))
    assert parsed[54678486]["title"] == "Warfarin"
    assert parsed[999999999] == {"title": "", "inchikey": "", "smiles": ""}
    failed = pubchem.FetchResult(pubchem.OUTCOME_FAILED, None, False, "x")
    assert pubchem.parse_properties(failed) == {}


# ---------------------------------------------------------------------------
# URLs, cache names and batches
# ---------------------------------------------------------------------------


def test_urls():
    assert pubchem.parent_url(3033) == (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/3033/cids/JSON?cids_type=parent"
    )
    assert pubchem.properties_url([1, 2]) == (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/1,2/property/Title,InChIKey,SMILES/JSON"
    )


def test_properties_cache_file_is_stable_and_specific(tmp_path):
    same_a = pubchem.properties_cache_file(tmp_path, [1, 2, 3])
    same_b = pubchem.properties_cache_file(tmp_path, [1, 2, 3])
    different = pubchem.properties_cache_file(tmp_path, [1, 2, 4])
    assert same_a == same_b
    assert same_a != different
    assert same_a.name.startswith("cids_1-3_n3_")


def test_split_into_batches():
    assert pubchem.split_into_batches([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert pubchem.split_into_batches([], 2) == []


# ---------------------------------------------------------------------------
# Running lookups and building the table
# ---------------------------------------------------------------------------

WARFARIN_PROPERTIES = {
    54678486: {"title": "Warfarin", "inchikey": "PJVWKTKQMONHTI-UHFFFAOYSA-N", "smiles": "W"},
    16204922: {"title": "Warfarin Sodium", "inchikey": "KYITYFHKDODNCQ-UHFFFAOYSA-M", "smiles": "WNa"},
    54684598: {"title": "(R)-Warfarin", "inchikey": "PJVWKTKQMONHTI-OAHLLOKOSA-N", "smiles": "RW"},
    5460341: {"title": "Calcium", "inchikey": "OYPRJOBELJOOCE-UHFFFAOYSA-N", "smiles": "[Ca]"},
}


def test_build_parent_map_rows_and_connectivity_keys():
    parents_by_cid = {
        54678486: [54678486],   # self
        16204922: [54678486],   # salt -> found
        54684598: [54684598],   # isomer keeps its own parent
        5460341: [],            # none
    }
    table = pubchem.build_parent_map(list(parents_by_cid), parents_by_cid, WARFARIN_PROPERTIES)
    by_cid = table.set_index("cid")

    assert list(table.columns) == pubchem.OUTPUT_COLUMNS
    assert list(table["cid"]) == sorted(parents_by_cid)
    assert by_cid.at[16204922, "parent_status"] == "found"
    assert by_cid.at[16204922, "parent_cid"] == 54678486
    assert by_cid.at[16204922, "parent_title"] == "Warfarin"
    # The salt's key comes from its parent, so it matches warfarin's and (R)-warfarin's.
    assert by_cid.at[16204922, "connectivity_key"] == "PJVWKTKQMONHTI"
    assert by_cid.at[54684598, "connectivity_key"] == "PJVWKTKQMONHTI"
    # No parent: the key comes from the CID's own InChIKey; parent columns stay empty.
    assert by_cid.at[5460341, "parent_status"] == "none"
    assert pd.isna(by_cid.at[5460341, "parent_cid"])
    assert by_cid.at[5460341, "parent_title"] == ""
    assert by_cid.at[5460341, "connectivity_key"] == "OYPRJOBELJOOCE"
    assert str(table["parent_cid"].dtype) == "Int64"   # no 3033.0-style decimals


def test_pair_shares_parent():
    parents_by_cid = {54678486: [54678486], 16204922: [54678486], 54684598: [54684598], 5460341: []}
    table = pubchem.build_parent_map(list(parents_by_cid), parents_by_cid, WARFARIN_PROPERTIES)
    assert pubchem.pair_shares_parent(table, 54678486, 16204922)
    assert not pubchem.pair_shares_parent(table, 54678486, 54684598)
    assert not pubchem.pair_shares_parent(table, 54678486, 5460341)   # one has no parent
    assert not pubchem.pair_shares_parent(table, 54678486, 123)       # not in the table


def test_parent_cids_needing_properties():
    parents_by_cid = {63013: [33741], 3033: [3033], 1: [7, 8], 2: [], 3: None, 4: [33741]}
    assert pubchem.parent_cids_needing_properties(parents_by_cid, {63013, 3033}) == [33741]
    assert pubchem.parent_cids_needing_properties(parents_by_cid, {33741, 3033}) == []


def test_look_up_parents_and_properties_with_fake_pubchem(tmp_path):
    answers = [
        FakeResponse(200, parent_body(54678486)),      # 16204922 -> warfarin
        FakeResponse(404, NOT_FOUND_BODY),              # 5460341 -> none
        FakeResponse(200, {"PropertyTable": {"Properties": [
            {"CID": 5460341, "Title": "Calcium"}, {"CID": 16204922, "Title": "Warfarin Sodium"},
        ]}}),
    ]
    client, session, _ = make_client(tmp_path, answers)

    parents, errors = pubchem.look_up_parents(client, [16204922, 5460341])
    properties, failed = pubchem.look_up_properties(client, [5460341, 16204922])

    assert parents == {16204922: [54678486], 5460341: []}
    assert errors == {} and failed == []
    assert properties[16204922]["title"] == "Warfarin Sodium"
    assert client.request_count == 3


def test_read_unique_edge_cids(tmp_path):
    csv_path = tmp_path / "edges.csv"
    pd.DataFrame({
        "drug1_cid": [5, 3, 5],
        "drug2_cid": [3, 9, 1],
        "sentence": ["a", "b", "c"],   # extra column that must not be needed
    }).to_csv(csv_path, index=False)

    assert pubchem.read_unique_edge_cids(csv_path) == [1, 3, 5, 9]
    assert pubchem.read_unique_edge_cids(csv_path, expected_count=4) == [1, 3, 5, 9]
    with pytest.raises(ValueError, match="expected 1685"):
        pubchem.read_unique_edge_cids(csv_path, expected_count=1685)
