import asyncio

import pandas as pd
import pytest

from smartops.data_server import DataStore, QueryError, build_server
from smartops.mcp_client import connect


@pytest.fixture(scope="module")
def store(settings):
    return DataStore(settings.tables_dir)


def test_filtered_count(store):
    r = store.query_table("incidents", filters=[{"column": "severity", "op": "==", "value": "SEV1"},
                                                {"column": "time_to_ack_min", "op": ">", "value": 5}],
                          aggregations=[{"column": "*", "func": "count"}])
    assert r["rows"] == [{"count": 4}]


def test_group_by_share(store):
    r = store.query_table("deployments", group_by=["team"], aggregations=[
        {"column": "outcome", "func": "share", "op": "in", "value": ["failed", "rolled_back"], "as": "failure_rate"}])
    rates = {row["team"]: row["failure_rate"] for row in r["rows"]}
    assert {t for t, v in rates.items() if v > 0.15} == {"platform", "discovery"}


def test_bad_input_is_rejected_not_executed(store):
    with pytest.raises(QueryError):
        store.query_table("incidents", filters=[{"column": "__class__", "op": "==", "value": 1}])
    with pytest.raises(QueryError):
        store.query_table("incidents", filters=[{"column": "severity", "op": "drop", "value": 1}])
    with pytest.raises(QueryError):
        store.query_table("users")


def test_queries_never_change_the_stored_tables(store, settings):
    before = pd.read_csv(settings.tables_dir / "incidents.csv")
    f = store.frame("incidents")
    f.loc[:, "severity"] = "HACKED"  # a caller mutating its copy...
    store.query_table("incidents", filters=[{"column": "severity", "op": "==", "value": "SEV1"}], limit=5)
    pd.testing.assert_frame_equal(store.frame("incidents"), before)  # ...does not touch the store


def test_row_limit_is_capped(store):
    assert store.query_table("deployments", limit=10_000)["returned_rows"] == 50


@pytest.mark.parametrize("transport", ["inprocess", "stdio"])
def test_mcp_tools_are_all_read_only(settings, transport):
    from dataclasses import replace

    async def go():
        async with connect(replace(settings, mcp_transport=transport)) as tb:
            names = {t.name for t in tb.tools}
            assert names == {"list_tables", "describe_table", "query_table"}
            assert tb.read_only()
            r = await tb.call("query_table", {"table": "deployments", "filters": [
                {"column": "outcome", "op": "==", "value": "rolled_back"}],
                "aggregations": [{"column": "*", "func": "count"}]})
            assert r["rows"] == [{"count": 18}]
            err = await tb.call("query_table", {"table": "nope"})
            assert "error" in err
            assert "table is required" in (await tb.call("query_table", {}))["error"]
            assert len((await tb.call("describe_table", {}))["tables"]) == 2

    asyncio.run(go())


def test_server_builds(settings):
    assert build_server(settings.tables_dir).name == "smartops-data"
