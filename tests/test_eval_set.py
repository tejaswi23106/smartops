"""The evaluation set's expected numbers must match the data."""

import pytest

from smartops.data_server import DataStore
from smartops.evaluation import has_fact, has_number, is_refusal, load_questions, score

QS = load_questions()


def test_question_ids_are_unique():
    assert len({q["id"] for q in QS}) == len(QS)


@pytest.mark.parametrize("q", [q for q in QS if "truth" in q and q.get("numbers")], ids=lambda q: q["id"])
def test_expected_numbers_come_from_the_data(q, settings):
    rows = DataStore(settings.tables_dir).query_table(**q["truth"])["rows"]
    values = [v for r in rows for v in r.values() if isinstance(v, (int, float))]
    for n in q["numbers"]:
        assert any(abs(v - n) < 0.051 for v in values), (q["id"], n, values)


def test_number_and_fact_matching():
    assert has_number("There were 1,024 incidents", 1024)
    assert has_number("platform's failure rate was 20%", 0.2)
    assert not has_number("SEV1 incidents: 14", 4)
    assert has_fact("It is reviewed monthly.", ["every month", "monthly"])
    assert is_refusal("I don't have enough information in the SOPs or the data to answer that.")


def test_score_flags_wrong_numbers_and_pages():
    q = next(q for q in QS if q["id"] == "b01")
    good = {"answer": "4 SEV1 incidents breached the 5-minute target [S1][D1].",
            "route": {"needs_docs": True, "needs_data": True},
            "citations": [{"type": "sop", "doc": "SOP-01", "page": 2}]}
    row = score(q, good)
    assert row["correct"] and row["route_ok"] and row["cited_right_page"]
    bad = dict(good, answer="7 SEV1 incidents breached it.", citations=[{"type": "sop", "doc": "SOP-02", "page": 1}])
    row = score(q, bad)
    assert not row["correct"] and not row["cited_right_page"]
