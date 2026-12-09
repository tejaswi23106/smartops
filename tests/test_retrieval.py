from smartops.retrieval import BM25, rrf, tokenize


def test_every_sop_page_is_chunked_with_its_page_number(chunks):
    assert len({c.doc for c in chunks}) == 5
    assert {(c.doc, c.page) for c in chunks} == {(f"SOP-0{d}", p) for d in range(1, 6) for p in (1, 2, 3)}
    ack = [c for c in chunks if "acknowledge a page within 5 minutes" in c.text]
    assert len(ack) == 1 and (ack[0].doc, ack[0].page) == ("SOP-01", 2)
    assert all(c.file.endswith(".pdf") for c in chunks)


def test_rrf_rewards_items_ranked_well_by_both():
    # item 2 is 2nd in both lists; item 0 is 1st in one list and absent from the other
    assert rrf([[0, 2, 1], [3, 2, 4]], k=60)[0] == 2


def test_bm25_prefers_exact_terms():
    docs = [tokenize("recovery point objective RPO 15 minutes"), tokenize("deployment window Tuesday")]
    s = BM25(docs).scores(tokenize("RPO"))
    assert s[0] > 0 and s[1] == 0


def test_hybrid_finds_keyword_pages(retriever):
    pages = [(h.chunk.doc, h.chunk.page) for h in retriever.search("RPO and RTO for Tier 1", mode="hybrid")]
    assert ("SOP-04", 1) in pages[:3]
    pages = [(h.chunk.doc, h.chunk.page) for h in retriever.search("rollback error rate", mode="bm25")]
    assert pages[0] == ("SOP-02", 3)


def test_multiple_queries_are_fused(retriever):
    hits = retriever.search(["change freeze dates", "restore drill frequency"], mode="bm25", k=5)
    pages = {(h.chunk.doc, h.chunk.page) for h in hits}
    assert ("SOP-02", 2) in pages and ("SOP-04", 3) in pages
