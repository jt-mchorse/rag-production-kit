"""The dense channel is `candidate_k` deep on an HNSW index scan too (#463).

An HNSW scan returns at most `hnsw.ef_search` rows whatever `LIMIT` asks for,
and pgvector's default is 40. Nothing set it, so once the corpus was large
enough for the planner to use `documents_embedding_hnsw_idx` the dense channel
stopped at 40 rows: `search(k=50)` returned 40 chunks and the rerank pool was
40 deep for every `k` from 11 up. The other `pg` tests index three to five
rows, which Postgres sorts without the index, so none of them could see it.

Three groups:

* **Depth** (`pg`): a corpus the planner uses the index for. Every dense
  statement the retriever sends is EXPLAINed on the same connection, under the
  settings it is about to run with, and has to be an index scan -- so a count
  that is right only because the planner fell back to a sort does not pass.
* **Scope** (`pg`): after `search()` the caller's connection reads the same
  `hnsw.ef_search` it read before, in autocommit, on an idle connection and
  inside a transaction the caller owns, with and without a value of the
  caller's own. Each of these also asserts the setting *was* raised while the
  dense statement ran, so none of them passes by nothing having happened.
* **Database-free**: the statements `_dense_scan_depth` sends, with a fake
  connection, so the job without Postgres sees the rule as well.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

import rag_kit.retriever as retriever_module
from rag_kit import Document, HashEmbedder, Indexer, Retriever
from rag_kit.db import connect, to_pgvector
from rag_kit.reranker import Candidate, ScoredCandidate
from rag_kit.rewriter import RewriteResult
from tests.conftest import INIT_SQL, _refuse_foreign_documents_table, _split_sql_statements

_HNSW_INDEX = "documents_embedding_hnsw_idx"

#: Rows in the corpus. The planner weighs an HNSW scan (whose estimated cost
#: grows with `hnsw.ef_search`) against sorting the whole table (whose cost
#: grows with the table), so the index is only chosen for a deep `LIMIT` once
#: the table is big enough. Measured on PostgreSQL 17.6 + pgvector 0.8.7 with
#: these documents after ANALYZE: `LIMIT 200` under `ef_search = 200` is a sort
#: at 2000 rows and an index scan from 3000. 4000 leaves room for a different
#: server version; if a planner still disagrees the EXPLAIN assertion says so.
_CORPUS_ROWS = 4000

#: About 540 characters a document, the size of a real chunk. A one-line
#: document makes the table so narrow that sorting 4000 rows beats the index.
_FILLER = " ".join(f"filler{j}" for j in range(60))

#: Matches no document lexically, so only the dense channel contributes and a
#: short dense channel shows in the result count.
_QUERY = "zebra"


def _documents() -> list[Document]:
    return [
        Document(f"doc-{i:05d}", f"alpha{i} beta{i % 97} gamma{i % 13} note {i} {_FILLER}")
        for i in range(_CORPUS_ROWS)
    ]


@pytest.fixture(scope="module")
def hnsw_corpus(_maybe_pg_conn) -> str:
    """Index the corpus once for the module and return the DSN.

    `pg_conn` resets the schema before every test; re-indexing 4000 rows each
    time would cost seconds per test. No test in this file writes to
    `documents`, and each opens its own connection, so one corpus serves all.
    """
    if _maybe_pg_conn is None:
        pytest.skip("DATABASE_URL not set or Postgres unreachable")
    conn = _maybe_pg_conn
    with conn.cursor() as cur:
        refusal = _refuse_foreign_documents_table(cur)
        if refusal:
            pytest.fail(refusal)
        cur.execute("DROP TABLE IF EXISTS documents CASCADE")
        for stmt in _split_sql_statements(INIT_SQL.read_text(encoding="utf-8")):
            cur.execute(stmt)
    conn.commit()
    assert Indexer(conn, HashEmbedder()).add_documents(_documents()) == _CORPUS_ROWS
    conn.commit()
    with conn.cursor() as cur:
        # Explicitly, so the plan does not depend on whether autovacuum has
        # analysed the table yet.
        cur.execute("ANALYZE documents")
    conn.commit()
    return os.environ["DATABASE_URL"]


@pytest.fixture
def conn(hnsw_corpus):
    """A fresh connection, as `rag_kit.db.connect()` hands one out."""
    connection = connect(hnsw_corpus)
    try:
        yield connection
    finally:
        connection.close()


def _show(connection: Any) -> str:
    """`SHOW hnsw.ef_search`, leaving the transaction state as it was."""
    idle = connection.info.transaction_status.name == "IDLE"
    with connection.cursor() as cur:
        # Loads pgvector on a connection that has not used it yet; until then
        # the setting does not exist and SHOW is an error.
        cur.execute("SELECT NULL::vector")
        cur.execute("SHOW hnsw.ef_search")
        (value,) = cur.fetchone()
    if idle and not connection.autocommit:
        connection.commit()
    return value


class _DenseStatement:
    def __init__(self, limit: int, plan: str, ef_search: str) -> None:
        self.limit = limit
        self.plan = plan
        self.ef_search = ef_search
        self.rows = -1

    @property
    def on_index(self) -> bool:
        return f"Index Scan using {_HNSW_INDEX}" in self.plan


class _SpyCursor:
    def __init__(self, spy: _Spy, real: Any) -> None:
        self._spy = spy
        self._real = real
        self._dense: _DenseStatement | None = None

    def __enter__(self) -> _SpyCursor:
        self._real.__enter__()
        return self

    def __exit__(self, *exc: object) -> Any:
        return self._real.__exit__(*exc)

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self._dense = None
        if "<=>" in sql:
            # EXPLAIN the statement itself, with its own parameters, on the
            # same connection inside the same scope: the plan the server is
            # about to use, under the settings in force right now.
            with self._spy.real.cursor() as cur:
                cur.execute("EXPLAIN " + sql, params)
                plan = "\n".join(row[0] for row in cur.fetchall())
                cur.execute("SHOW hnsw.ef_search")
                (ef_search,) = cur.fetchone()
            self._dense = _DenseStatement(params[2], plan, ef_search)
            self._spy.dense.append(self._dense)
            if self._spy.fail_dense:
                # A real server-side failure, so the transaction (or the
                # savepoint) really is aborted.
                self._real.execute("SELECT 1 / 0")
                return
        self._real.execute(sql, params)

    def fetchall(self) -> list[tuple[Any, ...]]:
        rows = self._real.fetchall()
        if self._dense is not None:
            self._dense.rows = len(rows)
        return rows


class _Spy:
    """A psycopg connection that records what the retriever does with it."""

    def __init__(self, real: Any, *, fail_dense: bool = False) -> None:
        self.real = real
        self.fail_dense = fail_dense
        self.dense: list[_DenseStatement] = []
        self.direct: list[tuple[str, tuple[Any, ...] | None]] = []

    def cursor(self) -> _SpyCursor:
        return _SpyCursor(self, self.real.cursor())

    def transaction(self) -> Any:
        return self.real.transaction()

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> Any:
        self.direct.append((sql, params))
        return self.real.execute(sql, params)

    @property
    def writes(self) -> list[tuple[str, tuple[Any, ...] | None]]:
        """The statements that change the setting (not the read of it)."""
        return [(sql, params) for sql, params in self.direct if "current_setting" not in sql]


def _assert_full_index_scans(spy: _Spy, *limits: int) -> None:
    assert [d.limit for d in spy.dense] == list(limits)
    for dense in spy.dense:
        assert dense.on_index, (
            f"the planner did not use {_HNSW_INDEX} for LIMIT {dense.limit} under "
            f"hnsw.ef_search = {dense.ef_search}, so this test proves nothing:\n{dense.plan}"
        )
        assert dense.rows == dense.limit, (
            f"dense channel returned {dense.rows} rows for LIMIT {dense.limit} "
            f"(hnsw.ef_search = {dense.ef_search})"
        )


# ----------------------------------------------------------------------
# Depth: counts on an index scan, for k on both sides of 40
# ----------------------------------------------------------------------


@pytest.mark.pg
@pytest.mark.parametrize("k", [10, 11, 20, 50])
def test_the_rerank_pool_is_4k_deep_on_an_index_scan(conn, k):
    """`k=10` asks for exactly the default 40 and always worked (a control);
    11, 20 and 50 came back 40 deep."""
    spy = _Spy(conn)
    pool = Retriever(spy, HashEmbedder()).rerank_pool(_QUERY, k)
    _assert_full_index_scans(spy, 4 * k)
    assert len(pool) == 4 * k
    assert len({r.external_id for r in pool}) == 4 * k
    assert sorted(r.ranks["dense"] for r in pool) == list(range(1, 4 * k + 1))


@pytest.mark.pg
@pytest.mark.parametrize("k", [40, 41, 50])
def test_search_returns_k_chunks_on_an_index_scan(conn, k):
    """41 and 50 got 40 chunks. `k=40` got its 40, but from a dense statement
    that asked for 160 rows and returned 40, which is what fails for it."""
    spy = _Spy(conn)
    results = Retriever(spy, HashEmbedder()).search(_QUERY, k)
    _assert_full_index_scans(spy, 4 * k)
    assert len(results) == k


@pytest.mark.pg
def test_a_query_that_also_matches_lexically_gets_the_same_dense_depth(conn):
    """The lexical rows used to hide the short count (the pool was 80 deep
    either way); the dense statement behind it still returned 40 rows."""
    spy = _Spy(conn)
    pool = Retriever(spy, HashEmbedder()).rerank_pool("filler7 note", 20)
    assert len(pool) == 80
    assert any("lexical" in r.ranks for r in pool)
    _assert_full_index_scans(spy, 80)


class _TwoSubQueries:
    def rewrite(self, query: str) -> RewriteResult:
        return RewriteResult(sub_queries=("zebra", "quagga"), reasoning="test")


class _RecordingReranker:
    def __init__(self) -> None:
        self.seen: list[int] = []

    def rerank(self, query: str, candidates: list[Candidate]) -> list[ScoredCandidate]:
        self.seen.append(len(candidates))
        return [
            ScoredCandidate(
                external_id=c.external_id,
                text=c.text,
                metadata=c.metadata,
                rerank_score=float(-i),
                rerank_rank=i + 1,
            )
            for i, c in enumerate(candidates)
        ]


@pytest.mark.pg
def test_the_multi_hop_path_reads_each_sub_query_to_its_full_depth(conn):
    """Multi-hop over-fetches twice (`4k` per sub-query, each read `16k`
    deep), so it crossed 40 at `k=3`. At `k=11` each sub-query's dense
    statement asks for 176 rows and got 40."""
    spy = _Spy(conn)
    reranker = _RecordingReranker()
    results = Retriever(spy, HashEmbedder()).search(
        "zebra and quagga", 11, rewriter=_TwoSubQueries(), reranker=reranker
    )
    _assert_full_index_scans(spy, 176, 176)
    assert reranker.seen == [44]
    assert len(results) == 11


# ----------------------------------------------------------------------
# Scope: the caller's connection reads what it read before
# ----------------------------------------------------------------------


@pytest.mark.pg
@pytest.mark.parametrize("own_value", [None, "60"])
@pytest.mark.parametrize("state", ["autocommit", "idle", "in_transaction"])
def test_search_leaves_the_callers_ef_search_as_it_found_it(conn, state, own_value):
    if state == "autocommit":
        conn.autocommit = True
    if own_value is not None:
        conn.execute(f"SET hnsw.ef_search = {own_value}")
        if state != "autocommit":
            conn.commit()
    if state == "in_transaction":
        conn.execute("SELECT 1")
        assert conn.info.transaction_status.name == "INTRANS"
    before = _show(conn)
    assert before == (own_value or "40")

    spy = _Spy(conn)
    assert len(Retriever(spy, HashEmbedder()).search(_QUERY, 50)) == 50

    # It was raised for the dense statement...
    assert [d.ef_search for d in spy.dense] == ["200"]
    # ...and is back, on the very next statement of the caller's.
    assert _show(conn) == before
    if state == "in_transaction":
        # A savepoint was released, not the caller's transaction ended.
        assert conn.info.transaction_status.name == "INTRANS"
        conn.commit()
        assert _show(conn) == before


@pytest.mark.pg
@pytest.mark.parametrize("end", ["commit", "rollback"])
def test_a_set_local_of_the_callers_survives_a_search_in_its_transaction(conn, end):
    conn.execute("SET LOCAL hnsw.ef_search = 60")
    spy = _Spy(conn)
    Retriever(spy, HashEmbedder()).search(_QUERY, 50)
    assert [d.ef_search for d in spy.dense] == ["200"]
    assert _show(conn) == "60"
    getattr(conn, end)()
    assert _show(conn) == "40"


@pytest.mark.pg
def test_a_session_set_made_inside_the_callers_transaction_survives_its_commit(conn):
    conn.execute("SET hnsw.ef_search = 60")
    spy = _Spy(conn)
    Retriever(spy, HashEmbedder()).search(_QUERY, 50)
    assert [d.ef_search for d in spy.dense] == ["200"]
    assert _show(conn) == "60"
    conn.commit()
    assert _show(conn) == "60"


@pytest.mark.pg
def test_a_deeper_value_of_the_callers_is_used_and_not_touched(conn):
    """Only ever raised: a caller asking for more recall keeps it."""
    conn.execute("SET hnsw.ef_search = 500")
    conn.commit()
    spy = _Spy(conn)
    assert len(Retriever(spy, HashEmbedder()).search(_QUERY, 50)) == 50
    assert [d.ef_search for d in spy.dense] == ["500"]
    assert [sql for sql, _ in spy.direct] == ["SELECT current_setting('hnsw.ef_search', true)"]
    assert _show(conn) == "500"


@pytest.mark.pg
@pytest.mark.parametrize("state", ["idle", "in_transaction"])
def test_a_failed_dense_statement_does_not_leave_the_raised_value_behind(conn, state):
    """The restore is skipped on an error; the scope's rollback undoes the
    `SET LOCAL`, and the caller sees the statement's own error."""
    import psycopg

    if state == "in_transaction":
        conn.execute("SELECT 1")
    spy = _Spy(conn, fail_dense=True)
    with pytest.raises(psycopg.errors.DivisionByZero):
        Retriever(spy, HashEmbedder()).search(_QUERY, 50)
    assert [d.ef_search for d in spy.dense] == ["200"]
    assert len(spy.writes) == 1  # raised, and no statement sent after the failure
    expected = "INTRANS" if state == "in_transaction" else "IDLE"
    assert conn.info.transaction_status.name == expected
    assert _show(conn) == "40"


@pytest.mark.pg
def test_a_candidate_k_above_1000_is_clamped_to_pgvectors_limit(conn):
    """pgvector refuses `hnsw.ef_search = 1200` ("outside the valid range"),
    so an unclamped value would fail every search with `k > 250`."""
    spy = _Spy(conn)
    pool = Retriever(spy, HashEmbedder()).rerank_pool(_QUERY, 300)
    assert [(d.limit, d.ef_search) for d in spy.dense] == [(1200, "1000")]
    # At this size the planner sorts the table for a LIMIT this deep, so all
    # 1200 come back; on an index scan it would be at most 1000 (documented).
    assert not spy.dense[0].on_index
    assert len(pool) == 1200
    assert _show(conn) == "40"


def _dense_count(connection: Any, limit: int) -> int:
    qvec = to_pgvector(HashEmbedder().embed(_QUERY))
    with connection.cursor() as cur:
        cur.execute(
            "SELECT external_id FROM documents ORDER BY embedding <=> %s::vector LIMIT %s",
            (qvec, limit),
        )
        return len(cur.fetchall())


@pytest.mark.pg
@pytest.mark.parametrize("found", [None, ""])
def test_a_connection_that_has_not_loaded_pgvector_gets_the_default_back(conn, found):
    """Before pgvector is loaded the setting does not exist: `current_setting`
    reads NULL, or `''` after a rolled-back `SET LOCAL` of the unknown name.
    `Retriever` never meets this (its lexical statement loads pgvector first),
    but the helper is given a connection, not a promise."""
    if found == "":
        conn.execute("SET LOCAL hnsw.ef_search = 300")
        conn.rollback()
    with conn.transaction():
        (value,) = conn.execute("SELECT current_setting('hnsw.ef_search', true)").fetchone()
        assert value == found
        with retriever_module._dense_scan_depth(conn, 80):
            assert _dense_count(conn, 80) == 80
            assert _show(conn) == "80"
        assert _show(conn) == "40"
    assert _show(conn) == "40"


# ----------------------------------------------------------------------
# Database-free: the statements the helper sends
# ----------------------------------------------------------------------

_READ = ("SELECT current_setting('hnsw.ef_search', true)", None)


def _set(value: str) -> tuple[str, tuple[str]]:
    return ("SELECT set_config('hnsw.ef_search', %s, true)", (value,))


class _Result:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self._row = row

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row


class _Scope:
    def __init__(self, log: list[Any]) -> None:
        self._log = log

    def __enter__(self) -> None:
        self._log.append("enter")

    def __exit__(self, *exc: object) -> None:
        self._log.append("exit")


class _SettingConn:
    """Offers `execute()` and `transaction()` like a psycopg connection and
    logs what it is sent."""

    def __init__(self, found: str | None) -> None:
        self._found = found
        self.log: list[Any] = []

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> _Result:
        self.log.append((sql, params))
        return _Result((self._found,) if "current_setting" in sql else ("ignored",))

    def transaction(self) -> _Scope:
        return _Scope(self.log)


@pytest.mark.parametrize(
    ("found", "candidate_k", "expected"),
    [
        pytest.param("40", 80, [_READ, _set("80"), "body", _set("40")], id="raised-then-put-back"),
        pytest.param("40", 41, [_READ, _set("41"), "body", _set("40")], id="one-above"),
        pytest.param("40", 40, [_READ, "body"], id="equal-is-enough"),
        pytest.param("40", 20, [_READ, "body"], id="never-lowered"),
        pytest.param("500", 200, [_READ, "body"], id="callers-deeper-value-kept"),
        pytest.param("40", 1000, [_READ, _set("1000"), "body", _set("40")], id="the-limit"),
        pytest.param("40", 1001, [_READ, _set("1000"), "body", _set("40")], id="clamped"),
        pytest.param("40", 4000, [_READ, _set("1000"), "body", _set("40")], id="clamped-far"),
        pytest.param("1000", 4000, [_READ, "body"], id="already-at-the-limit"),
        pytest.param(
            None,
            80,
            [_READ, _set("80"), "body", ("SET LOCAL hnsw.ef_search TO DEFAULT", None)],
            id="unknown-setting-goes-back-to-default",
        ),
        pytest.param(
            "",
            80,
            [_READ, _set("80"), "body", ("SET LOCAL hnsw.ef_search TO DEFAULT", None)],
            id="empty-placeholder-goes-back-to-default",
        ),
    ],
)
def test_the_statements_dense_scan_depth_sends(found, candidate_k, expected):
    conn = _SettingConn(found)
    with retriever_module._dense_scan_depth(conn, candidate_k):
        conn.log.append("body")
    assert conn.log == expected


def test_an_error_in_the_block_sends_no_restore():
    """The enclosing scope rolls back, which undoes the `SET LOCAL`; another
    statement on the failed transaction would raise over the real error."""
    conn = _SettingConn("40")
    with (
        pytest.raises(RuntimeError, match="dense failed"),
        retriever_module._dense_scan_depth(conn, 80),
    ):
        raise RuntimeError("dense failed")
    assert conn.log == [_READ, _set("80")]


class _NoScope:
    """`execute()` but no `transaction()`: a fake that is its own cursor, as
    `tests/test_lexical_unicode_normalization.py` has. `_read_scope` opened
    nothing for it, so a `SET LOCAL` would have no scope to end with."""

    def __init__(self) -> None:
        self.log: list[Any] = []

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.log.append((sql, params))


class _NoExecute:
    """`transaction()` but no `execute()`, as the fake in
    `tests/test_retriever_transaction_scope.py` is."""

    def __init__(self) -> None:
        self.log: list[Any] = []

    def transaction(self) -> _Scope:
        return _Scope(self.log)


class _CursorOnly:
    def __init__(self) -> None:
        self.log: list[Any] = []


@pytest.mark.parametrize("fake", [_CursorOnly, _NoScope, _NoExecute])
def test_a_connection_that_is_not_psycopg_shaped_is_sent_nothing(fake):
    """The duck-typed fakes across the suite raise on SQL they do not expect,
    or pin the exact statements a search sends; they have no index to tune."""
    conn = fake()
    with retriever_module._dense_scan_depth(conn, 80):
        pass
    assert conn.log == []


class _ChannelCursor:
    def __init__(self, log: list[Any]) -> None:
        self._log = log
        self._dense = False

    def __enter__(self) -> _ChannelCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self._dense = "<=>" in sql
        self._log.append("dense" if self._dense else "lexical")

    def fetchall(self) -> list[tuple[Any, ...]]:
        return [("doc-a", "alpha", {}, 0.0)] if self._dense else [("doc-a", "alpha", {})]


class _FullConn(_SettingConn):
    def cursor(self) -> _ChannelCursor:
        return _ChannelCursor(self.log)


def test_the_setting_is_read_after_the_lexical_statement_and_restored_inside_the_scope():
    """After the lexical statement, because that is what loads pgvector on a
    fresh connection; inside the scope, because `SET LOCAL` outside a
    transaction does nothing."""
    conn = _FullConn("40")
    results = Retriever(conn, HashEmbedder()).search("alpha", k=20)
    assert [r.external_id for r in results] == ["doc-a"]
    assert conn.log == ["enter", "lexical", _READ, _set("80"), "dense", _set("40"), "exit"]


def test_a_default_k_search_sends_one_read_and_no_set():
    """`k=5` asks for 20 rows, under the default 40: one extra round trip."""
    conn = _FullConn("40")
    Retriever(conn, HashEmbedder()).search("alpha")
    assert conn.log == ["enter", "lexical", _READ, "dense", "exit"]
