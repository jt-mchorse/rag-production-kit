# rag-production-kit
> Production-grade RAG reference: hybrid retrieval (BM25 + pgvector), cross-encoder reranking, citation enforcement, streaming, cost telemetry, eval suite.

![CI](https://github.com/jt-mchorse/rag-production-kit/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## What this is

The most common failure mode of a "we want to do RAG" project isn't the
LLM — it's the retrieval. Dense embeddings miss exact-string queries
(account IDs, product codes, error messages), and lexical search misses
paraphrases. `rag-production-kit` is the reference implementation of the
retrieval, reranking, and answer-grounding patterns you actually need
when you ship to production — wired against Postgres + pgvector so
there's one container to bring up, not a fleet.

**Hybrid retrieval** is the foundation: documents land in a single
`documents` table with two indexes — GIN over a `tsvector` for lexical
(BM25-style) and HNSW over a `vector` column for dense — and the
retriever runs both per query, fusing with [Reciprocal Rank Fusion]
(Cormack et al., SIGIR 2009). The fused result surfaces per-method ranks
alongside the score so you can see whether a chunk came in lexically,
densely, or both — invaluable when you're tuning a corpus.

**Cross-encoder reranking** sits on top, opt-in via
`Retriever.search(reranker=...)`. Two backends ship: a dep-free
`LexicalOverlapReranker` (so CI exercises the rerank flow without
external services) and a `CohereReranker` (production binding behind
the `[rerank-cohere]` extra and `COHERE_API_KEY`; every variable the code
reads is in [`.env.example`](.env.example)). Each result carries the reranker's
score and the new rank alongside the original `fused_score` and
per-method ranks; `rerank_delta_ndcg(before, after)` quantifies how
much the reranker actually moved things, for telemetry.

**Citation enforcement and weak-context refusal** are the answer
layer. A `Generator` takes retrieved chunks and produces either a
`GeneratedAnswer` (every claim sentence cites a retrieved chunk via
inline `[cite:<external_id>]` markers, validated structurally) or a
`Refusal` with a machine-readable `reason`. The refusal path fires
*before* the LLM is called when retrieval is weak (top score below
the caller's `threshold`) and *after* generation if the model's output
can't be reconciled with the retrieved chunks. Two generators ship,
mirroring the reranker pattern: a dep-free `TemplateGenerator` for
hermetic CI, and an `AnthropicGenerator` behind the `[rag-anthropic]`
extra.

A refusal's `detail` is prose that asserts an ordering — `top_score=…
below threshold=…` — while the gate that produced it compares at full
float precision. Rendering both sides at a fixed four places made that
sentence contradict itself at a near miss: a `top_score` of
`0.84999999` against a threshold of `0.85` published `top_score=0.8500
below threshold=0.8500`. Nothing in the suite could go red over it,
because the *verdict* was correct in every such case. `detail` now
widens only while the two render identically and always shows both
sides at the same precision (D-021); ordinary refusals are unchanged,
and `Refusal.top_score` / `.used_threshold` carried the full values
throughout.

"Every claim sentence" is carried by a sentence splitter, and the hard part
is abbreviations: a fragment ending in one is merged into the next so its
lone `[cite:...]` marker still counts, and an opening bracket, quote or
emphasis mark attached to the abbreviation (`(e.g. Redis)`, `"Dr. Smith"`,
`**Dr. Smith**`) changes nothing about how it is read (#459). When an
abbreviation *also* spells
something that naturally **ends** a claim, merging unconditionally lets an
uncited claim ride on the following sentence's marker — a false-accept, in
the layer whose whole job is catching ungrounded text. Eight refined subsets
now exist for exactly that: numeric references (`No. 5` vs "the answer is
no."), the unit/title collision (`5 ms.` vs `Ms. Chen`), times (`5 p.m.`),
enumerations (`etc.`), attributions (`et al.`), company suffixes
(`Acme Inc.`, #190), name suffixes (`John Smith Jr.`, #452), and titles,
whose lowercase spelling is an ordinary word (`Rev. Jackson` vs "the latest
rev.", #452). The geo initialisms (`in the U.S.`) and `Main St.`
have the same false-accept and are knowingly **not** closed: their
attributive sense takes a capitalized continuation (`U.S. Federal Reserve`,
`St. Peter`), so the discriminator that works for the others would trade one
false-accept for a frequent false-refusal of correctly-grounded answers.
That tradeoff was recorded in #191, which is closed with the current
behaviour pinned in a test, so the gap is a recorded fact rather than an
absence. A marker that directly follows one of these abbreviations belongs
to the claim in front of it, so `The outage started at 5 p.m. [cite:doc-1].`
is one cited sentence (#453); a new sentence after that marker still needs
its own.

**Streaming intermediate events** turn the pipeline into a typed event
stream. `StreamingPipeline.run(query, k)` is a sync generator that
yields a `StreamEvent` at every phase boundary (`retrieving` /
`retrieved` / `reranking` / `reranked` / `generating` / `token` /
`generated` / `done`, plus `error` if anything throws). `to_sse(event)`
serializes each one as a Server-Sent Events frame for a browser
frontend; the demo under `demo/streaming/` is a single-file stdlib HTTP
server that wires the whole thing up — zero web-framework deps. The
generator phase is a `TokenStream` protocol seam: any callable that
yields strings plugs in, so the same pipeline works with the #4
generator, an Anthropic SDK stream, or an offline stub for eval runs.

**Query rewriting and decomposition** is the pre-retrieval seam,
opt-in via `Retriever.search(rewriter=...)`. A `Rewriter` takes the raw
user query and returns 1..K sub-queries plus a short reasoning string;
when the rewriter returns ≥2 sub-queries, the retriever runs hybrid
search per sub-query and fuses the rankings with RRF across sub-queries
(the per-method ranks dict on each returned result then carries
`subquery_0`, `subquery_1`, … instead of `lexical` / `dense`). Two
backends ship — a dep-free `TemplateRewriter` that handles common
multi-hop patterns (`Compare X with Y`, `A. Then B.`, multi-question
conjunctions like `Who is X and where did Y work?`) for hermetic CI,
including straight or curly contractions such as `What's X and where's Y?`
while preserving the original wording of each sub-query,
and an `AnthropicRewriter` behind the existing `[rag-anthropic]` extra
that asks Claude to decompose the query and validates the JSON
response. The kwarg defaults to `None`, so every existing caller keeps
its exact single-query behavior.

**Cost telemetry** captures per-request token counts, USD cost, and
per-phase latency to a stdlib SQLite file. The `PriceTable` is
operator-supplied — **no default prices ship** (D-015), same posture
as the no-fabricated-benchmarks rule extended to pricing: querying a
model that isn't in the table raises `UnknownModelError` rather than
silently emitting `$0.00`. A dep-free local dashboard
(`scripts/telemetry_dashboard.py`, stdlib `http.server` + inline SVG)
renders the last 24 hours with p50 / p95 / p99 latency, total USD,
and the most recent 20 records — works air-gapped. `Aggregate.to_dict()`
and `TelemetryStore.dump_aggregate_json(path, since_ts=…)` (#50) emit
a JSON-stable observability shape — atomic-written so a log-tailer
or a CI artifact never reads a half-written file; byte-shape parity
with the cost-optimizer's dump surfaces so one log-parsing config
consumes both.

**Eval-harness integration** is wired through the sibling
[llm-eval-harness] repo (imported, not vendored — D-002). Three
suites run on every PR against the synthetic `rag-qa-v0.1` golden
set: faithfulness against the citation contract, recall@5 against the
in-memory corpus, and answer correctness as a deterministic token-overlap
proxy (the share of the expected answer's content tokens that appear in
the generated one; no LLM judge runs). CI's `eval`
job builds the composite PR comment with the per-suite mean-score
table the Benchmarks section quotes verbatim; baselines live under
`evals/baselines/` and the orchestrator is the deterministic
`python -m evals.run_eval` ([#7]).

**Next.js demo frontend** is a React 19 / Next.js 15 single-page app
under `demo/nextjs/` that speaks the *same* SSE protocol as the
single-file stdlib demo under `demo/streaming/` — inline citation
chips with hover-highlight and click-to-scroll, retrieval and rerank
panels mirroring the `StreamEvent` phase boundaries, hermetic against
in-repo fixtures so a fresh clone runs without Postgres, Anthropic, or
a Python backend ([#8]).

[Reciprocal Rank Fusion]: https://dl.acm.org/doi/10.1145/1571941.1572114
[#2]: https://github.com/jt-mchorse/rag-production-kit/issues/2
[#3]: https://github.com/jt-mchorse/rag-production-kit/issues/3
[#4]: https://github.com/jt-mchorse/rag-production-kit/issues/4
[#5]: https://github.com/jt-mchorse/rag-production-kit/issues/5
[#6]: https://github.com/jt-mchorse/rag-production-kit/issues/6
[#7]: https://github.com/jt-mchorse/rag-production-kit/issues/7
[#8]: https://github.com/jt-mchorse/rag-production-kit/issues/8
[llm-eval-harness]: https://github.com/jt-mchorse/llm-eval-harness

## Architecture

Eight runtime layers ship today: hybrid retrieval + RRF fusion (#1), opt-in cross-encoder reranking (#2), pre-retrieval query rewriting (#3), generator + citation enforcement + structured refusal (#4), typed SSE streaming pipeline (#5), cost telemetry with a 24-hour dashboard (#6), eval-harness integration with composite PR comments (#7), and a Next.js demo speaking the same SSE protocol as the Python demo (#8). Index and query paths, the full per-layer detail, and the design decisions behind each one (D-002…D-024) live in **[docs/architecture.md](docs/architecture.md)**.

## Quickstart

```bash
# 1. Bring up Postgres + pgvector
docker compose up -d --wait
# (--wait blocks until the pg_isready healthcheck passes; infra/postgres/init.sql
#  is mounted into /docker-entrypoint-initdb.d/ and runs on the first start)

# 2. Install the package
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

```python
from rag_kit import Document, HashEmbedder, Indexer, Retriever
from rag_kit.db import connect

embedder = HashEmbedder()  # swap for your real embedder
with connect() as conn:    # reads DATABASE_URL or falls back to the compose service
    indexer = Indexer(conn, embedder)
    indexer.add_documents([
        Document("doc-1", "Our refund policy gives Pro customers 14 days."),
        Document("doc-2", "If a subscriber wants their money back, the window is two weeks."),
        Document("doc-3", "Standard shipping ships within three business days."),
    ])

    retr = Retriever(conn, embedder)
    for r in retr.search("refund policy", k=3):
        print(f"{r.external_id:10}  fused={r.fused_score:.4f}  ranks={r.ranks}")
        print(f"  {r.text}")
```

### Generation with citations

```python
from rag_kit import GeneratedAnswer, Refusal, TemplateGenerator

# `retrieved` is the list returned by Retriever.search above.
gen = TemplateGenerator()
# The default threshold (0.02) is on the fused-score scale: without a reranker,
# reciprocal-rank fusion with k=60 tops out at 2/61 ~= 0.033, so a threshold at
# or above that refuses every answer (#237). That ceiling needs BOTH channels:
# a chunk only one channel found tops out at 1/61 ~= 0.016, below the default,
# and the lexical channel (`plainto_tsquery`) matches only a chunk holding every
# query term -- "refund window" matches none of the three above, so it refuses
# (#327). With a reranker, the reranker's own score is what gets compared.
out = gen.generate("when do refunds expire?", retrieved)
if isinstance(out, GeneratedAnswer):
    print(out.text)                           # "...[cite:doc-1]. ...[cite:doc-2]."
    for c in out.citations:
        print(f"  cite={c.external_id}: {c.text}")
else:                                         # isinstance(out, Refusal)
    print(f"REFUSED: {out.reason} ({out.detail})")
```

Swap to the production generator with `AnthropicGenerator()` (requires
`pip install -e '.[rag-anthropic]'` and `ANTHROPIC_API_KEY`). Citation
enforcement is also exposed standalone as `enforce_citations(text, retrieved)`
so alternative generators (or a downstream eval harness; see #7) can reuse it.

Run the test suite:

```bash
pytest -m "not pg"     # unit tests (embedder, fusion math, streaming) — no DB needed
DATABASE_URL=postgresql://rag:rag@localhost:5432/rag pytest -m pg   # integration
```

### Query rewriting / decomposition (issue #3)

Multi-hop questions (e.g., `Who founded Anthropic and where did they
work before?`) retrieve better when split into independent sub-queries.
Pass a `Rewriter` to `Retriever.search`; when it decomposes (≥2
sub-queries), the retriever runs hybrid search per sub-query and fuses
the rankings with RRF across sub-queries. When the rewriter chooses
not to decompose (1 sub-query), the call collapses back to the existing
single-shot path.

```python
from rag_kit import Retriever, TemplateRewriter

results = retr.search(
    "Who founded Anthropic and where did they work before?",
    k=5,
    rewriter=TemplateRewriter(),     # or AnthropicRewriter() in production
)
for r in results:
    # per-method ranks become per-sub-query ranks when the rewriter expanded
    print(r.external_id, r.ranks)    # e.g., {'subquery_0': 1, 'subquery_1': 2}
```

The `TemplateRewriter` is dep-free and deterministic — its decomposition
patterns are listed in [`rag_kit/rewriter.py`](rag_kit/rewriter.py). The
`AnthropicRewriter` asks Claude to return strict JSON
(`{"sub_queries": [...], "reasoning": "..."}`) and validates the
response; install with `pip install -e '.[rag-anthropic]'`.

### Streaming (issue #5)

Drop in your own retriever (or use `Retriever` against PG) and any
callable that yields tokens; everything else is the same:

```python
from rag_kit import LexicalOverlapReranker, StreamingPipeline, to_sse

pipe = StreamingPipeline(
    retriever,                                # anything with .search(query, k, *, reranker)
    reranker=LexicalOverlapReranker(),        # or CohereReranker, or None
    token_stream=my_token_callable,           # or None to skip generation
)

for event in pipe.run("how do I tune shared_buffers?", k=3):
    print(to_sse(event), end="")              # SSE wire format, or use event.type/payload directly
```

Try the included demo locally:

```bash
python -m demo.streaming.server   # in-memory corpus, no Postgres needed
open http://127.0.0.1:8765/
```

### Cost telemetry (issue #6)

Per-request capture of token counts, USD cost, and per-phase latency,
persisted to a stdlib SQLite file (`telemetry.db`) and visualized via a
dep-free local HTTP dashboard.

```python
from rag_kit import CostRecord, ModelPrice, PriceTable, TelemetryStore

# Prices are operator-supplied — nothing ships in the table (D-015).
prices = PriceTable({
    "claude-opus-4-7":   ModelPrice(prompt_per_million=15.0, completion_per_million=75.0),
    "claude-sonnet-4-6": ModelPrice(prompt_per_million=3.0,  completion_per_million=15.0),
})

with TelemetryStore("./telemetry.db") as store:
    rec = CostRecord.build(
        ts=None,                                   # default time.time()
        query="how do I tune shared_buffers?",
        model="claude-opus-4-7",
        retrieved_count=5,
        prompt_tokens=1200,
        completion_tokens=180,
        total_latency_ms=420.0,
        per_phase_ms={"retrieving": 50.0, "reranking": 30.0, "generating": 340.0},
        price_table=prices,
    )
    store.record(rec)                              # → row in cost_records
    # 24-hour window with p50 / p95 / p99 latency, totals, and counts:
    from rag_kit import aggregate_telemetry
    agg = aggregate_telemetry(store.last_24h())
    print(f"n={agg.n} total=${agg.total_usd} p95={agg.latency_p95_ms:.0f}ms")
```

`CostRecord` is computed from a `PriceTable`; calling `cost()` for a
model that isn't configured raises `UnknownModelError` rather than
silently emitting `$0.00` — same posture as the no-fabricated-
benchmarks rule (D-013) extended to prices (D-015).

`CostRecord.build` is the single write seam, and it validates every
float it stores — including `ts`, which is the key `since()` filters
and orders on and `last_24h()` is defined in terms of. A non-finite,
non-real or `bool` timestamp is rejected there rather than reaching
SQLite: before #184 an `inf` or an ISO-8601 string was accepted and
then sat in *every* 24-hour window forever, silently inflating the
dashboard's headline spend.

Launch the dashboard (single-page, inline-SVG chart, no external
assets) — works air-gapped:

```bash
python -m scripts.telemetry_dashboard --db ./telemetry.db --port 8766
# open http://127.0.0.1:8766/

# or seed deterministic synthetic records on a fresh DB:
python -m scripts.telemetry_dashboard --db ./telemetry.db --seed 60 --port 8766
```

Endpoints:

- `GET /` → HTML dashboard (24-hour window, 5 stat cards, latency chart,
  most recent 20 records).
- `GET /api/last_24h` → JSON snapshot of the same window for scripts /
  downstream tooling.

## Benchmarks / Results

The streaming pipeline carries **< 0.15 ms p95 overhead** end-to-end on
an in-memory corpus (1000 queries, M-series Mac, Python 3.14) — see
[`docs/benchmarks.md`](docs/benchmarks.md). Production end-to-end p50/p95
on Postgres is captured per-request by the cost-telemetry layer ([#6],
section above) — there is no fabricated headline number; the operator's
own SQLite store is the source of truth.

Three eval suites run on every PR against the synthetic `rag-qa-v0.1`
golden set (8 examples, 10-chunk in-memory corpus, dep-free
`TemplateGenerator`). Committed baselines (n=8, deterministic; correctness
was regenerated in #404, when the scorer stopped crediting tokens inside
`[cite:<id>]` markers and moved from 0.90 to 0.89):

| suite          | mean score | reproducer                          |
| -------------- | ---------: | ----------------------------------- |
| faithfulness   |       1.00 | `python -m evals.run_eval`          |
| recall_at_5    |       1.00 | `python -m evals.run_eval`          |
| correctness    |       0.89 | `python -m evals.run_eval`          |

There is no real-LLM eval path yet. `python -m evals.run_eval` always
runs the hermetic fixture above — the in-memory retriever and
`TemplateGenerator` — whatever `ANTHROPIC_API_KEY` or `DATABASE_URL` is
set to, so an `AnthropicGenerator` or real-pgvector eval number is
pending an implementation, not an operator run (#414). The fixture path
covers regressions in the deterministic pipeline and keeps the workflow
API-key-free.

**Reranker lift over fused-only** (issue #234, `scripts/bench_reranker.py`):
the dep-free `LexicalOverlapReranker` lifts recall@3 on the same multi-hop
fixture from 0.625 to 0.750 and recall@1 from 0.438 to 0.500, with no
regressions; the eval golden set is saturated at 1.000 and cannot show lift.
A lexical stand-in on synthetic data — see
[`docs/benchmarks.md`](docs/benchmarks.md#reranker-lift-234) — not a
cross-encoder number.

**Rewriter recall@k on a synthetic multi-hop fixture** (issue #3,
`scripts/bench_rewriter.py`, 18-chunk corpus, 8 multi-hop questions,
dep-free `TemplateRewriter` against the same in-memory token-overlap
retriever the eval suite uses). Real, reproducible numbers; not LLM-backed:

| k | mean recall (baseline) | mean recall (rewriter) | improvements / regressions |
|---|---:|---:|---:|
| 1 | 0.438 | 0.375 | 0 / 1 |
| 2 | 0.625 | 0.688 | 1 / 0 |
| 3 | 0.625 | 0.812 | 3 / 0 |
| 4 | 0.750 | 0.938 | 3 / 0 |
| 5 | 0.875 | 0.938 | 1 / 0 |

The gap is largest at k=3 and k=4 (+0.188 each), where the candidate
budget is tight relative to the two distinct facts each multi-hop query
needs; from k=6 both paths reach 1.000. At k=2–5 no query regresses. At
k=1 one does: `Where is Anthropic headquartered and who founded it?`
drops from 0.50 to 0.00. The rewriter splits it into `who founded it?`,
a sub-query with no antecedent, whose top hit is `founder-cohere`; that
ties `hq-anthropic` in the fusion and wins the id tie-break. The
template rewriter does not carry a subject into a pronoun-bearing
second conjunct (#379). To reproduce the table:
`python -m scripts.bench_rewriter --k 3 --output md`. The script benches
only `TemplateRewriter` on its built-in fixture; it takes no corpus and
has no `AnthropicRewriter` option, so an `AnthropicRewriter` number is
pending an implementation (#414).

## Demo

`demo/streaming/` — single-file stdlib server + HTML client that
renders the SSE stream live. 60-second video pending; the demo is
runnable today as documented above.

`demo/nextjs/` — Next.js 15 + React 19 frontend speaking the *same*
SSE protocol, with inline footnote citation chips and a retrieved-chunks
panel side-by-side with the streamed answer (#8). Hovering a `[N]`
chip highlights the matching chunk; clicking scrolls it into view.
Runs on `npm run dev` with no Postgres, no Anthropic key, no Python
backend — the corpus and answer streamer are deterministic in-process
fixtures so a fresh clone demonstrates the pattern offline. See
[`demo/nextjs/README.md`](demo/nextjs/README.md).

## Why these decisions

See [`MEMORY/core_decisions_human.md`](MEMORY/core_decisions_human.md).

## License

MIT
