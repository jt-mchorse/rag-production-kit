# Session History (human-readable)

Chronological log of work sessions. Most recent first below the divider.

---

## 2026-05-14 — Issue #1: hybrid retrieval (BM25 + pgvector with RRF)
**Duration:** ~70 min · **Branch:** `session/2026-05-14-1430-issue-01`

- Stood up the `rag_kit` package with the hybrid retrieval path:
  `infra/postgres/init.sql` (documents table with auto-maintained
  `tsvector` GIN index and `vector(64)` HNSW index),
  `docker-compose.yml` for one-command pgvector bring-up, and the
  Python layer (`Embedder` protocol + `HashEmbedder`, `Indexer`,
  `Retriever`, `reciprocal_rank_fusion`).
- 21 tests: 16 hermetic unit tests for the embedder + RRF math, 5
  integration tests against a real Postgres marked `pytest.mark.pg`.
  CI runs the integration tests against a GitHub Actions service
  container (`pgvector/pgvector:pg16`); unit job stays green on every
  machine.
- README replaced with real "What this is" + Quickstart that runs on
  a fresh clone (`docker compose up` + the 8-line indexer/retriever
  snippet). Benchmarks section says Recall@5 is pending issue #7
  rather than carrying a fabricated number.
- Three decisions recorded: dep discipline (D-002), per-deployment
  vector dim (D-003), RRF as fusion strategy with k=60 default (D-004).

**Why this work, this session:** Issue #1 is the foundation every later
layer (#2 reranking, #4 citation enforcement, #5 streaming, #7 eval)
will build on. The repo had been at bare scaffolding since bootstrap.

**Open questions / blockers:** Recall@5 number is intentionally deferred
to #7 (eval-harness integration). Stated honestly in the README and
the benchmarks doc rather than fabricated.

**Next session:** Issue #2 (cross-encoder reranking) — sits cleanly on
top of the `Retriever.search` output shipped here.

## 2026-05-15 — Issue #2: Cross-encoder reranking layer
**Duration:** ~60 min · **Branch:** `session/2026-05-15-1437-issue-02`

- Shipped `rag_kit/reranker.py`: `Reranker` Protocol with one method (D-005), `Candidate` + `ScoredCandidate` dataclasses, `LexicalOverlapReranker` (dep-free fallback, D-006), `CohereReranker` (production binding behind the new `[rerank-cohere]` extra, lazy-imported), and `rerank_delta_ndcg()` telemetry helper.
- Wired `Retriever.search(query, k, reranker=...)` as opt-in (D-007) so existing callers keep their hybrid-only behavior. When a reranker is passed, the retriever over-fetches by the candidate multiplier so the reranker has more candidates than `k` to choose from. `RetrievalResult` gained two optional fields (`rerank_score`, `rerank_rank`) populated only when a reranker was used.
- 18 new hermetic tests (8 LexicalOverlap + 3 Cohere stub + 6 nDCG telemetry + 1 protocol conformance) plus 2 new pg integration tests (`test_retriever_with_reranker_populates_rerank_fields`, `test_retriever_without_reranker_leaves_rerank_fields_none`). All passing locally.
- Updated `docs/architecture.md` and README to reflect the reranking layer; benchmarks honestly stay marked pending issue #7.

**Why this work, this session:** Reranking is the highest-leverage retrieval-quality lever after hybrid fusion, and the Protocol shape is the same single-method seam already adopted in `eval-harness` (Backend) and earlier in this repo (Embedder) — locking it now keeps the portfolio consistent.

**Open questions / blockers:** Acceptance criterion 3 ("Bench: recall@5 with/without reranker recorded") deferred to issue #7 (eval-harness integration) since the no-fabricated-benchmarks rule precludes guessing. Live `CohereReranker` calibration requires `COHERE_API_KEY` + budget the operator runs.

**Next session:** Issue #4 (citation enforcement and weak-context refusal) is the natural next step now that we have reranked candidates; it's the layer that turns "the right chunks" into "an answer that's grounded in them."

## 2026-05-15 — Issue #4: Citation enforcement and weak-context refusal
**Duration:** ~60 min · **Branch:** `session/2026-05-15-1915-issue-4`

- Shipped `rag_kit/generator.py`: `Generator` Protocol with one method (D-008), `Citation` / `GeneratedAnswer` / `Refusal` dataclasses, `TemplateGenerator` (dep-free, deterministic, hermetic-CI rationale matches D-006's `LexicalOverlapReranker`), and `AnthropicGenerator` (production binding behind the new `[rag-anthropic]` extra, lazy-imported with both real-SDK and dict-shaped content-block handling so unit tests can use simple fakes).
- Two distinct refusal paths (D-009): the `threshold` check fires *before* the LLM is called when retrieval is weak (`top_score < threshold`, using `rerank_score` if present else `fused_score`) and the citation-enforcement check fires *after* generation if the model's output cannot be reconciled with the retrieved chunks. Both return `Refusal` with a machine-readable `reason` (`insufficient_context` / `unparseable_output`).
- `enforce_citations(text, retrieved)` is exposed as a free function so alternative generators (or the downstream eval harness in #7) can reuse it. It splits text on sentence-terminal punctuation and rejects sentences without `[cite:...]` markers as well as dangling references to ids not in `retrieved`.
- 18 new hermetic tests (`test_generator.py`) covering: sentence split edge cases, citation enforcement happy path + missing marker + dangling id + empty text + dedup, `TemplateGenerator` happy path + threshold refusal + empty refusal + rerank-score preference + `max_chunks` limit + invalid constructor, `AnthropicGenerator` validated response + pre-LLM threshold refusal + citation-error to refusal + explicit REFUSE marker + dict-shaped content blocks.
- Updated `rag_kit/__init__.py` exports and the public-surface docstring; added a "Generation with citations" subsection to the README quickstart and a paragraph in "What this is" explaining the two-refusal-path design.
- 51/51 hermetic tests pass; 7 pg-integration tests skipped as before (no DATABASE_URL).

**Why this work, this session:** Reranked candidates without a generator with citation enforcement is half the story — production RAG either grounds every claim or refuses. The Protocol + extras shape matches the patterns this repo already uses for Embedder (D-002) and Reranker (D-005), so adoption cost is zero.

**Open questions / blockers:** Acceptance criterion 3 ("faithfulness measured via `llm-eval-harness` in CI") deferred to issue #7. The recorded D-008 contract (Generator Protocol with `[rag-anthropic]` extra) is the seam the eval harness will score against. Real Anthropic-API calibration requires `ANTHROPIC_API_KEY` + budget the operator runs.

**Next session:** Either issue #5 (streaming intermediate events — depends on a working generator, which now exists) or issue #6 (cost telemetry — also depends on the generator). Issue #4 stays open with the eval-harness checkbox pending #7.

## 2026-05-16 — Issue #5: Streaming intermediate events (SSE)
**Duration:** ~75 min · **Branch:** `session/2026-05-16-0309-issue-5`

- Shipped `rag_kit/streaming.py`: `StreamEvent` dataclass with a typed `EventType` literal, `StreamingPipeline` (sync generator wrapping retriever + optional reranker + optional `TokenStream`), `to_sse()` SSE wire-formatter, and `PhaseTimings` with dep-free linear-interp percentiles for benchmarking. Errors anywhere become a final `error` event rather than raising out, so an SSE consumer always sees a clean terminal frame.
- 23 hermetic tests covering event ordering across every combination of optional phases, the SSE wire format (event line + JSON data + Unicode roundtrip + unjsonifiable fallback), the error path on both retrieval and rerank failures, input validation, and `PhaseTimings` percentile math (NIST type-7 known values, empty-handling, edge-clamping). Full suite: 56 hermetic pass, 7 pg-integration skipped as before.
- `demo/streaming/` runs the whole thing without Postgres: `server.py` (stdlib `http.server`, no FastAPI) plus `index.html` + `app.js` (vanilla JS consuming the SSE stream via `fetch` + `TextDecoder` + frame parser, rendering each phase as a card with elapsed-ms badges). Smoke-tested locally — frames arrive as expected.
- `scripts/bench_streaming.py` drives N synthetic queries through the pipeline against an in-memory corpus and prints a p50/p95 table per phase. Real measured numbers (n=1000, M-series Mac, Python 3.14.0): retrieving p95 = 0.07 ms, reranking p95 = 0.05 ms, generating p95 = 0.01 ms, total p95 = 0.14 ms, ~8.5 k q/s. Written into `docs/benchmarks.md` with the date and host so they're reproducible and not fabricated.
- README "What this is" expands to cover the streaming layer; new Quickstart subsection shows the 6-line streaming snippet and how to run the demo. `docs/architecture.md` mermaid updated: `#5` moves to shipped, with a dedicated streaming-layer subsection below the diagram.
- Two decisions: D-010 (sync generator, not asyncio — retriever and reranker are sync; coloring `async` would force a propagation tax for no concurrency win at the pipeline layer) and D-011 (demo server is stdlib `http.server`, not FastAPI — keeps the base install dep-free per D-002).

**Why this work, this session:** Streaming was the next unblocked priority:high issue, independent of the issue-#4 generator work (the `TokenStream` Protocol is the seam where that generator plugs in). Also unblocks the 60-second demo deliverable, which previously cited #5 as the gating dep.

**Open questions / blockers:** None — the pipeline ships behind a Protocol seam, so the #4 generator drops in without code changes here. Production end-to-end p50/p95 (against real PG + an LLM SDK) is tracked under #6, not duplicated here.

**Next session:** Either jump to a different repo per the night-session multi-issue loop — likely `agent-orchestration-platform` (tied for most priority:high open) or `vector-search-at-scale` (in-flight draft PR #7).

## 2026-05-16 — Issue #4: Resume PR #11 (rebase + ready)
**Duration:** ~35 min · **Branch:** `session/2026-05-15-1915-issue-4` (force-pushed)

- Rebased PR #11 onto current `main` (the streaming work #5 had landed in between). 3 commits replayed; 6 files conflicted and were resolved cleanly: `README.md` "What this is" now describes #1 + #2 + #4 + #5 together; `rag_kit/__init__.py` exports both the Generator (#4) and Streaming (#5) public surfaces; MEMORY files interleave D-008/D-009 (this PR) and D-010/D-011 (already on main) in chronological order with the placeholder "reserved-for-#11" comment removed.
- Local hermetic suite 74/74 pass, ruff lint and format clean. PR #11 CI is green on the rebased head across lint + unit (3.11/3.12) + integration-pg + memory-check (`mergeState: CLEAN`).
- Edited issue #4 body to move acceptance criterion 3 ("Faithfulness measured via llm-eval-harness in CI") into issue #7, where the cross-repo eval-harness wiring actually lives — the Generator Protocol + `enforce_citations()` contract shipped here is the seam #7 will score against.
- Marked PR #11 ready for review. The next scheduled session can squash-merge per D-004.

**Why this work, this session:** PR #11 was stuck `CONFLICTING` against `main` after the streaming PR landed, blocking both the generator from shipping and the eval-harness integration in #7 (which builds on the Generator). 30 minutes of conflict resolution unblocks two issues.

**Open questions / blockers:** None. PR #11 is ready for review. Issue #4 is 100% complete; issue #7 picks up the eval-harness wiring next.

**Next session:** Issue #7 in this repo (eval-harness integration) — sits cleanly on top of the now-ready Generator Protocol.

## 2026-05-16 — Issue #7: Eval harness integration (faithfulness, recall@k, correctness)
**Duration:** ~30 min · **Branch:** `session/2026-05-16-1517-issue-7`

- Wired `llm-eval-harness` into this repo via a new `[eval]` extra (pinned to commit `2398cc3`) and a fresh `.github/workflows/eval.yml` that runs on every PR. The workflow installs the extra, regenerates current eval fixtures via `python -m evals.run_eval`, diffs each suite against its committed baseline, and posts a single composite sticky PR comment with all three deltas (D-012).
- Three suites land. `faithfulness` reuses `enforce_citations` from #4: per-row 1.0 iff the generator produced a valid `GeneratedAnswer`, 0.0 on `Refusal` or citation failure. `recall_at_5` scores fraction of `provenance.gold_chunk_ids` present in the top-5 retrieved external_ids. `correctness` is deterministic content-token overlap with the expected output as a judge-rubric proxy (the real LLM-judge path is operator-triggered with `ANTHROPIC_API_KEY`).
- Hermetic by design. An in-memory token-overlap retriever stands in for pgvector so the workflow runs with zero external services. Mirrors the fixture pattern in `llm-eval-harness`'s own `eval.yml` — committed baselines, regenerated current, diff-and-comment. First baselines from this session: faithfulness 1.0, recall@5 1.0, correctness 0.90 against the 8-row synthetic `rag-qa-v0.1` dataset.
- Corpus chunks intentionally single-sentence (D-013) so `TemplateGenerator`'s one-cite-per-sentence shape satisfies `enforce_citations` without an LLM. The real-LLM eval path (operator-triggered) will switch to `AnthropicGenerator` against arbitrary-shape chunks.
- 13 new hermetic tests in `tests/test_eval_run.py` exercise the tokenizer, in-memory retriever, three per-suite scorers, JSON write/read, sticky-comment poster (create + patch + dry-run via fake `urlopen`), and a roundtrip over the committed baselines.
- README "Benchmarks / Results" section replaces the "pending issue #7" placeholder with real measured baseline numbers and the reproducer command.

**Why this work, this session:** Issue #7 was the third acceptance box on issue #4 (refactored into its own issue per the prior session) and the eval-harness gateway every other repo in the portfolio is supposed to import. Closing it ships the cross-repo wiring that proves the harness is real — both for this repo and for `llm-cost-optimizer` / `agent-orchestration-platform` (which copy this pattern).

**Open questions / blockers:** Real Anthropic-API runs require `ANTHROPIC_API_KEY` + budget the operator allocates; the workflow design supports a future `RAG_EVAL_BACKEND=anthropic` switch but doesn't wire it now to avoid an accidentally-billed CI run. The judge calibration data is committed but unused until the operator runs `eval-harness judge calibrate` against the same API key.

**Next session:** Either #3 (query rewriting / decomposition) or #6 (cost telemetry) in this repo — both build on the now-shipped Generator + eval suite.

## 2026-05-16 — Issue #3: Query rewriting / decomposition
**Duration:** ~60 min · **Branch:** `session/2026-05-16-1905-issue-3`

- Shipped a `Rewriter` Protocol (single `rewrite(query) -> RewriteResult`) plus two backends, mirroring D-005 / D-008. `TemplateRewriter` is dep-free and deterministic: rule-based decomposition over `Compare X with Y`, `A. Then B.`, and multi-question `and` splits (only fires when both halves look like questions, so "wine and cheese pairings" doesn't fragment). `AnthropicRewriter` lazy-imports the SDK via the existing `[rag-anthropic]` extra and validates strict JSON `{"sub_queries": [...], "reasoning": "..."}` — malformed output raises rather than silently passing through.
- Wired into `Retriever.search(query, k, *, rewriter=None)`. The kwarg defaults to `None` so existing callers are unchanged (parallel to D-007). When the rewriter expands to ≥2 sub-queries, hybrid search runs once per sub-query and the resulting rankings are fused with RRF across sub-queries; the per-method `ranks` dict on each `RetrievalResult` then carries `subquery_0`, `subquery_1`, … keys instead of `lexical` / `dense`. The reranker, when combined with the rewriter, scores against the *original* user query — the merged intent is the contract, not any one sub-query. The pre-D-014 single-query hybrid path is factored into `_hybrid_search` and called once per sub-query.
- Bench measured, real, reproducible: `scripts/bench_rewriter.py` over an 18-chunk synthetic multi-hop fixture (8 questions, each gold set is two facts from distinct topic groups). Mean recall@3 jumps from 0.625 baseline to 0.812 with `TemplateRewriter` (three improvements, zero regressions); recall@5 from 0.875 to 0.938 (one improvement, zero regressions). The gap is largest at k=3 where the candidate budget is tight relative to the two distinct facts each multi-hop query needs. Numbers published in the README under "Benchmarks / Results". `AnthropicRewriter` numbers are intentionally pending an operator-triggered API-key run.
- 29 new hermetic tests (16 rewriter unit, 13 retriever-integration via a fake psycopg connection). Full suite 116/116 hermetic + 7 pg-integration skipped. Ruff clean.

**Why this work, this session:** #3 was one of two unblocked priority:med issues after the eval-harness integration shipped (#7). Picked it over #6 (cost telemetry) because the Protocol pattern was already a load-bearing seam in three other layers (embedder, reranker, generator) — closing #3 with the same pattern keeps the public surface consistent and matches D-005/D-008 cleanly, where #6 would have introduced a new abstraction (telemetry sink) that has no established sibling.

**Open questions / blockers:** None. PR will go up for review per D-004; the next scheduled session can squash-merge.

**Next session:** Loop to a different portfolio repo per the multi-issue session prompt. Remaining work in this repo: #6 (cost telemetry), #8 (Next.js demo frontend).

## 2026-05-16 — Issue #6: Cost telemetry per request
**Duration:** ~50 min · **Branch:** `session/2026-05-16-1928-issue-6`

- Shipped `rag_kit/telemetry.py`: `CostRecord` per-request blob (timestamp UTC, query, model, retrieved_count, prompt/completion tokens, prompt/completion/total USD, total latency ms, per-phase ms dict); `PriceTable` operator-supplied model→price map; `TelemetryStore` thin stdlib `sqlite3` wrapper (single table, single index on ts) with `record/since/last_24h` and a context-manager; `aggregate` returning `Aggregate(n, totals, p50/p95/p99 latency)` using the same NIST type-7 linear-interp percentile math as `streaming.PhaseTimings`. No new runtime deps — D-002 preserved.
- D-015 recorded: `PriceTable` ships zero defaults; calling `cost()` for an unknown model raises `UnknownModelError` instead of silently emitting `$0.00`. Same posture as D-013's no-fabricated-corpus rule extended to no-fabricated-prices. Public list prices drift, and a silent zero would be a load-bearing bug in any dashboard built on top.
- `scripts/telemetry_dashboard.py`: single-page stdlib `http.server` + `ThreadingHTTPServer` dashboard reading the last 24h from the SQLite store. Renders an inline SVG line chart of per-request latency over time plus four stat cards (n requests, total USD, p50/p95 latency) and the 20 most recent rows. Works air-gapped — no Chart.js, no external CDN. `--seed N` flag fills a fresh DB with deterministic synthetic records (labeled `synthetic-N` in the query field) so the chart can be exercised before any real requests flow through. Two endpoints: `GET /` (HTML), `GET /api/last_24h` (JSON snapshot).
- 21 new hermetic tests in `tests/test_telemetry.py`: PriceTable math + missing-model + no-defaults + override semantics, CostRecord composition + monkey-patched-now + propagated UnknownModelError + negative-latency rejection, TelemetryStore roundtrip + since() filtering + chronological ordering + last_24h(now=...) windowing + context-manager, percentile NIST type-7 known values + edge cases + out-of-range rejection, aggregate empty + totals + percentile, and an interop test asserting `telemetry.percentile` and `streaming.PhaseTimings.percentile` return the same number on identical input. Full suite 108/108 hermetic + 7 pg-integration skipped. Ruff clean.
- README "Cost telemetry (#6)" section with the schema, the operator-supplied-prices pattern, and the dashboard commands. "What this is" gains a paragraph describing the layer plus the D-015 posture. The old "tracked under #6" pointer in "Benchmarks / Results" is replaced with the actual mechanism.

**Why this work, this session:** #6 was the second of two unblocked priority:med issues in this repo (after #3 query rewriting, shipped earlier in this same session in a separate branch). Cost telemetry was the v0.1 quality-bar item missing from "real numbers in the README" — without it the repo would have shipped without a way to *get* the production-end-to-end p50/p95 numbers the README was supposed to surface. The operator-supplied-prices posture (D-015) is the same shape as D-013's no-fabricated-corpus rule, so adopting it cost nothing new.

**Open questions / blockers:** None. PR will go up for review per D-004; the next scheduled session can squash-merge.

**Next session:** Loop to a different portfolio repo per the multi-issue session prompt — only #8 (Next.js demo frontend) remains in this repo and it's a bigger build. Alternatively, target `llm-cost-optimizer` or `embedding-model-shootout` next.

## 2026-05-18 — Issue #8: Next.js demo frontend with inline citations
**Duration:** ~55 min · **Branch:** `session/2026-05-18-issue-08` · **PR:** #16

- Shipped `demo/nextjs/`: a minimal Next.js 15 + React 19 App Router app that demonstrates the streaming-with-citations pattern. Stands alongside the existing `demo/streaming/` Python demo — same wire format (D-016), different layer. Self-contained: deterministic in-repo fixtures so a fresh clone runs `npm run dev` with no Postgres, no Anthropic key, no Python backend.
- The page layout: query box, pipeline phase pills (idle → active → done as SSE events arrive), streamed answer on the left with inline `[N]` citation chips, retrieved-chunks panel on the right. Hovering a chip highlights the matching chunk; clicking smooth-scrolls + flashes the highlight. The route handler emits the *same* events as the Python demo (retrieving / retrieved / reranking / reranked / generating / token / generated / done) so the protocol is the load-bearing artifact, not the UI framework.
- 13 hermetic tests: 6 on the corpus + streamer (retrieve determinism, zero-overlap fallback, citation 1..N invariant, reassembly), 7 on the route's SSE protocol shape. `?delay=0` strips per-token sleep so the suite runs in <300 ms. Production build is clean (`/` static 2.05 kB, `/api/stream` dynamic).
- D-016 records the "re-emit the same protocol, don't invent a new one" decision. Same posture as the existing D-005.

**Why this work, this session:** Last remaining med-priority issue across the portfolio and the largest scope (90-min estimate). Fits the night session's room for a bigger swing after six smaller shipped issues.

**Open questions / blockers:** As with the other Next-shaped PRs this night, the in-browser walkthrough wasn't performed on this branch — protocol contract + production build + unit tests cover the wiring, but the chip hover/scroll feel needs a human reviewer's eye. PR body is honest about this.

**Next session:** Loop continues against the low-priority backlog or wrap. With 7+ issues shipped tonight, wrap is the more honest call — the remaining low-priority items are 15-30 min ad-hoc work that doesn't move the build sequence.

## 2026-05-18 — Issue #17: Architecture doc covers all 8 shipped layers
**Duration:** ~25 min · **Branch:** `session/2026-05-18-1527-issue-17` · **PR:** [#18](https://github.com/jt-mchorse/rag-production-kit/pull/18) (ready)

- Rewrote `docs/architecture.md` from "one layer shipped" to "eight layers shipped": one top-of-doc integrated mermaid showing the offline index path (corpus → embedder → pgvector) and the online query path (query → rewriter → lex+dense → RRF → reranker → generator + citations → streaming + telemetry → SSE / Next.js demo), plus one per-layer section for #1 through #8.
- Each layer section has a prose statement of what it does, a mermaid of its data flow, the relevant D-NNN references (D-002 through D-016), and a "composes with" line linking it to neighbours. Mermaid labels containing parens are fully double-quoted — same lint applied to the cost-optimizer architecture doc last session.
- README Architecture section dropped its ASCII block for a one-paragraph summary that points at the rewritten doc. Bottom-of-doc "## Pending" section removed — every runtime layer in §2 has shipped.

**Why this work, this session:** Every original `priority:high` issue is closed; the recently shipped Next.js demo (#8) brings the repo to feature-complete per its §2 spec. The architecture diagram was the most visible remaining §1 quality-bar gap — there was a diagram, but it labeled #4 as pending and listed every layer after #2 in a stale "Pending" section. Filling that gap is the cleanest move toward v0.1.

**Open questions / blockers:** None — PR is ready for review.

**Next session:** Continue the multi-issue loop; next zero-open-issue repo in build sequence is embedding-model-shootout (per §8) but it has an in-flight PR with a lint blocker (PR #9) — either fix that or proceed to chunking-strategies-lab.

## 2026-05-18 — Issue #19: snapshot test for README rewriter recall@k table
**Duration:** ~20 min · **Branch:** `session/2026-05-18-1931-issue-19`

- Added `tests/test_rewriter_bench_snapshot.py` (4 tests). Parametrized over k ∈ {2, 3, 5}, each one locates the README's "Rewriter recall@k" table by its header signature, parses the row, and asserts every numeric cell matches what `scripts.bench_rewriter._run(k)` + `_summary(...)` produce. The row-count test guards against silently dropping or adding a k-row.
- The README has hard-coded recall numbers (`0.625`, `0.688`, `0.812`, `0.938`) for the synthetic multi-hop fixture. The bench is deterministic — `TemplateRewriter` dep-free, fixed in-process corpus + questions, the in-memory token-overlap retriever — but no test enforced that the README rows matched the live script output until now.
- Failure messages on every assertion name the per-k regen command and a `git diff README.md` hint.
- Verified the failure path by tampering one cell (k=3 rewriter mean `0.812` → `0.999`); the test fired with the regen hint visible.

**Why this work, this session:** Third snapshot test landed today across the portfolio (cost-optimizer for `docs/savings.{json,md}` + table, prompt-regression-suite for `docs/regression_demo.html`, now rag-kit for the README rewriter table). The handoff §10 commits the portfolio to "no fabricated benchmarks"; snapshot tests are the structural enforcement mechanism wherever a doc cites a measured number.

**Open questions / blockers:** None — PR ready for review.

**Next session:** The streaming-overhead p95 numbers in `docs/benchmarks.md` are wall-clock dependent and intentionally out of scope; a separate file should track real-LLM eval-suite numbers (faithfulness/recall_at_5/correctness) once they have a similar snapshot gap worth closing.

## 2026-05-19 — Issue #21: snapshot test for README eval mean-score table
**Duration:** ~25 min · **Branch:** `session/2026-05-19-1509-issue-21`

- Added `tests/test_eval_bench_snapshot.py` (4 tests). Parses the README's "First baseline" `| suite | mean score | reproducer |` table by header signature, then parametrized over `(faithfulness, recall_at_5, correctness)`: each test asserts the README's mean cell matches what `evals.run_eval.run_all_suites()` produces today, within `abs=5e-3` (two-decimal half-round). The row-count guard asserts the suite set is exactly the orchestrator's `SUITES`, so silent additions / drops fail loudly.
- A module-scoped fixture caches one `run_all_suites()` invocation across the three parametrized rows, keeping the test under 0.2s.
- Failure messages on every assertion name the regen command (`python -m evals.run_eval --write-baselines`) and a `git diff README.md` hint.
- Tamper-verified by editing the `correctness` cell `0.90` → `0.99` in the README; the test fired with the regen hint, then reverted to green.

**Why this work, this session:** Issue #19 explicitly flagged the eval mean-score table as the worth-following-up parallel gap, after the rewriter recall table was locked in the same pattern. The portfolio's "no fabricated benchmarks" rule (handoff §10) is enforced structurally by snapshot tests wherever a doc cites a measured number — this PR closes the second of two README benchmark tables in this repo.

**Open questions / blockers:** None — PR ready for review.

**Next session:** Both README benchmark tables are now locked; the streaming p95 numbers stay out of scope. Continue the multi-issue loop into the next zero-issue portfolio repo (embedding-model-shootout or chunking-strategies-lab per §8).

## 2026-05-20 — Issue #23: lock rag_kit public surface
**Duration:** ~35 min · **Branch:** `session/2026-05-20-0311-issue-23`

- Added `tests/test_public_surface.py` (5 test functions, 13 test items: 4 standalone + 9 parametrized submodule anchors) that locks the top-level `rag_kit` surface across five orthogonal axes: `__version__` is semver-ish, every `__all__` entry is bound and non-None, `__all__` agrees bidirectionally with the AST-parsed `from .X import …` block (filtered on `level >= 1` for relative imports — same adaptation `prompt-regression-suite#20` used), the README quickstart's quoted imports resolve, and one anchor per submodule survives.
- Companion change: added `__version__ = "0.0.1"` to `rag_kit/__init__.py`, mirroring `pyproject.toml`'s `[project] version`. No `importlib.reload` workaround was needed — this repo doesn't ship a pytest plugin via entry-points like `llm-eval-harness` does, so `rag_kit/__init__.py` is instrumented from the start (already at 100%).
- Tamper-verified three of five axes locally: a bad `__version__` fires test (1); dropping `"Document"` from `__all__` fires test (3) naming `{'Document'}`; alias-renaming `HashEmbedder as HashEmbedderV2` fires tests (2), (4), (5)[embedder] simultaneously plus (3) — full surface coverage working as designed.

**Why this work, this session:** Fourth strike of the portfolio-wide public-surface hygiene pattern, applied to the largest top-level surface in the portfolio (42 names, nine submodules). Explicitly named as one of the remaining five targets in the 2026-05-19 day-session report, and earliest in build sequence among them.

**Open questions / blockers:** None — PR ready for review.

**Next session:** Continue the night-session multi-issue loop into the next portable target: `embedding-model-shootout`, then `chunking-strategies-lab`, then `python-async-llm-pipelines`, then the Python example in `mcp-server-cookbook`.

## 2026-05-22 — README "What this is" section claimed #7 was staged but it shipped 6 days ago; #8 was unmentioned (#27)

**Duration:** ~30 min. **Issue:** [#27](https://github.com/jt-mchorse/rag-production-kit/issues/27). **PR:** [#28](https://github.com/jt-mchorse/rag-production-kit/pull/28).

The README's "What this is" section walked the reader through six bold sub-sections, one per shipped layer (#1 hybrid retrieval through #6 cost telemetry), and then closed with a paragraph claiming "Everything beyond #1 + #2 + #3 + #4 + #5 + #6 is staged in follow-up issues" — naming #7 (eval-harness integration) as pending and not mentioning #8 (Next.js demo) at all. Both shipped a week ago. The Architecture section three lines below already said "Eight runtime layers ship today" with #7 and #8 inclusive, so the same README contradicted itself top-to-bottom.

Replaced the stale paragraph with two new bold sub-sections, one for #7 and one for #8, of the same shape as the existing six. Added the missing `[#8]` link reference. Architecture, Quickstart, Benchmarks, Demo, and the bodies for layers #1–#6 are unchanged.

Lock-against-drift: `tests/test_readme_what_this_is_lists_shipped_layers.py` (+4 tests) extracts every column-0 bold opener (`**...**`) inside the What-this-is section and asserts the set matches a canonical eight-layer frozenset (catches both missing and extra layers symmetrically), hard-pins the stale `/staged\s+in\s+follow-up\s+issues/` phrase absent (whitespace-insensitive because the original wrapped at `follow-up\n`), and cross-checks the Architecture section's "Eight runtime layers ship today" line still parses cleanly and agrees on the count. Tamper-verified.

Issue #27 was filed in-session: after Phase A merged seven PRs and the cost-optimizer #25 PR closed, no actionable priority:high/med issues remained open across the portfolio (the seven open issues are all priority:low demo-capture work that needs a human screen recorder). This drift was caught while scanning rag-production-kit for an actionable bug; tenth post-v0.1 README-vs-code drift fix in the portfolio pattern.

**Open questions / blockers:** None. **Next session:** continue the multi-issue loop or fall through to another repo for similar drift hunting.

## 2026-05-23 — Architecture-doc drift lock (#29)

**Duration:** ~25 min. **Issue:** [#29](https://github.com/jt-mchorse/rag-production-kit/issues/29). **PR:** [#30](https://github.com/jt-mchorse/rag-production-kit/pull/30).

This repo is the **first in the portfolio with both coverage axes** — the doc annotates surfaces with both `(#NN)` issue references AND `D-NNN` decision references. The lock covers both axes simultaneously (compare: `llm-cost-optimizer` PR #28 D-NNN-only; `vector-search-at-scale` PR #22 #NN-only).

Four invariants pinned: path-token reachability with `OPERATOR_SUPPLIED_PATHS` allow-list (currently empty), closed-feature-issue coverage anchored to `KNOWN_SHIPPED_ISSUES = (1..8)`, active-decision coverage anchored to `MEMORY/core_decisions_ai.md` non-superseded entries from D-002, and banned-phrase absence. Tamper-verified all four. No `docs/architecture.md` changes — already in steady state.

**Why this work, this session:** Second of five sister issues in this night-session sweep across the Python half of the portfolio.

**Open questions / blockers:** none.

**Next session:** continue the sweep across `chunking-strategies-lab`, `python-async-llm-pipelines`, `agent-orchestration-platform`.

## 2026-05-23 — 60-second demo capture script (#25, AC3 of 3)

**Duration:** ~25 min. **Issue:** [#25](https://github.com/jt-mchorse/rag-production-kit/issues/25). **PR:** [#31](https://github.com/jt-mchorse/rag-production-kit/pull/31).

Fourth issue in the day-session multi-issue loop, after `llm-eval-harness#33`, `llm-cost-optimizer#29`, and `prompt-regression-suite#28`. Three stages map to the two demo surfaces from #25's spec plus a hermetic in-process preview:

- **STAGE 1 (auto, hermetic).** `scripts/capture_demo.py` composes `StreamingPipeline` directly with the stubs `demo.streaming.server` already ships — `FakeRetriever`, `SlowReranker`, `_stub_token_stream`, `_CORPUS`. Re-using rather than redefining means a future change to the demo's corpus or the FakeRetriever's `sleep_ms` flows automatically through to the recorded phase sequence — the two surfaces can't drift apart. Each event prints as an SSE frame matching what `curl -N` against the live server shows over the wire.

- **STAGE 2 (operator-action).** Cheat-sheet for the actual SSE server the README cites: `python -m demo.streaming.server` then `curl -N 'http://localhost:8765/stream?q=postgres+tuning'`. `--launch-server` subprocess-spawns the server and curls for one-key recording sessions; off by default because the server is long-running and can't run hermetically in CI.

- **STAGE 3 (operator-action).** Cheat-sheet for `cd demo/nextjs && npm run dev`, the `http://localhost:3000` URL, and a three-step click checklist (search input + phase pills tick through retrieve → rerank → generate → citation chip hover highlights matching chunk → retrieved-chunks panel collapse/expand). The Next.js dev server is **never** auto-spawned even with `--launch-server` — npm/node startup cost makes that a poor recording experience; the operator launches it themselves before hitting record.

`tests/test_capture_demo_smoke.py` adds four tests under the same hermetic contract as `tests/test_streaming.py`. The first test asserts STAGE 1 emits the exact phase sequence the streaming-test contract defines (`retrieving` first, full phase set present, `done` last, at least one `token` event between `generating` and `generated`).

**Why this work, this session:** Fourth loop iteration. Build-sequence position 4. After this PR the portfolio's demo-script coverage is 6 of 7 (six repos with `capture_demo` script committed; one remaining — `mcp-server-cookbook#16`). The pattern across the four PRs in this loop is stable enough that the cookbook PR will be a straight transcription.

**Open questions / blockers:** AC1 + AC2 are operator-only (screen recorder + README embed). PR is ready for review on AC3 standalone — issue #25 stays open until JT records.

**Next session:** `mcp-server-cookbook` #16 to close the AC3-coverage loop across the portfolio.

## 2026-05-24 — Issue #32: `--suite` filter on `evals/run_eval.py`

**Duration:** ~25 min. **Issue:** [#32](https://github.com/jt-mchorse/rag-production-kit/issues/32). **Branch:** `session/2026-05-24-0332-issue-32`.

`evals/run_eval.py` always wrote all three suite JSONs (`faithfulness`, `recall_at_5`, `correctness`), and `--write-baselines` clobbered all three. There was no way to iteratively update one baseline without `git restore`-ing the unrelated two by hand. Parallel to `llm-eval-harness`'s own `--suite` filter on the runner — same dev-iteration use case, different repo.

`--suite faithfulness|recall_at_5|correctness` now filters what `write_runs` sees and what `_post_composite_comment` renders. `run_all_suites()` deliberately keeps computing all three — scoring is one pass over the dataset, so the savings is in disk writes (and the surprise-baseline-clobber path), not compute. The composite-comment shape stays stable for any CI subscriber: unselected suites render as `_(skipped via --suite filter)_` instead of dropping out of the table entirely. Validation is manual rather than `argparse choices=` so an unknown value can exit 2 with the inventory printed on stderr (matches `llm-eval-harness`'s `--tags` UX).

Four new tests cover the filter on the default current-dir path, the `--write-baselines` path (the workflow the filter was added for), the unknown-suite stderr-inventory exit-2 path, and a regression guard that no-`--suite` still writes all three.

**Why this work, this session:** Fourth issue in the night-session multi-issue loop, after CLI surface fixes in `llm-eval-harness` #34 (`diff --format markdown`), `llm-cost-optimizer` #30 (`--dry/--no-dry` parity), and `prompt-regression-suite` #29 (`run --format html --out`). The pattern this run keeps surfacing: every repo had at least one CLI parity gap that was easy to find by reading the source once.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the loop to build-sequence #5 (`embedding-model-shootout`). Most of the same shape (Python repo with bench script) and likely a similar parity gap.

## 2026-05-24 — Issue #34: Retriever validates k_rrf > 0 at construction
**Duration:** ~20 min · **Branch:** `session/2026-05-24-issue-34`

- `Retriever.__init__` at `rag_kit/retriever.py:72` accepted `k_rrf: int = DEFAULT_K` without validation. The value flowed to `reciprocal_rank_fusion(rankings, k=self.k_rrf)` which raises at call time — but the operator's stack trace pointed at `fusion.py:38` and named `k`, not the constructor-side `k_rrf`. A `Retriever(k_rrf=0)` typo wasn't caught until the first `search()` call, with an error message that required chasing a variable rename.
- Added a single `if k_rrf <= 0: raise ValueError(f"k_rrf must be positive, got {k_rrf}")` before the assignment. Inline comment documents the defense-in-depth trade: `reciprocal_rank_fusion` keeps its call-time guard because the function is also part of the public surface; programmatic callers passing `k=0` directly still get caught there.
- Eight new tests in `tests/test_retriever_rewriter.py` under a `#34` block: zero raises with `k_rrf` in the message; parametrized negative sweep over `-1, -60, -1000`; default constructor regression pin; parametrized positive acceptance over `1, 60, 120` (boundary + default-equivalent + above-default). Reused the existing `_FakeConn` fixture so the tests stay hermetic (no `DATABASE_URL` dependency).

**Why this work, this session:** Brings `Retriever` in line with the rest of the `rag_kit` surface — `HashEmbedder.__init__` validates `dim > 0` and `dim % 8 == 0`; `TemplateGenerator.__init__` validates `max_chunks > 0`; `Document.__post_init__` validates `external_id` and `text`. `k_rrf` was the one constructor numeric parameter flowing through to a call-time-only guard. Sister to today's `llm-cost-optimizer` #32 and `llm-eval-harness` #38 and `prompt-regression-suite` #33 — four repos in a row, same family.

**Open questions / blockers:** none — PR ready for review.

**Next session:** With four iterations behind and limited time left in the 180-minute cap, check the clock before deciding whether to start a fifth. Build sequence #5 (`embedding-model-shootout`) and #6 (`chunking-strategies-lab`) are the next reasonable targets if there's time.

## 2026-05-25 — Issue #36: ModelPrice validates non-negative rates in __post_init__
**Duration:** ~15 min · **Branch:** `session/2026-05-24-issue-36`

- `ModelPrice` at `rag_kit/telemetry.py:45` is a frozen dataclass accepting `prompt_per_million` and `completion_per_million` floats. `cost()` at line 52 already validated token counts non-negative — but the per-million **rates** themselves were not validated. A negative rate flowed through `prompt_tokens * rate / 1_000_000` and silently inverted the sign of `CostRecord.total_usd` downstream. D-015 explicitly calls silent-zero "a load-bearing bug in cost dashboards"; this extends the same posture to silent-negative.
- Added `__post_init__` raising `ValueError(f"{field} must be >= 0.0; got {value}")` for either rate `< 0.0`. Comment in source documents the D-015 anchor. `frozen=True` only blocks reassignment, not the initial set, so `__post_init__` works cleanly on a frozen dataclass.
- Seven new cases in `tests/test_telemetry.py` under a `#36` block: parametrized over (field × bad-value, 4 cases); inclusive-zero accepted (1 case); `PriceTable.add(..., -X, Y)` wrap-through validates through the realistic operator-supplies-bad-config path (2 cases). Full suite 196/196 + 7 skipped (`DATABASE_URL` not set locally).

**Why this work, this session:** Direct mirror of `llm-cost-optimizer` PR #35 (`ModelPricing.__post_init__`) shipped earlier in this same day session. The two cost-aware repos in the portfolio now defend their dashboards consistently. Third Phase B+C target after `llm-eval-harness` #40 (drift thresholds) and `llm-cost-optimizer` #34 (pricing rates).

**Open questions / blockers:** none — PR ready for review.

**Next session:** Time remaining in the 180-min cap permits another iteration. Build sequence #5 (`embedding-model-shootout`) or #6 (`chunking-strategies-lab`) are the natural next pickups; both have public-surface numeric parameters worth scanning.

## 2026-05-25 — Issue #38: ModelPrice and CostRecord finiteness guards
**Duration:** ~20 min · **Branch:** `session/2026-05-24-issue-38`

- Two existing sign-only range checks in telemetry let `NaN`/`+/-Infinity` through. `ModelPrice.__post_init__` (`telemetry.py:60-61`) accepted NaN rates that propagated through `ModelPrice.cost` → `CostRecord.total_usd = NaN` → `aggregate` sums NaN across the window → cost dashboard renders "NaN" silently. Same harm shape as D-015's silent-zero, one arithmetic layer downstream. `CostRecord.build.total_latency_ms` (`telemetry.py:154-155`) accepted NaN latency that propagated through `percentile(values, q)` where the sort over NaN is implementation-defined → p95/p99 silently wrong.
- Tightened both to finiteness using `math.isfinite`. Error messages updated from "must be >= 0.0" / "must be non-negative" to "must be a finite number >= 0.0" / "must be a finite non-negative number" so callers can grep the new contract. Two pre-existing tests pinning the old strings updated in place.
- 9 new parametrized tests in `tests/test_telemetry.py` under a `#38` block: rejection per field over `[NaN, +Infinity, -Infinity]` for both ModelPrice fields and `total_latency_ms`. Test count 212 (was 203). Ruff + format clean.

**Why this work, this session:** Eighth Phase B+C target in the 360-min night session. Second PR in rag-production-kit tonight; the first was via the Phase A fixup-merge of #37 (`ModelPrice` negative-rate `__post_init__`). That covered sign; this covers NaN/Infinity, completing the D-015 silent-zero → silent-negative → silent-NaN/Infinity arc on the telemetry surface.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the loop. Remaining unvisited-tonight-for-second-iteration: `embedding-model-shootout`, `chunking-strategies-lab`, `vector-search-at-scale`, `python-async-llm-pipelines`. Each had a fixup-merge today but no Phase B+C finiteness sweep.

## 2026-05-25 — Issue #40: retrieval-fusion k → isinstance(int) + reject bool sweep
**Duration:** ~30 min · **Branch:** `session/2026-05-25-1545-issue-40`

- Five sign-only `k <= 0` checks at retrieval-fusion public boundaries accepted `bool` (True/False are `int` subclasses in Python) and `float` (0.5 silently truncated in SQL LIMIT bind; 60.0 looked fine but is contractually wrong). Telemetry side landed in #38; this PR closes the retrieval side.
- Sites tightened, all to `"k must be a positive integer, got {k!r}"` shape: `fusion.reciprocal_rank_fusion` k (True silently shifted the RRF constant from 60 to 1, distorting the `1/(k+rank)` score curve), `Retriever.__init__` k_rrf, `Retriever.search` k (float k=2.5 propagated into `LIMIT 2.5`, surfacing as an opaque psycopg2 error far from the call site), `rerank_delta_ndcg` k, `StreamingPipeline.run` k.
- Deferred to a follow-up issue if needed: `generator.max_chunks`, `embedder.dim`, and `streaming.PhaseTimings.percentile` p — independent failure modes (not retrieval-fusion math).
- Pre-existing tests pinning the old `"must be positive"` string updated in `test_retriever_rewriter.py` (two k_rrf sites) and `test_streaming.py` (run k). `test_fusion.py`'s existing loose match `"positive"` continued to work unchanged.
- 45 new parametrized tests across four test files (250 total, was 205); ruff clean.

**Why this work, this session:** Third Phase B+C target in the 180-min day session. After fixing the README test-count drift in `mcp-server-cookbook` and filing+closing `llm-cost-optimizer#38` (BatchRequest/Result/Job __post_init__), I noticed via grep that the rag-production-kit retrieval surface still had sign-only int checks that the recent telemetry-side sweep #38 hadn't reached. The pattern from `llm-eval-harness#42 runs.py limit` validation transfers cleanly.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the loop. If `generator.max_chunks` / `embedder.dim` / `streaming.PhaseTimings.percentile` p turn out to matter, file as a separate follow-up issue with its own session plan. Don't bundle.

## 2026-05-25 — Issue #42: Close #41's deferred validation gaps (generator, embedder, streaming)
**Duration:** ~30 min · **Branch:** `session/2026-05-25-1700-issue-42`

- `Generator.max_chunks` and `HashEmbedder.dim`: replaced sign-only `<= 0` with the portfolio positive-int contract (`not isinstance(int) or isinstance(bool) or <= 0`), matching `runs.list_runs.limit` (`llm-eval-harness#42`) and #41's retrieval-side k validators. For `dim`, the multiple-of-8 check now runs after the type contract, so `dim=True` no longer surfaces "must be a multiple of 8" (wrong error message for the underlying type bug).
- `PhaseTimings.percentile.p`: narrower fix — reject `NaN`, non-numeric types, and `bool`. Preserved the documented clamp contract for out-of-range finite values (`-5` → values[0], `110` → values[-1]) plus `inf`/`-inf`, per the explicit "match numpy's well-behaved default" intent pinned by `test_phase_timings_percentile_clamps_edges`. The real failure mode was NaN slipping both clamp branches and reaching `int(NaN)` deep in interpolation.
- 63 new parametrize tests in `tests/test_deferred_validation_sweep.py`. Pre-existing `test_invalid_max_chunks_rejected` updated to the new error-message shape. Test suite 250 → 308 (non-pg). Ruff clean.

**Why this work, this session:** Second Phase B+C target in today's 180-min DAY session. PR #41 explicitly listed these three sites as "Deferred to a follow-up if needed — independent failure modes, not retrieval-fusion math." Closing the deferred list keeps the contract uniform across the repo's construction sites.

**Open questions / blockers:** none — PR ready for review.

**Next session:** `embedding-model-shootout#34`'s deferred list (`hash_embedder.dim/ngram`, `synthesize_queries n/min/max`) is the natural next target — explicit deferred-list entry, same pattern, build-sequence position #5.

## 2026-05-26 — Issue #44: Atomic `write_runs` closes the Python atomicity arc
**Duration:** ~20 min · **Branch:** `session/2026-05-26-1528-issue-44`

- `evals/run_eval.py::write_runs` wrote the three per-suite eval JSONs (faithfulness, recall_at_5, correctness) via `path.write_text(...)` in a loop. The eval GitHub Action's composite sticky PR comment (`_post_composite_comment`, run_eval.py:301) parses all three; a SIGINT mid-eval leaves a half-written suite JSON that either crashes the comment-posting step or silently posts a corrupt comment.
- Added `rag_kit/io_utils.py` with `atomic_write_text(path, text)` — natural home keeping the public surface tight, module can grow other IO utilities. Same shape as the helpers in `llm-eval-harness#48`, `llm-cost-optimizer#42`, and `prompt-regression-suite#39` filed and merged earlier today.
- Routed `write_runs` through it; dropped the orphaned `out_dir.mkdir(...)` (helper auto-creates parent dirs).
- 8 new tests in `tests/test_atomic_write.py`: six unit invariants on the helper plus two integration tests on `write_runs`. The load-bearing integration test uses a **selective monkeypatch** that raises only on the *second* of the three `os.replace` calls, proving four invariants in one test: (a) the first file is fully replaced atomically with valid suite JSON, (b) the second file's pre-existing stale content is bitwise preserved (helper never touched destination before rename), (c) the third file is never reached, (d) no `.tmp` leftovers in `out_dir`. Full suite 308 → 316 (7 hybrid_pg skips pre-existing). Lint + format green.

**Why this work, this session:** Fourth Phase B+C target in today's 180-min DAY session, completing the portfolio-wide atomicity arc across all four Python repos with artifact-emitting CLI or script chains. The TypeScript repos (`agent-orchestration-platform`, `mcp-server-cookbook`, `nextjs-streaming-ai-patterns`, `ai-app-integration-tests`) also write artifacts but with different ergonomics — those would be a separate arc if pursued. Cross-file inconsistent-state harm (`out_dir` mixing fresh + stale suite JSONs after partial-success) is documented in the issue body but explicitly out of scope here.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Atomicity arc closed for Python. Four consecutive same-shape PRs in one day session has made the helper shape a documented portfolio pattern with four independent concrete instances. Next sessions can pivot to a different harm class — TypeScript repos for atomicity (different ergonomics), or a fresh harm class entirely (concurrency safety, signal handling, error path quality, cross-file invariants).

## 2026-05-26 — Issue #46: README decision-range upper-bound lock
**Duration:** ~7 min · **Branch:** `session/2026-05-26-2326-issue-46`

- Added `tests/test_readme_decision_range.py` with the active-decision-range upper-bound invariant.
- Replaced README placeholder `D-NNN` with explicit `D-002…D-016` bound.

**Why this work, this session:** Propagation 4 of 10 of the cross-portfolio drift class authored in chunking-strategies-lab.

**Open questions / blockers:** none.

**Next session:** Continue propagation to embedding-model-shootout.

## 2026-05-27 — Issue #48: CONTRIBUTING.md cadence-wording propagation
**Duration:** ~3 min · **PR:** #49

- Replaced pre-D-008 `~60-minute session cap` line with D-008 (180/360 min, multi-issue loop) and D-004 (Phase A PR auto-merge) wording, matching the bootstrap template post-portfolio-ops#3.

**Why this work, this session:** Iteration in the autonomous NIGHT session propagation arc for portfolio-ops#3.

**Open questions / blockers:** none.

**Next session:** continue portfolio propagation.

## 2026-06-01 — Issue #50: `Aggregate.to_dict` + `TelemetryStore.dump_aggregate_json` (observability parity)
**Duration:** ~30 min · **Branch:** `session/2026-06-01-1944-issue-50`

- Added `Aggregate.to_dict()` to `rag_kit/telemetry.py` returning the seven fields as a stable JSON dict. Field set is locked exhaustively via `dataclasses.fields` so a future addition without a serializer update is caught loudly. The pattern mirrors `CacheTelemetry.to_dict` and `CacheStats.to_dict` from llm-cost-optimizer's #50 and #52.
- Added `TelemetryStore.dump_aggregate_json(path, *, since_ts=None)` writing the current rolling aggregate via the package-level `rag_kit.io_utils.atomic_write_text` (the same helper #44 wired for the eval-action sticky comment, so the atomic-write story is now portfolio-wide). When `since_ts` is omitted the writer defaults to the last-24h window the dashboard already renders, so a cron-driven observability sink gets sensible behavior with no arguments. On-disk shape is sorted-keys JSON + `indent=2` + trailing newline — byte-shape parity with the cost-optimizer's `dump_aggregate_json` and `dump_stats_json`, so a single log-parsing config consumes all portfolio observability artifacts.
- 10 new tests in `tests/test_telemetry_dump.py` mirror the cost-optimizer matrix: field-set lock via `dataclasses.fields`, JSON round-trip, empty-aggregate zero-state (`latency_p*_ms=0.0` not NaN — locked explicitly), on-disk shape with sorted-keys check, parent-dir auto-create (from `atomic_write_text`), atomic overwrite with no tempfile leftovers, `since_ts` window correctness (a record below the floor is excluded), default-window correctness (a 25-hour-old record is excluded with no `since_ts` passed), zero-state canary writer, plus a regression check that the existing `aggregate` function export is unaffected.
- README cost-telemetry paragraph extended with one sentence on the new observability shape citing #50. `docs/architecture.md` layer-6 invariants section gains a parallel paragraph naming the parity with the cost-optimizer's #50/#52. `tests/test_architecture_doc.py::KNOWN_SHIPPED_ISSUES` extends to `(..., 8, 50)`; the hard-pin assertion updated to match.

**Why this work, this session:** Iteration 4 of today's DAY session. Iterations 1, 2, 3 closed `llm-eval-harness#58`, `prompt-regression-suite#49`, `llm-cost-optimizer#52`. The natural Phase B follow-on was the rag-kit Aggregate dataclass, which had the same gap — runtime state, no `to_dict`, no atomic-write companion. With this PR, three repos and four state objects share one observability shape.

**Open questions / blockers:** none — full pytest pass (Postgres-dependent tests skipped as expected), ruff check + format clean, live smoke shows the on-disk JSON has the expected shape and the `since_ts` window actually filters.

**Next session:** with the observability arc landed across two repos and three state objects, the next clean parity target is `agent-orchestration-platform`'s trace store — same shape question (does its rollup expose a `to_dict` + atomic writer?). Out of scope here; would be one more clean iteration if this pattern continues to be the right unit of work.

## 2026-06-17 — Issue #52: Workflow YAML-parseability lock
**Duration:** ~12 min · **Branch:** `session/2026-06-17-1912-issue-52`

Added `tests/test_workflows_yaml_parseable.py` and pulled `pyyaml>=6.0`
into `[project.optional-dependencies].dev`. The test parametrizes
`yaml.safe_load` plus a non-empty `jobs:` assertion over every `*.yml`
under `.github/workflows/` — today that's `ci.yml` and `eval.yml`, so
5 tests total (1 smoke + 2 parse + 2 jobs).

**Why this work, this session:** Same justification as `llm-eval-harness#60`
— `portfolio-ops#27` closed a 21-day silent CI outage from one
unquoted colon-space in a `run:` value, and the followup explicitly
calls for propagating the lock to all 12 portfolio repos. This is the
second hop. `rag-production-kit`'s workflows are YAML-safe today (they
use the `run: |` block-scalar form) — the lock makes that *cannot*
drift.

**Open questions / blockers:** none — full `pytest` (332 → 337) +
`ruff` clean locally; PR #53 open and waiting for CI.

**Next session:** continue propagation to the remaining 10 portfolio
repos.

## 2026-06-18 — Issue #54: timeout-minutes guard + lock test
**Duration:** ~25 min · **Branch:** `session/2026-06-18-0313-issue-54`

- Added `timeout-minutes` to every job in `ci.yml` (`lint`, `unit`,
  `memory-check` at 15; `integration-pg` at 20 — pg container start
  plus pgvector setup plus the full `pytest -m pg` suite is the
  longest-running job in the repo and deserves headroom) and `eval.yml`
  (`eval-suite` at 15, mirroring llm-eval-harness's eval workflow).
- Added `tests/test_workflows_timeout_minutes.py` — 16 new tests: 1
  smoke + 5 jobs × 3 parametrized invariants (`timeout-minutes` is
  present, is an int (not bool/str), is in policy band `[1, 30]`). Each
  invariant fails as its own line so a regression names the offending
  job exactly, not a single rolled-up summary.

**Why this work, this session:** GitHub Actions defaults to 360 min/job
when `timeout-minutes` is unset, so a hung job (network stall during
`pip install`, infinite test loop, pgvector health-check loop) burns
the full 6-hour ceiling before the runner kills it. `llm-eval-harness`
PR #63 shipped the canonical first hop and the portfolio-ops audit (#36)
added a `--check missing-timeout` fingerprint that surfaces every
unprotected repo weekly. This PR is the propagation hop for
`rag-production-kit`; the audit will drop this repo from its findings
once #54 merges.

**Open questions / blockers:** none. Test count 337 → 353. Full pytest
clean; ruff check + ruff format --check clean; 7 pg integration tests
remain skipped because no local Postgres is configured (unchanged).

**Next session:** continue propagation across the remaining 8 unprotected
repos. Priority-tier order per D-009: chunking-strategies-lab,
nextjs-streaming-ai-patterns next; then build-sequence: embedding-model-shootout,
vector-search-at-scale, python-async-llm-pipelines, agent-orchestration-platform,
mcp-server-cookbook, ai-app-integration-tests, plus portfolio-ops itself.

## 2026-06-18 — Issue #56: concurrency guard + lock test
**Duration:** ~12 min · **Branch:** `session/2026-06-18-1522-issue-56`

- Added top-level `concurrency:` to `ci.yml` (`ci-${{ github.ref }}`)
  and `eval.yml` (`eval-${{ github.ref }}`, distinct groups so they run
  concurrently on the same ref).
- Copied `tests/test_workflows_concurrency.py` from llm-eval-harness;
  docstring origin updated to this repo's #56.

**Why this work, this session:** third per-repo hop in the
concurrency-lock propagation arc (after llm-eval-harness #64 and
llm-cost-optimizer #60). Audit fingerprint shipped in portfolio-ops #41
surfaces every workflow missing the lock; after this PR merges, this
repo drops off that finding set.

**Open questions / blockers:** none. Test count 348 → 355.

**Next session:** continue propagation to remaining 9 unprotected repos.

## 2026-06-19 — Issue #58: PhaseTimings observability parity
**Duration:** ~25 min · **Branch:** `session/2026-06-19-0334-issue-58`

- Added `to_dict()` to `rag_kit.streaming.PhaseTimings` as the canonical
  alias for `summary()`. Both methods coexist; `summary()` keeps its
  semantic name and no caller breaks.
- Added `dump_summary_json(path)` routing through
  `rag_kit/io_utils.atomic_write_text` with byte-shape parity to
  `TelemetryStore.dump_aggregate_json` (sorted keys, `indent=2`,
  trailing newline).
- 6 new tests mirroring the canonical six shapes.

**Why this work, this session:** closes the last runtime-aggregate-state
observability gap in this repo. After this PR, both runtime aggregate-
state classes (`Aggregate`, `PhaseTimings`) expose the same
observability shape — same `to_dict()` name, same atomic-write helper,
same on-disk byte shape. Sibling of the llm-cost-optimizer runtime trio
shipped this hour.

**Open questions / blockers:** none. 355 → 361 pytest passes. PR #59
open and ready.

**Next session:** consider plumbing `--out PATH` into `bench_streaming.py`
to call `dump_summary_json` directly so benchmark capture is hermetic.

## 2026-06-19 — Issue #60: `bench_streaming.py --out PATH` for hermetic JSON capture
**Duration:** ~25 min · **Branch:** `session/2026-06-19-issue-60`

- Added `--out PATH` argparse arg to `scripts/bench_streaming.py::main`.
  When set, the bench runs as usual, prints the stdout table as usual,
  then calls `timings.dump_summary_json(args.out)` to atomic-write the
  per-phase summary as JSON. `--out` is a sink, not a replacement —
  stdout behavior is unchanged so existing local-runner workflows
  don't drift.
- New `tests/test_bench_streaming.py` (10 tests) exercises the real
  CLI via `subprocess.run([sys.executable, "-m",
  "scripts.bench_streaming", ...])`: per-phase shape on disk, stdout
  unsuppressed when `--out` is set, no file created without `--out`,
  parent-dir auto-create, atomic-overwrite shape (assert by brace
  count + payload-parses-cleanly + no `.tmp` leftovers, since
  wall-clock p50/p95 prevent byte-identity assertions across runs),
  `--help` references the writer, parametrized phase-key coverage.
- Initial `byte_identity_across_runs` assertion failed on first
  pytest run — wall-clock measurements always vary. Pivoted to
  shape-based assertions so the test is hermetic against the
  bench's own nondeterminism while still catching real append /
  partial-write regressions.

**Why this work, this session:** closes the explicit "Next session"
follow-up from #58. After this PR the runtime-aggregate-state
observability arc in this repo is complete — both classes
(`Aggregate`, `PhaseTimings`) have `to_dict` + `dump_*_json` writers,
and the bench script that drives `PhaseTimings` exposes the writer to
operators as `--out`. Continues the same observability-sink-parity
arc that landed earlier today across 6 repos (`validate --out` x5 +
PhaseTimings#58).

**Open questions / blockers:** none. 361 → 371 pytest passes (7
DB-dependent skips unchanged). PR #61 open and ready.

**Next session:** the runtime-aggregate-state observability arc in
this repo is genuinely saturated. Pivot to another priority-tier
repo's followup hint — `llm-cost-optimizer` has a "plumb RouterStats
into the savings dashboard" hint; `llm-eval-harness` has a
`drift --output` normalization decision pending.

## 2026-06-19 — Issue #60: PR #61 lint fix-up to unblock merge
**Duration:** ~10 min · **Branch:** `session/2026-06-19-issue-60` (existing PR branch)

- Phase A PR-review pass caught a single ruff PT018 failure in PR #61 (a previous iteration of the same multi-issue day session). The remaining 5 of 6 CI jobs (unit ×2, integration-pg, eval-suite, memory-check) were already green; only `lint` blocked merge.
- Split the compound `assert body2.startswith("{") and body2.endswith("}\n")` at `tests/test_bench_streaming.py:141` into two independent assertions. Pushed the one-line fix to the existing branch rather than opening a new session branch — the change is pure lint repair with zero behavioral diff.
- All 6 jobs green post-push. PR #61 squash-merged into main; branch deleted; issue #60 auto-closed via `Closes #60` in the PR body.

**Why this work, this session:** Phase A review-and-merge pass surfaced the blocker; the fix was a 1-line lint repair, so it was faster to push the fix directly to PR #61 and complete the merge than to open a separate fix-up PR. Continues the multi-issue, multi-repo day-session loop.

**Open questions / blockers:** none.

**Next session:** continue the day-session loop on the next priority-tier repo with actionable unblocked work (`llm-cost-optimizer` #66 follow-on, or a new substantive issue elsewhere).

## 2026-06-22 — Issue #63: guard PhaseTimings.record against non-finite/negative ms
**Duration:** ~20 min · **Branch:** `session/2026-06-22-0405-issue-63`

- Found by reading `telemetry.py` then `streaming.py` side by side: `CostRecord.build` rejects a non-finite/negative `total_latency_ms` (a #38 finiteness guard, with a comment explaining that a NaN poisons `percentile` because sorting a list containing NaN is undefined), but the streaming layer's own ingestion point — `PhaseTimings.record` — had no such guard. A NaN/Inf/negative `ms` was appended silently and read back as a silently-wrong p50/p95/p99.
- Demonstrated the bug empirically (recording a NaN made `percentile("retrieving", 50)` return `nan`), then added the matching `not math.isfinite(ms) or ms < 0` guard so a corrupt timing fails loud at the record site. `bool` is intentionally not rejected — the telemetry sibling accepts it (bool-is-int) and exact parity is the point of the change.
- 12 new cases in the canonical `test_deferred_validation_sweep.py` (which already held the `PhaseTimings.percentile.p` finiteness tests). Suite 371 → 383, ruff clean. PR #64 ready.

**Why this work, this session:** the portfolio is saturated; this was a real silent-corruption bug in the cost-telemetry/streaming p50/p95/p99 path, found as a concrete asymmetry against an existing sibling guard — not a synthetic fill. I again declined the alternative `from_dict` reader for `Aggregate`/`PhaseTimings` `to_dict` for the same reason as in llm-cost-optimizer: nothing hand-rolls typed reconstruction from those artifacts.

**Open questions / blockers:** none.

**Next session:** `AnthropicGenerator` default model is `claude-opus-4-7` (no date suffix) while the eval-harness judge default pins a dated id (`claude-haiku-4-5-20251001`); worth a consistency pass on default model pinning across the portfolio if a future session needs filler here.

## 2026-06-22 — Issue #65: fusion — dedupe a doc duplicated within one method's ranking
**Duration:** ~25 min · **Branch:** `session/2026-06-22-1106-issue-65`

- Found during Phase A code-reading: `reciprocal_rank_fusion` assumed each method ranks each doc at most once. A duplicate `doc_id` within one method's list double-added the `1/(k+rank)` term (corrupting the fused score) and overwrote the recorded per-method rank with the worse (last) one. Real inputs produce this — a union of two SQL paths, a hybrid surfacing one row via two routes, or an upstream dedup bug — and the result was a silently mis-ordered list with no error.
- Fix: per-method `seen` set; count only the first (best-rank) occurrence per method, matching Cormack et al. (2009)'s "one term per ranker per doc". Cross-method fusion is unchanged.
- 3 new tests (score-once-at-best-rank, records-first-rank, cross-method-ordering-preserved). Suite 383 → 386, 7 pg tests skipped locally. Ruff clean. PR #66 ready.

**Why this work, this session:** the portfolio is saturated (only binary demo-capture tasks open). This was a real correctness bug in the repo's core hybrid-retrieval math, untested before now — strictly higher value than a synthetic fill.

**Open questions / blockers:** none.

**Next session:** `PhaseTimings.to_dict()` + `Aggregate.to_dict()` shipped without symmetric `from_json`/`from_dict` readers (flagged in eval-harness session memory as the third hop of the from_json propagation chain). Verify a real consumer needs the reader before filling it — otherwise it's API-completeness, not a bug. The equal-fused-score tie-break ordering is also undocumented (deterministic insertion order today).

## 2026-06-22 — Issue #67: enforce_citations — false refusal on a claim-less fragment
**Duration:** ~25 min · **Branch:** `session/2026-06-22-1943-issue-67`

- Found via a Phase A Explore-subagent sweep over the RAG core (fusion/retriever/reranker/generator/streaming/telemetry); rag-production-kit picked as a priority-tier repo under the D-009 loop bias after mcp-server-cookbook#54 was skipped (a `decision-revisit` security-guard change deliberately gated for JT, D-007 fall-through). RRF in `fusion.py` was verified correct (1-indexed rank, per-method dedup, validated k). The real bug: `split_sentences` only dropped whitespace-only fragments, so a stray terminator that splits off a punctuation-only fragment (a lone `.`) survived as a "sentence"; `enforce_citations` then demanded a `[cite:...]` marker on it and refused an otherwise fully-cited answer — a false refusal in the D-009 citation guard.
- Fix: drop fragments with no alphanumeric content. A real claim requires a word/number and digits stay alphanumeric, so a bare-number fragment remains enforced — this can't mask an uncited claim. The "contained no sentences" guard and the missing-marker / dangling-id / whitespace behavior are preserved.
- 4 tests (claim-less fragment dropped, number fragment kept, fully-cited answer with stray terminator accepted, all-claim-less text still refused). The 3 behavior-change tests fail pre-fix. Suite 386 → 390, ruff clean. PR #68 ready.

**Why this work, this session:** the repo had zero open issues; a dogfood sweep of a priority-tier repo surfaced a real false-refusal bug in a headline RAG feature (citation enforcement) — higher value than no work.

**Open questions / blockers:** none for this issue. Separately: the naive sentence split mis-handles abbreviations (`U.S.`, `e.g.`) on a real Anthropic generator path — deliberately deferred as a larger design question (the docstring documents the simple split as a generator-cooperation contract).

**Next session:** citation enforcement now tolerates claim-less fragments. The abbreviation-aware-splitting question is the remaining lead if a future session wants to harden the real-generator path.

## 2026-06-22 — Issue #69: generator — _top_score clamped negative rerank scores to 0.0
**Duration:** ~20 min · **Branch:** `session/2026-06-22-2339-issue-69`

- Found via a Phase A dogfood Explore agent over the RAG core, then verified end-to-end myself. `_top_score` seeded `best = 0.0` and only updated on `score > best`, so an all-negative score set returned `0.0` instead of the true (negative) maximum — contradicting its "Return the maximum confidence score" docstring. Negative scores are reachable with the shipped `LexicalOverlapReranker` (`overlap − length_penalty·len(text)`); a real 200-char zero-overlap chunk scores `-1.0`. `fused_score` (RRF) is always positive, so the bug bites only when rerank scores are present and all negative.
- Impact: (1) the `Refusal.top_score` was reported as `0.0` instead of the real negative value (misleading telemetry under the default 0.02 threshold), and (2) at a non-positive `threshold` the `0.0` clamp made `top < threshold` False, so the kit generated an answer from chunks it should have refused as insufficient context (a decision flip).
- Fix: return `max(...)` over `rerank_score` (or `fused_score`) across chunks, preserving the empty-list → 0.0 behavior. 3 regression tests (true negative max; refusal reports real negative top_score; `threshold=0.0` all-negative refuses). All three fail pre-fix. Suite 390 → 393, ruff clean. PR #70 ready.

**Why this work, this session:** rag-production-kit is a priority-tier repo with no open issues; a dogfood sweep surfaced a real correctness defect in a headline feature (the weak-context refusal gate) — strictly higher value than synthetic filler.

**Open questions / blockers:** none.

**Next session:** no specific `generator.py` lead remains; the refusal gate now reports and compares the true max. (The earlier abbreviation-aware-splitting lead from #67 is still open as a larger design question.)

## 2026-06-23 — Issue #71: TemplateGenerator falsely refused multi-sentence chunks
**Duration:** ~25 min · **Branch:** `session/2026-06-23-0349-issue-71`

- Fixed a false-refusal bug in `TemplateGenerator`. It emitted one `[cite:id]` marker per chunk by wrapping the whole chunk text in a single template sentence. Since the indexer stores whole-document prose, a retrieved chunk is routinely multi-sentence; `enforce_citations`' `split_sentences` then fragmented the output and left every sentence but the last uncited, yielding a false `unparseable_output` refusal. The in-repo corpus only avoided it because every chunk was hand-authored as a single period-less sentence.
- Now emits one cited sentence per sentence inside each chunk (same splitter the validator uses); each chunk still yields one deduped Citation. Corrected the false `# pragma: no cover` note. Added a multi-sentence-chunk test. Red pre-fix, green post-fix. Suite 393 → 394 (7 Postgres-gated skips), ruff clean.

**Why this work, this session:** found by a second-pass deep read in the night session's Phase A dogfood wave (the first pass on this repo came back clean). A real correctness bug on the shipped `TemplateGenerator` path used by `evals/run_eval.py`.

**Open questions / blockers:** none.

**Next session:** `TemplateRewriter` sub-query dedup (redundant-but-correct) left out of scope.

## 2026-06-23 — Issue #73: single-sub-query rewrite reranked against the rewritten query, not the original
**Duration:** ~25 min · **Branch:** `session/2026-06-23-1910-issue-73`

- A Phase A dogfood sweep of the retriever path found that `Retriever.search(rewriter=..., reranker=...)` reranked against the wrong query when the rewriter returns a single sub-query (the common no-decomposition case). `_hybrid_search` uses its `query` arg for both retrieval and reranking, and the single-sub-query branch passed the rewritten query — so the reranker scored candidates against the reformulated string instead of the user's original query.
- The multi-hop path already reranks against the original query (with a comment and a locking test); this makes the single-sub-query path honor the same contract. Added a `rerank_query` param to `_hybrid_search` (defaults to `query`, so other callers are untouched) and a spy-reranker regression test. Suite 395 passed / 7 pg-skipped, ruff clean.

**Why this work, this session:** the portfolio's only open `priority:high` issues elsewhere were operator-blocked or `decision-revisit` security work; a parallel dogfood pass over three priority-tier repos surfaced this real, well-grounded correctness gap on a documented public seam.

**Open questions / blockers:** none.

**Next session:** none specific to this issue.

## 2026-06-24 — Issue #75: LexicalOverlapReranker.length_penalty had a sign-only guard (NaN/Inf slipped through)
**Duration:** ~20 min · **Branch:** `session/2026-06-23-2345-issue-75`

- A Phase A dogfood code-read of the reranker path found that `LexicalOverlapReranker.__init__` validated `length_penalty` with a sign-only `length_penalty < 0` check. `NaN < 0` and `inf < 0` are both `False`, so a non-finite penalty was accepted and then poisoned every candidate's score (`overlap - length_penalty * len(text)` → NaN/-Inf). All-NaN scores sort as a no-op (NaN comparisons are false), so the relevant chunk was silently *not* surfaced first — a plausible-looking but wrong ranking with no error.
- Reproduced: `LexicalOverlapReranker(length_penalty=NaN)` constructs, and reranking ranks the irrelevant doc first (scores `[nan, nan]`) vs a finite penalty ranking the relevant doc first (`0.969` vs `-0.039`). `+inf` accepted too.
- Fix: widened the guard to `not math.isfinite(length_penalty) or length_penalty < 0`, mirroring the repo's finiteness sweep on `fusion.k` (#38), `telemetry.ModelPrice`, and `CostRecord` latency. Updated the existing negative-penalty test's message match and added NaN/+Inf/-Inf rejection tests plus a finite-penalty-ranks-relevant-first regression test. Red pre-fix / green post-fix. Suite 399 passed / 7 pg-skipped, ruff clean.

**Why this work, this session:** 4th issue of a multi-issue DAY run; after three core fixes (`llm-eval-harness` #85, `llm-cost-optimizer` #83, `agent-orchestration-platform` #53) the priority-tier data/loader paths were saturated, and this was the one reranker knob still on a sign-only check — a genuine deviation from the repo's own documented finiteness sweep, not a fabricated find.

**Open questions / blockers:** none.

**Next session:** `CohereReranker`'s `batch_size` / `timeout` are a separate path, not audited this session — a possible follow-up only if a concrete gap surfaces.

---
## 2026-06-24 — Issue #78: non-finite threshold silently bypassed the generator refusal gate
**Duration:** ~24 min · **Branch:** `session/2026-06-24-0335-issue-78`

- Both `TemplateGenerator.generate` and `AnthropicGenerator.generate` used `threshold` in the gate `if top < threshold:` without validating finiteness. A NaN (or -Inf) threshold made the comparison False, bypassing the gate and answering from chunks that should be refused; +Inf forced an unconditional refusal. No diagnostic.
- Added a shared `_validate_threshold` helper rejecting non-finite thresholds with a descriptive ValueError, wired into both generators. Finite negative thresholds stay valid (`_top_score` can be negative, #69). Added the missing `import math`.
- 5 new tests (parametrized NaN/±Inf, finite-negative still answers, Anthropic rejects NaN before client call). Red via `git stash`, green after. Suite 399 → 404, ruff clean.

**Why this work, this session:** rag-production-kit was the next priority-tier repo by build-sequence tie-break; the reranker/retriever/fusion/telemetry paths were saturated, so a dogfood sweep surfaced the generator's unguarded refusal threshold.

**Open questions / blockers:** none. Process note: I started editing before cutting the session branch this round — caught it at the red-check (stash showed "WIP on main"), moved the changes onto the branch, and filed the issue + plan before committing. Watch the branch-first ordering next time.

**Next session:** embedder.py / indexer.py / streaming.py remain the dogfood frontier in this repo.

---
## 2026-06-24 — Issue #80: non-finite latency corrupted the p50 metric and emitted invalid JSON
**Duration:** ~25 min · **Branch:** `session/2026-06-24-1532-issue-80`

- The public `telemetry.percentile(values, q)` validated empty input and the `q` range but not the finiteness of `values`. A non-finite `total_latency_ms` flowed into `aggregate()`, where `sorted()` put the NaN in an implementation-defined slot, so `latency_p50_ms` came back `nan` (position-dependent) and `dump_aggregate_json` serialized the bare `NaN` token — invalid JSON a strict log-tailer rejects whole. `CostRecord.build` already guards latency (#38), but direct dataclass construction (no `__post_init__`) bypasses it and `percentile` is exported on its own.
- Added a finiteness guard on `values` in `percentile()` (raise after the empty-check), matching the q-range guard and the `PhaseTimings.record`/`CostRecord.build` posture. 5 tests, red-without / green-with, full suite 409 pass / 7 Postgres-skip, ruff clean.

**Why this work, this session:** found via a Phase A dogfood sweep (targeting the less-recently-touched fusion/telemetry/streaming modules) and reproduced end-to-end; rag-production-kit was next in build sequence among the priority tier (D-009) this run.

**Open questions / blockers:** none.

**Next session:** a `CostRecord.__post_init__` finiteness guard (the data-boundary fix for direct construction) is a narrower follow-up; the `bool`-`q` coercion is a low-impact runner-up (q only ever passed internally as 0.5/0.95/0.99).

---
## 2026-06-24 — Issue #82: NaN/Inf embedding components reached pgvector unvalidated
**Duration:** ~20 min · **Branch:** `session/2026-06-24-1915-issue-82`

- `db.to_pgvector()` formatted an embedding vector with `repr(float(v))` and did no finiteness check. Both embedding entry points funnel BYO-`Embedder` output through it — the indexer write-path (`add_documents`) and the retriever query-path (`_hybrid_search`) — so a non-finite component (normalization divide-by-zero, `Inf` overflow, or a NaN-poisoned model) reached pgvector as the bare token `nan`/`inf`, surfacing either as an opaque `NaN not allowed in vector` error far from the embedder seam or as silent dense-channel ordering corruption on a tolerant build.
- Validated finiteness in `to_pgvector` itself (the single chokepoint both paths share), raising a `ValueError` that names the offending index. Added the first dedicated `to_pgvector` tests (5). Full suite green locally (pg-integration skips without a live DB), ruff clean.

**Why this work, this session:** the #80 session close explicitly named embedder/indexer as the next dogfood frontier; this is the direct rag-kit sibling of the `llm-cost-optimizer` `_validate_embedding` fix (#88) that was merged in this same run's Phase A review pass. rag-production-kit is in the D-009 priority tier.

**Open questions / blockers:** none.

**Next session:** empty-vector / dimension-mismatch validation at `to_pgvector` is a possible narrow follow-up, but pgvector's own dimension check already surfaces it clearly; streaming.py remains on the dogfood frontier.

---
## 2026-06-25 — Issue #84: deterministic RRF tie-breaking
**Duration:** ~20 min · **Branch:** `session/2026-06-25-1921-issue-84`

- `reciprocal_rank_fusion` sorted by fused score alone, so tied docs fell back to `scores` dict insertion order — which depends on the incidental order methods appear in the `rankings` mapping and the order doc ids appear within each list. RRF ties are common (`1/(k+rank)` sums collide for any symmetric rank configuration), so the same rankings could produce a different top-k purely from how the caller ordered the methods. For a production retriever feeding top-k into an LLM, that's a reproducibility bug.
- Added a doc-id-ascending secondary sort key (`key=lambda row: (-row[1], row[0])`). Same class as the chunking-strategies-lab cosine-tie fix (#69) merged earlier this run. 4 red-green tests (permutation-invariance and within-method-order fail without the fix; the other two pass coincidentally because their tie data already aligns with insertion order). Full suite 420 passed / 7 skipped, ruff clean.

**Why this work, this session:** rag-production-kit was the next priority-tier repo in build sequence this multi-issue day session and had zero open issues; dogfooding the fusion math surfaced a real, reachable determinism bug in the same tie-break class the portfolio just fixed elsewhere.

**Open questions / blockers:** none.

**Next session:** rag-production-kit has no open issues again; dogfood another core module (reranker/retriever/streaming) for the next edge-case fix.

## 2026-06-26 — Issue #86: guard CohereReranker relevance_score finiteness
**Duration:** ~20 min · **Branch:** session/2026-06-26-0327-issue-86

- `CohereReranker.rerank` used the Cohere API's `relevance_score` with no finiteness check. The API is an external, uncontrolled source — a malformed/erroring response can return NaN/Inf, which flows into `rerank_score` → `generator._top_score`'s `max()` → the refusal gate `top < threshold`. `NaN < threshold` is `False`, so the generator answers from chunks it should have refused.
- `_validate_threshold` (#78) already guards the operator-supplied-threshold half of this gate; this guards the API-supplied-score half, matching the #80/#82 external-value finiteness guards. `LexicalOverlapReranker` scores are finite by construction (#75), so only the Cohere path was exposed.
- Reject at the merge seam with a `ValueError` naming the source; 4 tests via the existing `_FakeCohereClient` scaffold. Full suite + ruff green.

**Why this work, this session:** Surfaced by a Phase A dogfood Explore agent and hand-verified before filing; closes the last unguarded operand of the refusal gate.

**Open questions / blockers:** none. A parallel dogfood flagged `vector-search-at-scale`'s `BenchmarkResult` lacking a `__post_init__` finiteness guard (low reachability — `ingest_seconds==0` basically never occurs with `perf_counter`); deferred as a possible low-pri follow-up.

**Next session:** rag-production-kit refusal gate is now fully guarded on both operands.

## 2026-06-26 — Issue #88: citation gate tolerates incidental whitespace in [cite:...] markers
**Duration:** ~30 min · **Branch:** `session/2026-06-26-2006-issue-88`

- `enforce_citations` matched `[cite:<id>]` and looked the captured id up without stripping. The LLM (`AnthropicGenerator`) path routinely emits incidental spaces — `[cite: doc1]`, `[cite:doc1 ]` — so the padded id mismatched the real `external_id`, read as a *dangling* citation, and a fully-grounded, correctly-cited answer was thrown away as `unparseable_output`. That's the worst RAG failure mode: a right answer surfaced as a refusal over a cosmetic quirk.
- Fixed by stripping the captured id before the `allowed` lookup and before keying the `seen` dedup map. Strictly more lenient and can't create a false-accept: a genuinely-unknown id still misses `allowed`, and corpus external_ids never carry leading/trailing whitespace. 7 new tests (4 parametrized whitespace markers, dedupe-across-variants, padded-unknown-still-dangling). Suite 423 → 430, ruff clean.

**Why this work, this session:** third repo of a multi-issue DAY run; rag-production-kit is priority-tier and ~15h stale. With no open backlog, a Phase A code-read of the headline citation-enforcement feature surfaced a real false-refusal path on the production LLM output, not just the hermetic template path.

**Open questions / blockers:** none.

**Next session:** citation-id matching now tolerates the common formatting variance; internal-whitespace ids (`[cite:doc 1]`) remain strict by design (a real internal space is a distinct external_id).

## 2026-06-26 — Issue #90: Reranker length penalty overriding relevance
**Duration:** ~25 min · **Branch:** `session/2026-06-26-2330-issue-90`

- `LexicalOverlapReranker` scored candidates as `overlap - length_penalty * len(c.text)`. `overlap` is bounded in `[0, 1]`, but the penalty grew unbounded with raw character count, so at realistic chunk sizes (hundreds of chars) it routinely exceeded the gap between distinct overlap levels — a less-relevant short chunk outranked a more-relevant long one. That contradicts the class's documented "the penalty is only a tie-breaker" contract. Reproduced: for a 4-token query, a chunk with overlap 0.5 (~480 chars) was demoted below a chunk with overlap 0.25 (21 chars).
- Fixed by bounding the length factor to `[0, 1)` via `len/(len+1)`, so `penalty ∈ [0, length_penalty)` — below the smallest overlap quantum for a tiny coefficient. `length_penalty=0.0` still yields `score == overlap`, and equal-overlap ties still break toward shorter (the factor is monotonic in length), but a genuine overlap difference can no longer be flipped. 2 regression tests; suite 430 → 432, ruff clean.

**Why this work, this session:** third issue of a multi-issue DAY run. After llm-eval-harness #105 and llm-cost-optimizer #98 I rotated to the next priority-tier repo in build sequence (rag-production-kit), which had no open backlog, so I dogfooded it with an Explore agent and filed #90 from a reproduced finding. The existing tie-break test only used equal-overlap chunks, so it never caught a penalty that overrides a real overlap difference.

**Open questions / blockers:** none.

**Next session:** three dogfood runners-up remain unfiled — `split_sentences` fractures abbreviations (false `unparseable_output` refusal), `_CITE_PATTERN` rejects external_ids containing `]`, and `PhaseTimings.summary` reports only p50/p95 while `telemetry.Aggregate` adds p99. File individually if a session needs small work here.

## 2026-06-27 — Issue #92: rewriter leaks the "Then" connective before punctuation
**Duration:** ~20 min · **Branch:** `session/2026-06-27-0324-issue-92`

- `_split_then` splits a sequential query on `_THEN_SPLIT` (lookahead `then\b` — a *word boundary*), but the per-part cleanup only stripped the connective when it was followed by a literal space (`startswith("then ")`). So `Then, ...`, `Then; ...`, `Then- ...` all split correctly but **leaked** the connective into the sub-query, contradicting the docstring and polluting the downstream BM25/dense retrieval query. Reproduced on main: `_split_then("Do A. Then, do B.")` → `['Do A.', 'Then, do B.']`.
- Fixed with `_THEN_PREFIX = re.compile(r"^then\b\W*", re.IGNORECASE)` and `s = _THEN_PREFIX.sub("", s)`, so the cleanup mirrors exactly what the split fires on. `then\b` leaves content words like "thence" untouched (no boundary), consistent with the split. Added 3 regression tests (end-to-end punctuated connectives, direct `_split_then` leak cases, and a "thence" no-false-split guard). Suite 431 → 435, ruff clean.

**Why this work, this session:** second issue of a multi-issue NIGHT run. A parallel dogfood agent surfaced this as a "borderline lead" it declined to promote (calling it heuristic-quality), but it is a genuine docstring-vs-behavior contract mismatch with a clean, minimal fix — worth closing.

**Open questions / blockers:** none.

**Next session:** the `then` connective cleanup now matches its split semantics; broader connective vocabulary ("next", "after that", "finally") remains intentionally out of scope.

## 2026-06-27 — Issue #94: Rewriter 'and' split emitted a malformed double terminator
**Duration:** ~15 min · **Branch:** `session/2026-06-27-1923-issue-94`

- The multi-question `and` decomposition re-appended `?` only when a conjunct didn't already end in `?`, so a question-like conjunct ending in `.` or `!` (e.g. "What is the price! and is it worth it?") got a `?` stacked on top → `What is the price!?`, breaking the documented well-formed-question contract.
- Fixed with `s.rstrip("?.!") + "?"` (idempotent on a lone `?`; leaves a decimal like `3.5` untouched). Added two lock tests — both `.`/`!` conjuncts and a decimal-not-mangled guard; the double-terminator test fails on the pre-fix code. Same class as the just-merged #93 `Then`-connective fix.

**Why this work, this session:** second issue of a multi-issue DAY run; surfaced alongside llm-cost-optimizer #102 by the same Phase A priority-tier dogfood sweep.

**Open questions / blockers:** none. Severity is low (trailing punctuation is ignored downstream by `plainto_tsquery`/embedding).

**Next session:** continue the multi-issue loop if time remains.

## 2026-06-28 — Issue #96: `_THEN_SPLIT` was not case-insensitive despite its docstring
**Duration:** ~20 min · **Branch:** `session/2026-06-28-1931-issue-96`

- `_THEN_SPLIT` drives the sequential-step rewrite (`"X. Then Y."` → two sub-queries) and its docstring claims a case-insensitive `"Then "` match, but the pattern enumerated `Then|then` literally with no `re.IGNORECASE`. All-caps / mixed-case connectives (`"THEN"`, `"ThEn"`) silently returned `no_decomposition`. The tell was an internal inconsistency: every sibling pattern (`_THEN_PREFIX`, `_COMPARE_RE`, `_AND_SPLIT_RE`) already had the flag — only the split omitted it. Reproduced firsthand before filing.
- Fixed by `re.compile(r"(?<=[.!?])\s+(?=then\b)", re.IGNORECASE)` and dropping the redundant alternation. The downstream `_THEN_PREFIX` strip is already case-insensitive, so any casing is cleaned once the split fires; the `then\b` boundary is unchanged so `"thence"` still doesn't false-split (#92 preserved). Added end-to-end + unit regression tests; suite 437 → 439 passed (7 Postgres skips), ruff clean.

**Why this work, this session:** third substantive issue of a multi-issue DAY run, rotating to a fresh priority-tier repo each iteration (after #116 in llm-eval-harness and #104 in llm-cost-optimizer) to avoid same-repo append-only MEMORY conflicts. rag-production-kit had zero open issues, so a Phase A dogfood sweep surfaced this. Two weaker dogfood findings deferred (generator cite-marker-after-terminator false refusal; missing `CohereReranker.batch_size` guard).

**Open questions / blockers:** none.

**Next session:** continue the loop if time remains.

## 2026-06-28 — Issue #98: `rerank_delta_ndcg` reported displacement > 1.0 on duplicate ids
**Duration:** ~20 min · **Branch:** `session/2026-06-28-2317-issue-98`

- A duplicated `external_id` in a ranking pushed `ndcg_displacement` past its documented `1.0` ceiling (1.34 for a tripled top id): `rel` is keyed by id and the ideal is `dcg(before_list)` over the *distinct* `before` order, so a repeated id in `after` re-adds its full relevance into the actual DCG while the ideal stays put — silently-wrong telemetry that would read as "the reranker improved beyond the input ideal," which is impossible. A duplicate in `before` instead double-counts the ideal.
- Fixed with a distinct-id guard that raises `ValueError` (matching the module's existing fail-loud seams on `k`, `length_penalty`, and the Cohere non-finite score), since a valid ranking is a set of distinct ids and a duplicate signals a caller bug worth surfacing. 7 tests added (dup-in-after / dup-in-before raise; a parametrized [0,1] invariant lock over distinct-id permutations). Suite 439 → 446, ruff check + format clean.

**Why this work, this session:** first substantive issue of a multi-issue DAY run. Phase A merged 5 clean PRs across 5 repos and the audit was clean; the only priority-tier stale repo (nextjs-streaming-ai-patterns) had nothing but an interactive JT-bound demo-capture issue, so I fell through to the saturated-portfolio dogfood→issue→PR pattern on priority-tier repos.

**Open questions / blockers:** none.

**Next session:** continue the loop — rotate to another priority-tier repo. Two deferred findings from session #96 remain candidates: generator citation-marker-after-terminator false refusal (med), and CohereReranker batch_size missing positive-int guard (low).

## 2026-06-29 — Issue #100: recall_at_5 docstring said binary, but it's fractional recall@k
**Duration:** ~14 min · **Branch:** `session/2026-06-29-0330-issue-new`

- The `evals/run_eval.py` module docstring described `recall_at_5` as binary — "per-row 1.0 iff every gold chunk id appears in the top-5; 0.0 otherwise" — but `_score_recall_at_5` computes fractional recall@k (`len(hits)/len(gold_ids)`). A half-hit scores 0.5, the intended and already-tested behavior (`test_score_recall_at_5_partial_credit`). The binary wording also contradicted the conventional recall@k definition and the sibling `correctness` suite's correct "fraction" framing.
- Rewrote the docstring bullet to describe fractional recall@k (incl. the empty-gold → 0.0 edge) and added an inline comment at the score site cross-referencing the locking test. `faithfulness` (genuinely binary) and `correctness` (already "fraction") were correct and untouched. No behavior change.

**Why this work, this session:** third issue of the night run. After the priority-tier and 36h-stale repos were exhausted/blocked, a parallel audit subagent swept rag-production-kit, found no logic bug (mature, 445 passing), and surfaced this single doc-contract drift — same class as python-async #68.

**Open questions / blockers:** none.

**Next session:** eval-metric docstrings now match the shipped fractional/binary semantics; recall@k partial-credit remains locked by its test.

## 2026-06-29 — Issue #102: CohereReranker construction args unguarded — `batch_size<=0` silently dropped all candidates
**Duration:** ~25 min · **Branch:** `session/2026-06-29-2325-issue-102`

- `CohereReranker.__init__` chunks candidates via `range(0, n, self.batch_size)`, so a non-positive `batch_size` makes that range empty and `rerank()` silently returns `[]` — every candidate dropped, the Cohere API never called, no error. The `batch_size or DEFAULT` idiom additionally swallowed an explicit `0` into the default `100`, masking operator error. Both were unreachable to guard because the validation sat *after* `import cohere`, so they only bit when the optional extra was installed (production). This is the twice-deferred #96/#98 finding ("batch_size missing positive-int guard … candidate for a future loop").
- Reproduced the silent loss firsthand without the cohere extra, via the module's own `__new__`-bypass test pattern: `batch_size=-1` → `rerank` returned `[]` (len 0), `client.rerank` calls = 0, 5 candidates in / 0 out / no error.
- Fixed by moving construction-arg validation to the top of `__init__`, before `import cohere`: reject non-`int`/`bool`/`<=0` `batch_size` (mirroring the `k` guard) and non-finite/`<=0` `timeout_s` (mirroring `length_penalty`), with `None` still meaning "use the default" (explicit `is None` check replaces the `or` idiom so `0` is rejected, not masked). A bad value now fails loud with a clear `ValueError` at construction even without the extra installed. 19 lock tests (bad `batch_size` ×7, bad `timeout_s` ×7, valid/None fall-through-to-`ImportError` ×5), hermetic because the guard precedes the import; rejection tests confirmed failing on pre-fix code. Suite 446 → 465, ruff clean.

**Why this work, this session:** second substantive issue of a multi-issue DAY run (after `llm-eval-harness` #122). Rotated to priority-tier `rag-production-kit`; a dogfood hunter found the repo otherwise clean but surfaced this real silent-wrong sibling-gap it couldn't reproduce itself (no cohere extra) — already a tracked #96/#98 deferred item.

**Open questions / blockers:** the generator citation-marker-after-terminator false-refusal finding (#96/#98) is still deferred — contract-ambiguous, needs a JT call on the marker-placement contract.

**Next session:** continue the loop on another repo to avoid same-repo append-only MEMORY conflicts; portfolio remains saturated.

## 2026-06-30 — Issue #104: ModelPrice.cost token guard was sign-only — NaN tokens → invalid JSON in the dashboard aggregate
**Duration:** ~20 min · **Branch:** `session/2026-06-30-0324-issue-104`

- `ModelPrice.cost` (`telemetry.py:71`) guarded token counts sign-only (`prompt_tokens < 0 or completion_tokens < 0`). A `NaN` slipped through (`NaN < 0` is `False`), and `float`/`bool` slipped through (no type check). The `NaN` then propagated `NaN * rate / 1_000_000` → `prompt_usd` → `CostRecord.total_usd` → `aggregate().total_usd`, and `dump_aggregate_json` serialized it as the bare token `NaN` — invalid JSON that a strict log-tailer rejects whole. The rate fields were already finiteness-tightened (#38) and percentile (#80), but this token-count seam was missed; `CostRecord.build` only finite-checks latency and delegates tokens to `cost()`, so there was no upstream backstop.
- Fixed by tightening the guard to non-negative `int` (rejecting `NaN/inf/float/bool`), mirroring the module's `dim`/`max_chunks`/`k` int contracts and keeping the `"non-negative"` substring so the existing negative-token test still matches. Guarding in `cost()` covers both direct callers and the `build` path.
- Parametrized lock test (`nan/inf/-inf/1.0/True` × prompt/completion) plus a valid-int over-rejection guard, confirmed failing pre-fix via `git stash`. Suite 474 → 476, ruff clean (split a compound assert per PT018).

**Why this work, this session:** fourth issue of a NIGHT multi-issue run; a dogfood hunter surfaced this in priority-tier `rag-production-kit`, reproduced firsthand before acting. Extends the #38/#80 finiteness sweep to its last seam.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop.

## 2026-06-30 — Issue #106: `to_sse` emitted `NaN`/`Infinity` (invalid JSON), breaking the browser EventSource frame
**Duration:** ~20 min · **Branch:** `session/2026-06-30-1530-issue-106`

- `to_sse` (`streaming.py:342`) serialized payloads with `json.dumps(..., default=str)`. `default=str` rescues non-serializable *objects* but never floats, so the C encoder's default `allow_nan=True` emitted the bare tokens `NaN`/`Infinity`/`-Infinity` — invalid JSON. A browser's `EventSource` runs `JSON.parse` on the `data:` line and rejects the whole frame, silently breaking the stream. Reachable via free-form caller `metadata` (flows verbatim through `_chunk_to_event`) or a reranker's `rerank_score`. Reproduced firsthand.
- Fixed with a small recursive `_json_safe(obj)` that maps non-finite floats to `None` (walking dict/list/tuple) applied before `json.dumps` — parity with JS `JSON.stringify(NaN)`/`JSON.stringify(Infinity)` (both → `null`), keeping the documented "keep streaming alive, don't raise" `to_sse` contract. Scope is `to_sse` only; non-serializable objects still fall through to `default=str`.
- +8 tests (nested non-finite in metadata, top-level score + list item, `_json_safe` unit, finite over-rejection guard). Inverse safety net: reverting only the `to_sse` dumps line (helper kept) fails the metadata/score cases pre-fix. Suite 476 → 484 (7 PG-skipped), ruff clean.

**Why this work, this session:** third issue of a DAY multi-issue run; `rag-production-kit` had **zero open issues**, so dogfood-and-file (Phase B step 5). Read `streaming.py` myself while an Explore hunter scanned the other modules in parallel — it independently confirmed the `to_sse` finding and surfaced a sibling (filed as **#108**: `CostRecord.build` guards `total_latency_ms` but not `per_phase_ms` values → invalid JSON in the telemetry store). Left #108 for a future session to avoid a same-repo append-only MEMORY conflict with this PR. Picked rag-production-kit per the priority-tier build sequence after llm-eval-harness (#126) and llm-cost-optimizer (#114), both shipped earlier this run.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop on another repo (chunking-strategies-lab next in the priority-tier build sequence); #108 awaits #107 merging first.

## 2026-06-30 — Issue #108: CostRecord.build guarded total_latency_ms but not per_phase_ms values → invalid JSON in the telemetry store
**Duration:** ~20 min · **Branch:** `session/2026-06-30-1933-issue-108`

- `CostRecord.build` (`rag_kit/telemetry.py`) validated `total_latency_ms` for finiteness (#38) but never checked the `per_phase_ms` *values*. A non-finite phase value reached `TelemetryStore.record`, which persists the map with `json.dumps(... allow_nan=True)` — writing the bare token `NaN`/`Infinity` (invalid JSON). `since()` then catches the `JSONDecodeError` on read-back and swallows the whole row's phases to `{}`, silently dropping the data. Same "no invalid JSON in a serialization sink" class as the `to_sse` fix (#106/#107), but the correct chokepoint here is ingestion — exactly where `total_latency_ms` is already guarded.
- Fixed by extending the latency contract to each per-phase value: reject NaN/±Inf, negative, non-numeric, and `bool` (an `int` subclass), raising `ValueError` that names the offending phase, placed right after the existing latency guard. +8 tests: parametrized NaN/+Inf/-Inf, a negative value, and non-numeric `str`/`None`/`bool` — each naming the phase and confirmed failing pre-fix (stash-and-rerun); plus a strict-JSON lock that a finite map persists with no `NaN`/`Infinity` tokens (raw SQLite column read through `json.loads(..., parse_constant=raise)`). Suite 484 → 492 (7 PG-skipped), ruff clean.

**Why this work, this session:** second issue of a DAY multi-issue run (after closing nextjs-streaming-ai-patterns #70). #108 was the followup filed during the #106 dogfood; it became actionable once #107 merged in this run's Phase A. Picked per the rule-3 tie-break (priority-tier, med-priority) after llm-cost-optimizer #97 fell through as a `decision-revisit` one-way blocker (D-007) needing JT.

**Open questions / blockers:** none — ready for review.

**Next session:** the read-path `since()` silent `JSONDecodeError`→`{}` swallow is now unreachable from clean ingestion but remains a latent read-side gap if a row is corrupted out-of-band — a candidate followup. Continue the loop.

## 2026-07-01 — Issue #110: split_sentences split on abbreviations, falsely refusing fully-cited answers
**Duration:** ~30 min · **Branch:** `session/2026-07-01-1915-issue-110`

- The citation enforcer's sentence splitter (`split_sentences`) treated every period-then-space as a sentence boundary, so any common abbreviation — `Dr.`, `Mr.`, `U.S.`, `e.g.`, `Inc.`, `vs.` — stranded a claim-less leading fragment (`"Dr."`). That fragment has alphanumeric content, survived the claim-less-fragment filter, and then `enforce_citations` demanded its own `[cite:...]` marker; the marker sits on the *real* sentence, so a fully-grounded, correctly-cited LLM answer was falsely refused as `unparseable_output`. Reproduced firsthand before filing (`"Dr. Smith discovered penicillin [cite:A]."` → `['Dr.', 'Smith discovered penicillin [cite:A].']`).
- Fixed with an abbreviation-aware merge pass: after the regex split, a fragment is re-joined with the next when it ends in a curated abbreviation or a single-letter initial. Deliberately lenient and documented — a genuine sentence ending in `Dr.`/`U.S.` is vanishingly rare, and the rare over-merge is far cheaper than refusing every answer that mentions an abbreviation. Also cleans up `TemplateGenerator`'s per-chunk rendering. +10 tests (each abbreviation family, single initial, multi-abbreviation, an over-merge/numeric-marker guard, and an end-to-end no-false-refusal regression); suite 502 pass / 7 skip, ruff clean. Inverse safety net confirmed via `git stash`.

**Why this work, this session:** first issue of the DAY run. `rag-production-kit` was the stalest priority-tier repo (20h) and earliest in the build sequence; with zero open issues, two parallel dogfood hunters drove the work. This bug was the higher-impact of two real finds — it defeats the repo's headline citation-enforcement guarantee on ordinary prose.

**Open questions / blockers:** none — PR #112 ready for review.

**Next session:** #111 (priority:low) tracks the second, lower-impact find — non-ASCII sentence terminators (`？！。؟`) leaving a doubled terminator in `TemplateRewriter`'s "and"-split. Continue the loop.

## 2026-07-02 — Issue #111: non-ASCII sentence terminators left a doubled terminator
**Duration:** ~20 min · **Branch:** `session/2026-07-02-0311-issue-111`

- `TemplateRewriter`'s "and"-split re-appends a canonical `?` to each conjunct after stripping the trailing terminator, but the strip set (`rstrip("?.!")`) was ASCII-only. A conjunct ending in a full-width `？`/`！`, ideographic `。`, or Arabic `؟` (common CJK/Arabic IME input) kept its terminator and got a `?` stacked on top — e.g. `"where did they work？?"`. Fixed with a module-level `_TERMINATORS = "?.!？！؟。"` used at both strip sites, extending the #94 well-formed-question contract to non-ASCII enders.
- Reproduced firsthand before and after (all four enders); +5 tests (4-param non-ASCII well-formedness + an internal-char-untouched guard). Inverse safety net: the 4 parametrized tests fail pre-fix. Suite 502 → 507, ruff + format clean.

**Why this work, this session:** first issue of the NIGHT run. #111 was the only actionable, non-blocked, non-demo open issue across all 12 repos — filed as a followup by the prior session's dogfood hunt. The portfolio is deeply saturated, so a pre-reproduced tracked bug was the highest-value pick.

**Open questions / blockers:** none — PR ready for review.

**Next session:** continue the loop.

## 2026-07-02 — Issue #114: bench_streaming.py had no --k/--n validation (traceback on --k 0, silent empty run on --n 0)
**Duration:** ~20 min · **Branch:** `session/2026-07-02-2348-bench-streaming-argval`

- `scripts/bench_streaming.py::main` had no CLI input validation, unlike its sibling `scripts/bench_rewriter.py` (which already does `parser.error("--k must be positive")`). So `--k 0` surfaced `StreamingPipeline.run`'s `ValueError` as a **raw traceback** (it raises before the pipeline's own try/except, so it escaped `main()`), and `--n 0`/negative **silently exited 0** with an all-zero four-phase table that reads as a real run. Reproduced both firsthand.
- **Fix:** added `if args.n <= 0: ap.error("--n must be positive")` and the same for `--k`, right after `parse_args()` — mirroring the sibling. `ap.error(...)` prints usage + message to stderr and exits 2. +5 subprocess regression tests (4 parametrized zero/negative `--k`/`--n` → exit 2, clean message, no traceback, no table; 1 smallest-valid `--n 1 --k 1` still runs); all 4 nonpositive tests fail pre-fix. Suite 507 → 512, ruff + format clean.

**Why this work, this session:** third issue of a DAY run. After shipping llm-cost-optimizer #120 and mcp-server-cookbook #78, the portfolio was comprehensively freshly-hunted (5 clean dogfood hunts this run + prior-run hunts cover all 12 repos). Both earlier bugs this session lived in *peripheral tooling*, so I ran a peripheral-focused hunt on rag-production-kit (prior run hunted its core clean 5h ago); this `--k`/`--n` parity gap was the one reproducible peripheral defect. A consistency/robustness fix, not a wrong-output-on-valid-input bug — shipped because two sibling bench scripts handling the same flag differently (one clean error, one traceback) is a real operator-facing defect with a clear in-repo precedent.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop. Portfolio remains saturated; peripheral/tooling surfaces are where the remaining small defects live.

## 2026-07-03 — Issue #116: bench_rewriter._print_md left the query cell's `|` unescaped (GFM table corruption)
**Duration:** ~20 min · **Branch:** `session/2026-07-03-0329-issue-116`

- `_print_md` (`scripts/bench_rewriter.py`) interpolated the free-form `r.query` into a GFM table cell wrapped in backticks but **without escaping `|`**. Backticks don't protect a literal pipe — GFM splits table cells on unescaped pipes before parsing inline-code spans — so a query with a pipe injected a spurious column (5 cells vs. the 4-column header). Reproduced firsthand (`compare cats | dogs` → 5 cells).
- **Fix:** `query = r.query.replace("|", "\\|")` before the f-string, mirroring the four sibling emitters already fixed (`comment._row_to_md` #130, `calibration.render_report` #134, `aggregate_markdown` #79, `run_matrix._render_summary` #100). +2 regression tests (piped query → exactly 4 GFM cells; pipe-free output unchanged). Latent today — the 8 shipped queries are pipe-free, so the README snapshot is byte-identical. Suite 512 → 514.

**Why this work, this session:** third issue of a NIGHT run. After five dogfood core-hunts (llm-eval-harness hit → #138; chunking, vector-search, agent-orchestration, python-async all clean), I ran a targeted direct grep for the recurring GFM pipe-escaping class across every table emitter in all 12 repos. Four were already escaped (#130/#134/#79/#100); this `_print_md` emitter was the one miss.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop. Portfolio is deeply saturated; remaining open work is JT-blocked decision-revisits and operator-verification demos.

## 2026-07-03 — Issue #118: symbol-resolution doc-lock (propagates portfolio-ops #55) (~20 min)

**What got done.** Second per-repo propagation of the portfolio-ops #55 symbol-resolution lock (after llm-eval-harness #140). Added `test_doc_symbol_refs_resolve` to `tests/test_architecture_doc.py`: fully-qualified `rag_kit.<module>.<symbol>` refs (`io_utils.atomic_write_text`) resolved via importlib+`hasattr` (the #71 shape), and multi-word CamelCase public types (`HashEmbedder`, `CohereReranker`, `UnknownModelError`, …) checked against the `rag_kit` public surface. Firsthand-verified that the doc's `RunResult` token is **eval-harness's** type (evals-pipeline section), not rag_kit drift — rag_kit ships `RetrievalResult`/`RewriteResult`. Added a hard-pinned `EXTERNAL_SYMBOLS = ("RunResult",)` allowlist, a hard-pin test, and a shadow test that fails if an allow-listed name later appears in the rag_kit surface. Inverse-verified both drift styles are flagged and `RunResult` stays exempt. Suite 514 → 517, ruff clean.

**Why this work, this session:** fourth issue of the DAY run. After llm-eval-harness #140 shipped the first propagation, continued the systemic #55 effort to a second priority-tier repo. The key lesson: this propagation is genuinely per-repo — emb-shootout #71 is fully-qualified, llm-eval #140 is bare-submodule + bare-CamelCase, rag #118 is fully-qualified + CamelCase-with-external-allowlist. TS repos will need an exported-name check, not importlib.

**Open questions / blockers:** none — ready for review.

**Next session:** continue #55 propagation (llm-cost-optimizer, chunking, prompt-regression-suite, vector-search-at-scale, agent-orchestration-platform, mcp-server-cookbook; TS: nextjs, ai-app). Remaining non-propagation work stays JT-blocked.

## 2026-07-06 — Issue #120: CI gap for the Next.js demo
**Duration:** ~20 min · **Branch:** `session/2026-07-06-1515-issue-120`

- The Next.js demo (`demo/nextjs`) ships a Vitest suite (`corpus.test.ts`, `stream-route.test.ts` — 13 tests exercising corpus retrieval and the SSE `/api/stream` protocol), but `ci.yml` defined only Python jobs (ruff + pytest). No `npm`/`node` step ran anywhere, so a demo regression would pass CI silently.
- Added a `nextjs-demo` job: `setup-node@v4` (node 20, matching `engines.node >=20`), npm cache on the lockfile, `npm ci`, `npm run typecheck`, `npm test`. Excluded `next lint` (no ESLint config → interactive, not CI-safe) and `next build` (out of scope).
- Verified locally (`typecheck` exit 0, `npm test` 13 passed) before pushing.

**Why this work, this session:** Found via a cross-repo CI-coverage lens sweep after the portfolio's static issue queue was exhausted (all remaining issues JT-gated or headless-demo). Same enforcement-gap class as mcp-server-cookbook#90; both were multi-language repos with a second stack not wired into CI.

**Open questions / blockers:** none.

**Next session:** The CI-coverage lens is now swept across all 12 repos — only these 2 gaps existed (both multi-stack repos); the other 10 single-stack repos are clean. Don't re-sweep. Remaining open issues are JT-gated decision-revisits or headless demo captures.

## 2026-07-07 — Issue #122: Dashboard omits the documented p99 latency tile
**Duration:** ~20 min · **Branch:** `session/2026-07-07-1522-issue-122`

- The served telemetry dashboard rendered only p50 + p95 tiles, but `README.md:80` and `docs/architecture.md:234` both promise p50/p95/p99. `Aggregate` already computes `latency_p99_ms`; the render just dropped it. Reproduced firsthand on clean main (`p99 in html: False`).
- Added a p99 tile next to p95 (no fabricated number — p99 is computed) and widened the CSS grid `repeat(4,1fr)` → `repeat(5,1fr)`. New lock test pins p50/p95/p99 + the 5-column grid to the rendered HTML. Full suite 524 passed / 7 skipped; ruff clean.

**Why this work, this session:** Doc-vs-code drift on the *served* dashboard HTML — a sub-lens the earlier run-shipped-example sweep (stdout reproduce) missed. Found by a parallel dogfood hunt on the non-core scripts surface, verified firsthand.

**Open questions / blockers:** none. Note: the hunt agent also regenerated `evals/current/*.json`; those were dropped, not committed (benchmark-integrity, no unilateral fixture regen).

**Next session:** bench_streaming / bench_rewriter / capture_demo / run_eval CLI all audited clean; the dashboard p99 omission was the only real non-core finding.

## 2026-07-07 — Issue #124: demo-client AbortController unmount-teardown leak
**Duration:** ~30 min · **Branch:** `session/2026-07-07-2328-issue-124` · **PR:** #125

- The Next.js demo's `demo-client.tsx` wired an `AbortController` (signal → `fetch`, stored in `abortRef`, nulled in `finally`) but **never called `.abort()`** and imported no `useEffect` — the controller was vestigial and there was no unmount cleanup. Since a browser `fetch` isn't auto-aborted on component unmount, navigating away mid-stream left the `while (true) { reader.read() }` loop doing `setState` on a detached component and held the connection open until the server finished. Fixed by adding `useEffect(() => () => abortRef.current?.abort(), [])`; this also ends server work early (aborting closes the connection → the route's next `enqueue` throws → `finally { controller.close() }`), even though the route has no explicit `cancel()` handler. Added a source-level cleanup lock test (node/vitest idiom, no jsdom) that discovers every AbortController-owning component and asserts unmount teardown. Demo suite 13 → 16, `tsc --noEmit` clean.
- Same bug class as `nextjs-streaming-ai-patterns#78` shipped earlier this run; found by pattern-matching that hit to rag's demo frontend.

**Why this work, this session:** the static issue queue is globally exhausted, so work came from fresh-lens dogfood hunts. Nine hunts ran this run across nine lens families (percentile, TTL, retry, vsas param/concurrency, python-async TaskGroup, aop HITL/trace, ai-app mock-replay, mcp security, retrieval metrics); eight came back honestly empty — the backend/logic surface is decisively saturated. The single productive axis was **frontend streaming lifecycle**, which yielded both issues this run (#78 and #124). When backend hunts go empty, pivot to React unmount-cleanup/streaming-lifecycle lenses on the two Next.js frontends.

**Open questions / blockers:** none — ready for review.

**Next in this session's loop:** the AbortController-unmount lens is now swept on both frontend surfaces (nextjs 4 clients, rag demo 1 client). Continue only if a genuinely fresh lens surfaces; otherwise stop cleanly within the DAY 2–4 target (2 shipped).

## 2026-07-08 — Issue #126: citation-enforcement bypass via lone-capital-letter claim endings
**Duration:** ~30 min · **Branch:** `session/2026-07-08-0336-issue-126`

- `_ends_with_abbreviation` returned `True` for **any** sentence ending in a single uppercase letter. The docstring scopes that to name initials ("Dr. J. Smith"), but it also fires on common claim endings — "vitamin C.", "hepatitis B.", "grade A.", "type O." `split_sentences` then merges such a claim into the next sentence, so the first (potentially fabricated, **uncited**) claim rides on the following sentence's `[cite:...]` marker and slips past `enforce_citations`'s "every claim sentence cites a chunk" guarantee. Reproduced firsthand: `enforce_citations("This cures cancer and contains vitamin C. It improves immunity [cite:doc1].", ...)` was ACCEPTED.
- Fixed by treating a lone capital initial as a non-boundary **only in a name context** — preceded by a title abbreviation ("Dr. J.") or another single-letter initial ("J. K."). This keeps "Dr. J. Smith" merging while making "vitamin C." and the sentence-initial "Vitamin C." real boundaries, so an uncited such claim is refused. I chose this name-context discriminator over the hunter's simpler "preceding word capitalized" suggestion because the simpler one still false-merges a capitalized preceding word ("Vitamin C.", "Product C."); the name-context rule closes that too. False-refusing an ambiguous name is the safe direction; false-accepting an uncited claim (the bug) is not.
- Added split-boundary tests for the common-word endings, an end-to-end `enforce_citations` refusal test, and a name-initial preservation test. Full suite 524 → 530 passed (7 Postgres skipped), ruff clean.

**Why this work, this session:** static queue exhausted; this NIGHT run's wave-2 fresh-lens hunts (5 parallel, priority-tier-weighted) surfaced it — the citation-enforcement lens, one hit out of five (the other four — chunking recall/NDCG, leh judge calibration, lco model routing, rag reranker over-fetch — came back honestly empty).

**Open questions / blockers:** none — ready for review.

**Next session:** the "citation-enforcement sentence-boundary merge leniency" lens is swept on rag (the only repo with this citation-split construct). The #110 abbreviation-merge that prevents false-refusal of claim-less fragments is exactly what opened this false-accept when over-lenient — watch for that dual in similar guards.

## 2026-07-08 (day) — Issue #128: atomic_write_text overflow on NAME_MAX basename
**Duration:** ~20 min · **Branch:** `session/2026-07-08-1908-issue-128`

- `atomic_write_text` built its temp file with `NamedTemporaryFile(prefix=f".{target.name}.", ...)`, prepending the **full** target basename. For a basename at/near the 255-byte `NAME_MAX` limit — a name the filesystem accepts and `Path.write_text` writes fine — the derived temp name overflowed and raised `OSError: [Errno 63] File name too long`. Reproduced firsthand on clean `main` before touching code.
- Fixed with a `_cap_base_for_temp` helper that caps the basename's byte contribution to the temp prefix at 200 bytes, trimming on a char boundary so multibyte names are never split mid-codepoint. This mirrors the `mcp-server-cookbook#96` TS fix exactly (byte-budgeted, not the char-slice `name[:200]` the issue sketched). Uniqueness still comes from `NamedTemporaryFile`'s random component; the truncated base is cosmetic. Added a 255-byte NAME_MAX test (with a plain-write precondition probe) and a 305-byte multibyte test. Full suite 530 → 532 passed, 7 Postgres skipped, ruff clean.

**Why this work, this session:** for once the work came off the static queue — #128 is a real `priority:low` bug I filed last night as a deferred sibling of the client-reachable mcp#96 (which was fixed). The `priority:high` queue is still globally exhausted across all 13 repos, but a real filed bug in a priority-tier repo with a proven fix shape beats manufacturing a fresh dogfood hunt.

**Open questions / blockers:** none — ready for review. The leh/lco/prs sibling helpers share the shape but take operator-controlled paths and are tracked as a class; no churn PRs there.

**Next in this session's loop:** continue the DAY 2–4 target with a fresh-lens dogfood hunt or another static item if one surfaces.

---

## 2026-07-09 — Issue #130: citation-enforcement bypass via the "no" abbreviation
**Duration:** ~35 min · **Branch:** `session/2026-07-09-0345-issue-130` · **PR:** #131

- `split_sentences` merged a claim sentence ending in a listed abbreviation into the next sentence. For the numeric-reference abbreviations — chiefly `no`, which is also a common English word that ends a claim — an uncited claim ("The answer is no.") merged into the following cited sentence and rode on its `[cite:...]` marker, so `enforce_citations` never demanded a citation for it. Same false-accept class #126 fixed for the lone-capital-letter path ("vitamin C."); the capital path was made safe but the word-abbreviation path still false-accepted.
- Fix: `_ends_with_abbreviation` now takes the following fragment; `no`/`vol`/`fig`/`eq`/`pp` are non-boundaries only when a digit follows (the "No. 5" numeric sense). The word sense stays a real boundary — the safe false-refuse direction per #126. Left `co`/`st`/`al` under the existing leniency (proper-noun context; gating would false-refuse "Acme Co."/"et al.").
- Reproduced firsthand on clean main; 3 regression tests added. Full suite 538 passed / 7 PG-skipped; ruff clean.

**Why this work, this session:** Static queue globally exhausted; rag-production-kit is priority-tier. Found by my own inline read of the citation-enforcement code (the rag#126 citation-merge lens stays productive here) while three parallel dogfood agents swept python-async / aop / mcp-cookbook.

**Open questions / blockers:** none.

**Next session:** citation-merge word-sense-collision lens — check other repos' sentence splitters for the same ambiguous-token class (an abbreviation that is also a common claim-ending word).

## 2026-07-09 — Issue #132: compare-split doubled-terminator sub-queries
**Duration:** ~20 min · **Branch:** `session/2026-07-09-1552-issue-132` · **PR:** #133

- `TemplateRewriter`'s `compare X with Y` decomposition synthesized sub-queries without stripping a trailing sentence terminator, so `"Compare Python with Java."` produced the malformed `"What is Java.?"` (and `!` / non-ASCII enders likewise). #94/#113 fixed this for the sibling `and`-split seam but never touched the compare seam.
- Applied `rstrip(_TERMINATORS)` to both entities in `_split_compare`, mirroring the `and`-split fix; internal decimals preserved. 6 regression tests mirroring the `and`-split terminator tests, all failing pre-fix. Full suite 544 pass, ruff clean.

**Why this work, this session:** found via the sibling-branch-incomplete-fix meta-lens — the fourth hit of this run via that lens (after aop#99, nextjs#80, leh#156); reproduced firsthand via the public rewriter API before fixing.

**Open questions / blockers:** none — ready for review.

**Next session:** the terminator-stripping class is now swept on both rewriter seams (and-split #94/#113 + compare-split #132). The then-split and looks-like-question paths don't re-append a canonical `?`, so they don't carry this class.

## 2026-07-10 — Issue #134: dashboard /json non-finite egress guard (~25 min, night)

**What got done.** The telemetry dashboard's `/json` endpoint serialized `per_phase_ms` with `json.dumps` (default `allow_nan=True`), so a non-finite phase value emitted the bare tokens `NaN` / `Infinity` — invalid JSON that a browser's `fetch().then(r => r.json())` rejects wholesale, blanking the dashboard. `CostRecord` has no `__post_init__` (only `ModelPrice` does), so a record constructed directly (a documented public API) bypasses `build`'s #108 finiteness guard; `total_usd`/`total_latency_ms` are incidentally protected by SQLite `NOT NULL`, but `per_phase_ms` is a JSON text blob and sails through to the `/json` egress. Verified firsthand. This is the egress seam missed in the repo-wide non-finite-at-the-seam sweep (#81 percentile, #82 to_pgvector, #87 reranker, #106 to_sse, #108 build).

Extracted a testable `_json_response_body(records)` helper that routes the payload through the existing `_json_safe` chokepoint (#106) — non-finite floats map to `null`, matching JavaScript's own `JSON.stringify(NaN)` — so every `/json` response parses regardless of DB contents. Reused the #106 helper rather than duplicating. Added tests locking strict-valid `/json` for a non-finite `per_phase_ms` (value renders `null`, finite siblings preserved) plus an over-sanitization guard. Full suite (549) + ruff green.

**Why prioritized.** Static priority:high queue globally exhausted; a moderate-confidence second-wave hunt candidate, verified firsthand and supported by the #80 direct-construction precedent. The rag non-finite-at-JSON-egress sweep now covers both SSE (#106) and dashboard `/json` (#134).

**Open questions / blockers.** None — PR ready for review.

## 2026-07-10 — Issue #136: fail-loud on non-finite total_usd at the metric boundary (~25 min, night)

**What got done.** `TelemetryStore.dump_aggregate_json` (a documented operator observability sink) emitted invalid JSON for a non-finite `total_usd`: `aggregate()` summed the costs unguarded and `json.dumps` (`allow_nan=True` default) serialized the result as the bare token `Infinity`/`-Infinity`/`NaN`, which a strict log-tailer rejects wholesale. #135 guarded the dashboard `/json` route via `_json_safe` and asserted `total_usd` was "incidentally protected by SQLite NOT NULL" — but that's true only for NaN. SQLite's `NOT NULL` rejects NaN (stored NULL) yet round-trips ±Infinity, and a directly-constructed `CostRecord` (no `__post_init__`) bypasses `build`'s ingestion guard, so a ±Inf cost sails through to the egress. #80 already made `aggregate()` fail loud on a non-finite `total_latency_ms` (via `percentile`); `total_usd` was the unguarded sibling at the same call site.

Added a `total_usd` finiteness guard in `aggregate()` that raises a clean `ValueError`, for parity with the latency percentile guard — failing loud at the metric boundary rather than emitting an unparseable artifact. (This file has two consistent postures: the *metric boundary* fails loud; the *presentation boundary* — dashboard `/json`, SSE — sanitizes via `_json_safe` per #106/#135. `total_usd` joins latency at the fail-loud metric boundary.) Six test cases; full suite (555) + ruff green. Verified the repro firsthand before/after.

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix / non-finite-at-JSON-egress lens on the just-merged #135. The rag non-finite-at-egress class is now swept across the SSE wire, the dashboard `/json` route, and the `aggregate()` metric boundary.

**Open questions / blockers.** None — PR ready for review.

## 2026-07-10 — Issue #138: "ms" milliseconds unit bypassed citation enforcement (~20 min, night)

**What got done.** `_ABBREVIATIONS` in `generator.py` carried `"ms"` for the courtesy title "Ms." and `_ends_with_abbreviation` treated it as an **unconditional** non-boundary. But `ms` also spells the milliseconds unit — the dominant claim-ending in this latency/telemetry-centric RAG kit. An uncited measurement claim ("The p50 latency was 5 ms.") merged into the next cited sentence and rode on its `[cite:...]` marker, bypassing citation enforcement — the exact #126/#130 false-accept class.

This is the exposed sibling of the #130 word-sense-collision fix, but with a **different discriminator**: the numeric-reference set (`no/vol/fig/eq/pp`) gates on a *following* digit ("No. 5"), whereas the unit sense is distinguished by a *preceding* number — "5 ms." is the unit (a real boundary), while "Ms." at the head of a name has no preceding number (the title sense, a non-boundary). Added a `_UNIT_COLLISION_ABBREVIATIONS = {"ms"}` set gated on `_looks_numeric(preceding_token)` (a digit-anywhere regex, so decimals like "1.5 ms" and large ints like "500 ms" all resolve to the unit sense).

Five tests: unit-sense "N ms." splits into two sentences (parametrized 5/1.5/500 ms), title-sense "Ms. Smith"/"Ms. J. Smith" stays one, plus end-to-end that an uncited "5 ms." claim before a cited sentence is refused (`unparseable_output`) and a cited "Ms. Smith ..." answer is not falsely refused. Full suite green (562 passed, 7 pg-skipped); ruff clean. Reproduced firsthand before/after.

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix meta-lens (the citation word-sense-collision class). `ms` is the only unit spelling currently in `_ABBREVIATIONS`, so the lens is exhausted here — but the heuristic transfers to any future unit-word abbreviation added to the set.

**Open questions / blockers.** None — PR ready for review.

## 2026-07-12 — Issue #140: README says "4 stat cards" but dashboard renders 5
**Duration:** ~14 min · **Branch:** `session/2026-07-12-0940-issue-140`

- The telemetry dashboard renders 5 stat tiles (requests, total USD, p50, p95, p99 — `5× class="stat"`, CSS grid `repeat(5, 1fr)`), but `README.md:285` still said "4 stat cards" — the stale pre-#122 count. rag#122 added the p99 tile and updated the p50/p95/p99 prose + a CSS-grid lock test, but that test never pinned the README's hardcoded card count, so this prose site drifted untested. Direct sibling-incomplete-fix of #122.
- Fixed the count 4→5 and added a lock test that parses the README's "N stat cards" claim and asserts it equals the rendered `class="stat"` tile count, closing the gap the CSS-grid lock left open. Verified firsthand; full suite green, ruff clean.

**Why this work, this session:** Fourth hit of the run — the served-HTML doc-drift lens (which yielded #122) beating saturation again after the Python static hunts went empty.

**Open questions / blockers:** none — ready for review.

**Next session:** Phase A merge PR for #140.

## Session 2026-07-13 (night) — issue #142: gate a.m/p.m to close an enforce_citations bypass

`a.m` and `p.m` were listed in `_ABBREVIATIONS` as unconditional non-boundaries, so the sentence splitter never broke after a time-of-day. That let an *uncited* claim ending in a time ("The outage started at 5 p.m.") merge into the following, cited sentence and ride on that sentence's `[cite:...]` marker — bypassing `enforce_citations` entirely and serving an uncited factual claim as if cited. It's the fourth member of the word-sense-collision class the maintainer has been closing (#126 "vitamin C.", #130 "no", #139 "5 ms.").

The `ms` fix gates on a *preceding* number, but that discriminator can't be reused here: a number precedes in both the bypass case ("5 p.m. The root...") and the legitimate mid-sentence case ("9 a.m. sharp"), and an existing test pins the latter as a single sentence. The fix instead gates on the *following* fragment — a lowercase continuation ("sharp", "and ...") is mid-clause (non-boundary), while a capitalized/digit/empty follow-on is a real boundary. This accepts a rare false refusal on phrasings like "9 a.m. Monday" in exchange for eliminating the false accept, which is the maintainer's stated safe direction.

Reproduced all four behaviors firsthand (bypass splits, mid-sentence merges, both-cited splits cleanly, end-of-text stands alone) before and after. Added four lock tests mirroring the `ms` unit-collision suite. Full suite green, ruff clean.

**Why this work, this session:** Second hit of the night run, surfaced by the sibling-incomplete-fix dogfood hunt on rag-production-kit and verified firsthand — including catching that the hunt agent's proposed fix would have broken an existing test.

**Open questions / blockers:** none — PR #143 ready for review.

**Next session:** Phase A merge PR for #142.

## 2026-07-13 (night) — Issue #144: unicode sentence terminators bypass enforce_citations
**Duration:** ~20 min · **Branch:** `session/2026-07-13-1115-issue-144` · **PR:** #145

`_SENTENCE_SPLIT` in `generator.py` recognized only the ASCII terminators `.`, `!`, `?`. It missed the unicode terminators `…` (ellipsis), `。` (ideographic full stop), and `！`/`？` (fullwidth). A claim ending in one of these was not split off, so it merged into the following sentence and rode on that sentence's `[cite:...]` marker — bypassing `enforce_citations` exactly the way the #143 (a.m/p.m), #139 (ms unit), and #133 (compare-split) fixes each closed one ASCII case. Added the unicode terminators to the split character class (they are never abbreviations, so the dot-only abbreviation-merge pass is untouched — no ASCII regression) and to the citation-template `rstrip` for symmetry. Six lock tests: end-to-end refusal of an uncited `…`-terminated bypass (the realistic English case, an LLM autocorrect of `...`), boundary assertions for all four terminators, and an ASCII/abbreviation no-regression check.

**Why this work, this session:** First hit of the night run, surfaced by the sibling-incomplete-fix dogfood hunt on rag-production-kit's citation terminator-handling lineage and verified firsthand before filing.

**Open questions / blockers:** none — PR #145 ready for review.

**Next session:** Phase A merge PR for #144.

## 2026-07-14 (night) — Issue #146: _THEN_SPLIT sequential decomposition is ASCII-terminator-only
**Duration:** ~20 min · **Branch:** `session/2026-07-14-0519-issue-146` · **PR:** #147

`_THEN_SPLIT` (`rewriter.py:85`) splits "X. Then Y" sequential-step queries, but its lookbehind was ASCII-only (`[.!?]`). A first step ending in a full-width `！`/`。`/`？` (common from a CJK IME), an ellipsis `…`, or an Arabic `؟` failed the lookbehind, so the multi-step query never decomposed and retrieval degraded for non-ASCII locales. The same file already recognizes these unicode terminators elsewhere — `_TERMINATORS = "?.!？！؟。"` (#94/#111) — and `generator._SENTENCE_SPLIT` was made unicode-aware in #144; `_THEN_SPLIT` was simply missed. Fixed by widening the class to `[.!?…。！？؟]` for parity across the pipeline. Verified firsthand in the local venv: pre-fix the full-width/ellipsis/Arabic cases all returned `None`, post-fix all decompose, ASCII behavior unchanged, and a unicode terminator with no following "Then" still doesn't false-split. One lock test; full suite (576 passed, 7 PG-skipped) green, ruff clean.

**Why this work, this session:** Second hit of the night run — surfaced by the rag terminator sibling hunt on the #144 fix and verified firsthand. (Consciously skipped the agent's reranker `[A-Za-z0-9]+` tokenization flag — that's a by-design dep-free lexical-overlap fallback, a different class, not a terminator sibling.)

**Open questions / blockers:** none — PR #147 ready for review.

**Next session:** Phase A merge PR for #146.

## 2026-07-14 (night) — Issue #148: citation-enforcement splitter missed the Arabic question mark ؟
**Duration:** ~20 min · **Branch:** `session/2026-07-14-0713-issue-148` · **PR:** #149

`enforce_citations` splits model output with `_SENTENCE_SPLIT` (`generator.py:54`) and refuses any sentence lacking a `[cite:...]` marker. The class recognized ASCII `.!?` plus the unicode terminators `…。！？` (#144/#145) but **omitted the Arabic question mark `؟` (U+061F)**. A claim ending in the native Arabic `؟` was not split off — it merged onto the next sentence's citation and bypassed enforcement, the exact grounding-integrity failure #144/#145 exist to prevent. Verified firsthand: `؟` was ACCEPTED (bypass) while the semantically-identical fullwidth `？` and ASCII `?` were correctly REFUSED.

This was a genuine missed sibling, not churn: the rewriter's `_TERMINATORS` and `_THEN_SPLIT` already include `؟`, and the just-merged #147 comment even asserted (falsely) that `generator._SENTENCE_SPLIT` recognized it. Notably the #144 memory entry claimed the unicode-terminator axis was "exhausted, only exotic terminators left" — but the Arabic question mark is common, not exotic, and was already handled on the rewriter side. Fixed by adding `؟` to the split class (line 54) and the citation-template `rstrip` (line 453), reaching pipeline parity. Two regression tests (parametrized boundary + dedicated e2e bypass refusal); full suite green (PG-skipped), ruff clean.

**Why this work, this session:** First hit of the night run — surfaced by the rag terminator sibling hunt on the #147 fix and verified firsthand. The genuinely-exotic terminators (Arabic full stop U+066B, Devanagari danda U+0964) remain out of scope — vanishingly rare in this English-corpus kit.

**Open questions / blockers:** none — PR #149 ready for review.

**Next session:** Phase A merge PR for #148.

## 2026-07-14 (night) — Issue #150: rewriter _TERMINATORS omitted the ellipsis …
**Duration:** ~15 min · **Branch:** `session/2026-07-14-0738-issue-150` · **PR:** #151

`_TERMINATORS` (`rewriter.py:116`), the `str.rstrip` set applied to each conjunct before re-appending a canonical `?`, covered ASCII `?.!`, fullwidth `？！`, ideographic `。`, and Arabic `؟`, but omitted the ellipsis `…` (U+2026) — even though `_THEN_SPLIT` and `generator._SENTENCE_SPLIT` both treat `…` as a terminator. A conjunct ending in `…` was therefore not stripped, and appending `?` stacked a doubled terminator (`…?`), the exact malformation `_TERMINATORS` exists to prevent. Verified firsthand: `_split_compare("Compare Python with Java…")` → `['What is Python?', 'What is Java…?']`.

Fixed by adding `…` to `_TERMINATORS`, reaching parity with the `…`-aware split sites. One parametrized regression test; full suite green (PG-skipped), ruff clean.

**Why this work, this session:** Sixth hit of the night run, surfaced by a **second-order sibling hunt on this run's own #148 fix** (the #148 generator hunt was scoped to `generator.py`; this is the rewriter's `_TERMINATORS` string-vs-split-regex asymmetry, a distinct literal). Lesson: a terminator added to the split *regexes* must also be added to the rstrip *string* used to de-double them — they are separate literals that drift.

**Open questions / blockers:** none — PR #151 ready for review.

**Next session:** Phase A merge PR for #150 (and #148 — same-repo sibling, rebase the later one).

## 2026-07-14 (night, issue #152) — "in ms." unit bypasses citation enforcement (sibling of #138)

#138 kept the milliseconds unit ("5 ms.") a real sentence boundary in `_ends_with_abbreviation` by gating `_UNIT_COLLISION_ABBREVIATIONS` on a number immediately preceding the "ms" token. But the unit doesn't always carry a preceding number — "latency reported in ms.", "measured in ms.", "the unit is ms." — and in those the preceding token is non-numeric, so the gate mis-read them as the courtesy title "Ms.", merged the fragment into the next sentence, and let an uncited measurement claim ride on that sentence's `[cite:...]` marker, bypassing `enforce_citations`.

The reliable discriminator is the token's own **case**: the title is always capitalized "Ms." while the SI-style unit is lowercase "ms". The fix gates the non-boundary on `last[:1].isupper()`, so a lowercase "ms" stays a real boundary regardless of what precedes ("5 ms." and "in ms." both), while the capitalized "Ms. Smith" title merge is preserved. This narrows the non-boundary — the module's documented safe direction (false-refusing is safe; false-accepting an uncited claim is the bug). The deeper lesson: a token's case is a stronger word-sense signal than neighboring numeric context; #138's numeric-prev heuristic was a partial proxy for the real signal.

Verified firsthand: pre-fix "The latency is reported in ms. [cite:doc1] ..." was ACCEPTED; post-fix it's refused, while "5 ms." stays a boundary and "Ms. Smith"/"Ms. J. Smith" still merge/accept. All-caps "MS." (multiple sclerosis) is unchanged (rare, genuinely ambiguous, out of scope — not a regression). Full suite 583 passed / 7 Postgres-skipped; ruff clean. Shipped as PR #153.

## 2026-07-15 — Issue #154: "etc." citation bypass (sibling of #152)

The sentence-boundary detector in `generator.py` had been hardened across a
long wave (#126/#130/#138/#139/#152) that gated the unit, numeric-reference,
and time-of-day abbreviations so that uncited claims ending in them couldn't
merge into the next cited sentence and ride on its citation marker. But `etc.`
was still sitting in the general `_ABBREVIATIONS` set as an unconditional
non-boundary — and `etc.` is one of the most common sentence-*ending*
abbreviations in English, not the "vanishingly rare" claim-ender that leniency
assumes. So `"We support JSON, CSV, etc. The system is fast [cite:doc1]."`
merged into one sentence and the uncited enumeration claim bypassed citation
enforcement.

Fixed by adding `_ENUMERATION_ABBREVIATIONS = {"etc"}` gated on the follow-on
case exactly like the time markers: a non-boundary only when a lowercase
continuation follows (genuine mid-clause list), a real boundary otherwise.
Six regression tests, verified firsthand pre/post fix. Full suite green.

Why prioritized: static priority:high queue is globally empty; this came from
the sibling-incomplete-fix meta-lens applied to this run's Phase-A-merged #152.

## 2026-07-17 — Issue #156: "et al." citation-bypass non-boundary

The citation-boundary detector treated "et al." as an unconditional
non-boundary, so an uncited attribution ("The method was introduced by Vaswani
et al.") merged into the next sentence and rode on its citation — the same
bypass #154 fixed for "etc." I verified the bypass firsthand end-to-end
(`enforce_citations` accepted it) before fixing. Added `_ATTRIBUTION_ABBREVIATIONS
= {"al"}` gated on a lowercase follow-on, mirroring the enumeration gate. The
hunt agent originally proposed gating e.g./i.e. too, but those introduce a clause
mid-sentence and take *capitalized* examples ("e.g. JSON"), so the
lowercase-follow-on gate would wrongly split them — only "al" genuinely ends
claims and fits the discriminator. Shipped as PR #157 (595 tests green).

## 2026-07-20 (night) — issue #158: backtick in the rewriter benchmark query cell

`bench_rewriter._print_md` wraps each query in an inline-code span inside a GFM
table cell and escaped only the pipe. A backtick in a natural-language query
("what does `git rebase` do?") closes the code span early, splitting the cell and
leaking text out as prose. Neutralized the backtick to a straight quote alongside
the existing pipe escape — the same backtick-in-code-span fix already shipped in
llm-eval-harness (#183) and chunking-strategies-lab (#135). Found by running the
sibling-incomplete-fix lens on those just-merged fixes; the leh MEMORY had already
flagged this exact site as the next candidate. Two tests added. PR #159.
## 2026-07-20 (night) — issue #160: closing quote/bracket hid a sentence boundary

`split_sentences` split on a terminator only when whitespace followed it
immediately. A closing quote or bracket between the period and the space
(`."`, `.)`, `.]`, smart-quote variants) hid the boundary, so two sentences
merged and an uncited first claim rode on the next sentence's `[cite:...]`
marker — a citation bypass distinct from the abbreviation vein, reached through
punctuation. Confirmed firsthand end-to-end (accepted pre-fix, refused post-fix).
Fixed with a second fixed-width lookbehind matching an optional closing
quote/bracket while keeping it attached to the preceding sentence (non-lossy).
Four tests added; mid-sentence quotes, decimals, and abbreviation merges
unaffected. PR #161.

## 2026-07-21 — rewriter _THEN_SPLIT closing-punct boundary (#162, PR #163)

The query rewriter's multi-step decomposition (`_THEN_SPLIT`) required the
sentence terminator to sit immediately before the whitespace before "Then", so a
closing quote/bracket between them (`."`, `.)`, `.'`, `.]`) hid the boundary and
the query silently failed to decompose — the exact terminator-adjacency assumption
`generator._SENTENCE_SPLIT` carried until #161. Verified firsthand: four quoted /
bracketed multi-step queries returned 1 sub-query before, 2 after, with the closing
punctuation kept attached to the first step. Fix mirrors #161 exactly — a second
fixed-width lookbehind with the identical closing-punct class. Guillemets/CJK
brackets deliberately left out of scope to stay consistent with #161. Two tests.
Found via the sibling-incomplete-fix lens on #161, whose memory flagged the rewriter
as the next candidate.

## 2026-07-31 — ruff 0.16.1 started formatting Markdown (#164, PR)

CI installs ruff unpinned through `pip install -e '.[dev]'`, and ruff 0.16.1 —
released since the last green run — extended `ruff format` to Python code
blocks *inside Markdown*. Nothing in this repo changed; the tool's scope did.
Six portfolio repos broke the same way on the same day: rag-production-kit,
llm-eval-harness, chunking-strategies-lab and llm-cost-optimizer went red on the
morning's merges, while prompt-regression-suite and python-async-llm-pipelines
were latent, set to go red on their next push.

The trap is version skew. Local venvs still carry 0.15.13, so `ruff format
--check` passes locally and fails in CI; reproducing it at all meant installing
0.16.1 into a throwaway venv. I only found it because my own in-flight PR went
red on lint and `main` turned out to be red too.

Reformatting the Markdown would have been the wrong fix. The lint contract here
has always been "format Python source", and prose is not Python source. The
sharpest case is chunking-strategies-lab, where the same sweep wanted to rewrite
`data/corpus/05_async_pipelines.md` — a pinned benchmark corpus document.
Editing a code block inside it changes the text the chunkers run over and shifts
every canonical metric. A lint tool must never rewrite a benchmark input.

So: `extend-exclude = ["*.md"]`, which re-states the scope the config always
meant, plus a lock test so a future pyproject cleanup can't silently re-expand
it. The test asserts on the config rather than shelling out to ruff, because the
intent needs to be un-droppable and the assertion has to hold on any ruff
version — including ones predating the Markdown feature, which is the very skew
that let this land unnoticed. Amusingly, the lock test itself tripped a *second*
0.16.1 change: UP036 now flags the `sys.version_info >= (3, 11)` tomllib import
guard at `target-version = "py311"`. Lint rules drift on minor releases too, not
just formatter scope.

Pinning a ruff range in `.[dev]` is the deeper fix, but that is a dependency
policy call across six repos rather than a bug fix, so it is flagged for JT
rather than made unilaterally.

## 2026-08-04 — Issue #166: a crash that showed the user nothing at all

`demo/streaming/server.py`'s `_serve_stream` gets `q` right and `k` half-right,
and the missing half crashes the handler after the response has already
started.

`StreamingPipeline.run` enforces the repo's positive-int contract for `k` (#41),
and it is a generator — so the `ValueError` for `k <= 0` doesn't fire when
`run(...)` is called. It fires on the first `next()`, which happens inside the
`for` loop, three statements after `send_response(200)` and all the SSE headers
have gone out.

The symptom is the part I'd want a reader to take away. It isn't a 500 and it
isn't an error message: it's a **200 with a zero-byte body**. `app.js` reads the
stream with `fetch()` and a `TextDecoder`, so `resp.ok` is true, the reader
reports `done` on the first read, no frames are ever handled, and the page shows
no phases, no answer, and no error. The client has a branch written for exactly
this case — `if (!resp.ok) appendCard("error", ...)` — and it was unreachable
for the one input that needed it.

The `error` SSE event can't cover it either. `run` wraps its whole body in
`except Exception` and yields a clean `error` frame for anything that fails
mid-stream. But the `k` check sits *above* that `try`, so a bad-input failure is
the single failure mode the error-event contract cannot express.

The fix is to validate `k` completely before `send_response(200)` and
`send_error(400, ...)` — which is exactly what the `missing q` branch three
lines above already does. That's what makes this a sibling-incomplete fix inside
one function rather than a design gap: the correct pattern was already sitting
there.

One behaviour change worth flagging: `?k=abc` now 400s rather than silently
falling back to 3. Nothing pinned the old fallback, and rejecting an
out-of-range `k` while defaulting a typo'd one would be arbitrary — the silent
default is part of why `?k=0` looked survivable in the first place. I offered
JT a one-line revert in the PR.

I deliberately did *not* move `run`'s validation inside its own `try`. It would
have made the crash disappear, but a caller's bad argument should raise at the
call site; mid-stream failures are a different category. The library is right
and the demo caller was wrong. There's a test pinning that pairing so a future
change to either side has to confront the other.

Two things found in passing. The module docstring said the page "wires
`EventSource('/stream?q=...')`" — `app.js` has used `fetch()` throughout, and
its own comment explains why. That difference decides how a failure reaches the
user, so it's corrected and pinned rather than just fixed. And the handler had
**no tests at all**, despite `open http://127.0.0.1:8765/` being in the README.
That is how a crash on a one-character query-string edit stayed invisible.

The tests drive the real `ThreadingHTTPServer` over a real socket, because the
defect is in *when* the response was committed relative to the validation, and
no test of a pure function can see that. Two mechanical notes for next time:
`urlopen(...).read(n)` blocks forever on an SSE body with no `Content-Length`
and `keep-alive` — use `read1` and stop at the terminal frame — and `parse_qs`
drops blank values, so `?k=` arrives as *absent*, not as unusable.

The generalisable lens: a generator that validates its arguments defers the
raise to the first `next()`. Any caller that commits something first — starts an
HTTP response, opens a file, takes a lock — has already committed by the time
the `ValueError` arrives. Worth grepping for a `send_response`/`write`
immediately preceding a `for x in <generator>`.

630 passed, 7 skipped (Postgres, which run in `integration-pg`). Shipped as
PR #167.

## Session 2026-08-06 — a docstring said the two percentiles agree; nothing checked (#168)

`rag_kit.telemetry.percentile` opens with a promise:

> Matches `rag_kit.streaming.PhaseTimings.percentile` so a 24-hour
> aggregate window and a streaming-pipeline snapshot **agree on the
> number when given the same sample.**

Nothing enforced it. On a sample containing a NaN, one raises and the
other returns a number:

```python
sample = [10.0, 20.0, float("nan"), 40.0, 50.0]
PhaseTimings(total=sample).percentile("total", 50)   # -> nan
PhaseTimings(total=sample).percentile("total", 95)   # -> 48.0
telemetry.percentile(sample, 0.5)                    # -> ValueError
```

And the number the streaming side returns depends on where in the input
list the NaN happened to sit. Same multiset, three orderings:

```
p50=20.0  p95=48.0   from [nan, 10.0, 20.0, 40.0, 50.0]
p50=40.0  p95=nan    from [10.0, 20.0, 40.0, 50.0, nan]
p50=20.0  p95=48.0   from [10.0, nan, 20.0, 40.0, 50.0]
```

`sorted()` puts a NaN wherever the comparisons happen to leave it,
because every comparison against it is False. A `+Inf` fares no better:
it silently becomes the maximum and rides out through `summary()` →
`to_dict()` → `dump_summary_json` as the bare token `Infinity` — invalid
JSON that `jq`, browser `JSON.parse`, and Go and Rust decoders reject
whole.

### All three harms were already written down

Every one of them is quoted from the docstring of the guard that **#80
added to the telemetry copy**:

> Unguarded, `sorted()` leaves the NaN in an implementation-defined slot
> (all NaN comparisons are False), so the returned percentile is
> silently wrong and position-dependent, and `dump_aggregate_json` then
> serializes the `nan` as the bare token `NaN` — invalid JSON a strict
> log-tailer rejects whole.

#80 fixed the copy it was looking at. The copy its own docstring names
as the thing it must agree with never got the guard.

### Why the ingestion guard didn't cover it

`PhaseTimings.record` does reject non-finite `ms` (#63). #80 added the
telemetry guard anyway and explained why: `CostRecord.build` already
guarded at ingestion, "but a record constructed directly (the dataclass
has no `__post_init__`) bypasses it, and this function is exported on
its own."

Both halves apply here, and the first one harder. `PhaseTimings` is a
dataclass whose four phase lists are *public init fields*, so
`PhaseTimings(total=[...])` is a supported public path — the natural way
to rebuild timings from a persisted summary, or to merge across runs
with `combined.total.extend(other.total)`. And `pt.total.append(x)`
bypasses `record` too, which is precisely why the guard belongs at the
**read** boundary and not in a `__post_init__`: only the read side can
see an append. There's a test for that case specifically.

Values only. The out-of-range-`p` clamping contract is deliberate
("matches numpy's default"), and it, `record()`'s ingestion guard, and
the `p` NaN/bool validation are all untouched — their tests pass
unmodified. Negatives stay unrejected here as well, because
`telemetry.percentile` rejects only non-finiteness and exact parity with
the sibling is the whole point of the change.

### Two tests worth the space

The **parity test** asserts the two implementations directly against
each other across p ∈ {0, 25, 50, 75, 95, 100}, and against each other
again on rejecting the same bad sample — rather than two independent
tests that could drift apart again the way these two did. That's the
contract the prose was standing in for.

The **JSON-egress test** uses `parse_constant`. Python's `json.loads`
accepts bare `NaN` and `Infinity` by default, so a naive round-trip
assertion would have passed on the broken output: the artifact was
invalid for every strict consumer and green in CI.

The position-dependence test pins the corruption rather than the
exception type — all three orderings must now fail identically.

Anti-vacuous check: reverting only the guard fails all seven, the parity
test included; its finite half agrees either way, so it fails
specifically on the divergence.

### The transferable lens

A docstring asserting that two implementations agree is an unenforced
contract and a good hunt seed. Grep the portfolio for "Matches X",
"Parity with X", "Mirrors X", "Same shape as X" — then diff the two
line by line and write the parity test the prose has been standing in
for.

### Noted, not filed

`scripts/telemetry_dashboard.py --seed N` puts N records in the database
but the dashboard shows N−1. `_seed` places the oldest at exactly
`now − 86400`, and `last_24h()` recomputes its cutoff at *request* time,
so that record is always just outside the window. Deterministic, not a
race — but a thin demo path; left for a future run.

## 2026-08-07 — the dashboard seeder wrote a record that was already too old (#170)

`--seed 60` printed "seeded 60 synthetic records" and the dashboard then
showed 59. The seeder spread its timestamps across the window as
`i / (n - 1)`, which lands the first one on `now - 24h` exactly. The reader
recomputes its own cutoff when the request arrives, and that is always later
than the moment the seed was written, so the oldest record was outside the
window before anything could read it. Not a race — guaranteed.

Reproducing across the whole range rather than just the documented `--seed
60` turned up something the report had missed: `--seed 1` serves *zero*. With
one record, `max(n - 1, 1)` is still 1, `i=0` still lands on the boundary,
and the entire store falls outside the window, so the dashboard shows its
"no records in window" empty state for a database it has just been told to
populate. That case is now the one the regression test leads with, because
it's what separates a real fix from one that merely shifts the boundary by
an interval.

The fix distributes as `(i + 1) / n` instead. The oldest record sits one
interval inside; the newest lands exactly on `now`, which is fine because the
query is a lower bound only — there's no symmetric boundary at the top to
fall off. At the documented sixty records that leaves a 24-minute margin
against elapsed time and still covers 23h36m of the window, so the chart
keeps its shape.

The general shape is worth remembering: a producer that anchors to `now` when
it *writes* and a reader that recomputes the same window when it *reads* are
always racing the clock between them. Any record placed exactly on the
boundary is dead on arrival. The tell here was cheap and visible from the
outside — a printed count and a served count that disagreed.

## 2026-08-12 — the fix that would have been a no-op (#172)

`scripts/bench_streaming.py` had a bare `--out` write seam: an unwritable
target — a file in the parent chain, a directory target, a read-only parent —
escaped as a raw traceback at exit 1. And it escaped *after* the bench had run
every query and printed its complete table, so the operator saw a full,
successful-looking benchmark followed by a stack.

The obvious fix is to wrap the write and return 2. That would have done
nothing. The module guard was a bare `main()` call rather than
`raise SystemExit(main())`, so `main`'s return value was discarded and the
process exited 0 no matter what it reported. The result would have read
correctly at the call site, passed a quick review, and still exited 0 on every
I/O failure.

That's the lens worth keeping: **before fixing an exit-code seam, check that
the module guard can carry a code at all.** It's cheap to verify and easy to
miss, because the broken version looks identical to the working one everywhere
except one line at the bottom of the file.

Three of this repo's four entry points — `bench_rewriter`,
`telemetry_dashboard`, `evals/run_eval` — are `main(argv) -> int` under a guard
that propagates. `bench_streaming` was the outlier on all three axes at once:
no `argv`, no `int`, no propagating guard. The missing `argv` is also why the
seam had no coverage; the script couldn't be driven in-process, so all six
existing `--out` tests shell out, and all six test happy paths.

What pointed at it was the file's own comment: "Reject degenerate CLI input
with a clean `error: ... (exit 2)`, mirroring the sibling
`scripts/bench_rewriter.py`". It does mirror `bench_rewriter` — on the
`ap.error` half. It diverged on everything that carries a code out of the
process. Prose asserting that two implementations agree stays an unenforced
claim until something diffs them.

So the new lock diffs them, from the AST of all four entry points, rather than
adding another comment asking the next author to remember. A comment asking
the next author to remember is what made this gap.

## 2026-08-13 — Five failure seams in the eval orchestrator (#174)

**Duration:** ~50 min · **Issue:** #174 · **PR:** #175

`evals/run_eval.py` is the script CI runs on every PR to produce the eval delta. It already returned exit 2 for operator mistakes, but five of its failure paths went around that contract entirely.

The find came from reading the file we merged an hour earlier. `scripts/bench_streaming.py`'s new comment said "Same translation `evals/run_eval.py` already does around the same helper" — and it didn't. The results write was completely unguarded, so an unwritable output directory produced a raw traceback. A sweep had closed one branch of that bug class and left exposed the very sibling its own comment named.

Reading further turned up four more. The call that *creates* the PR comment was unguarded while the call that *lists* comments, ten lines above it, was wrapped — so the same failure was a warning when reading and a crash when writing. The canonical way to hit it is a pull request from a fork, where `GITHUB_TOKEN` is read-only: listing works, creating returns 403, and the CI step died with a stack trace. The guard that did exist caught `HTTPError` but not its parent `URLError`, so a refused connection escaped the one place that had protection — a network outage being exactly what that warning was for. A `resp.status >= 300` check below it was dead code, since `urlopen` raises before control ever reaches it. And the delta renderer shelled out to `eval-harness` with `check=False`, which covers the tool failing but not the tool being absent — and `eval-harness` ships in an optional extra, so a plain install crashed after the results had already been written.

`--post-comment` now exits non-zero when the comment genuinely fails to post, so a fork-PR 403 is visible instead of passing as a green step with the delta silently missing. Eleven new tests drive each seam for real — a stub HTTP server on localhost, a blocked path on a real filesystem — and all eleven fail against the pre-fix source.

**Open:** the `#172` note deferred an unvalidated `--pause-seconds` in `scripts/capture_demo.py`; no issue was ever filed for it.

## 2026-08-14 — the portfolio's last unguarded capture_demo pause (#176)

Two numeric CLI arguments under `scripts/` accepted values their own code
cannot use.

`capture_demo.py --pause-seconds` had no validation at all, and both directions
of the domain were live. `inf` is the loud half: `time.sleep(inf)` raises
`OverflowError`, but only at the *first* `_pause`, which happens after STAGE 1
has already run its streaming preview — so the operator loses a partial capture
to a usage error that costs nothing to reject at parse time. `nan` and
negatives are the quiet half, and the worse one: `_pause` guards
`if seconds > 0`, so every stage printed and the script exited 0 having taken
no pause at all. The inter-stage pauses are this script's only reason to exist
— its own module docstring calls them the recorder's cue points — so a silent
exit-0 run whose recording is unusable beats a crash for badness.

Two things made this a clean find rather than a judgement call. First, it was
sitting in the previous run's log as an explicitly deferred item ("rag
capture_demo unvalidated `type=float` pause_seconds STILL never filed"). Those
"deferred and stated, not filed" bullets in prior run logs are a work queue,
and worth re-reading at repo-selection time. Second, sweeping all five
`capture_demo` scripts in the portfolio and putting the result in the issue as
a one-row-per-repo table: llm-cost-optimizer, llm-eval-harness,
nextjs-streaming-ai-patterns and prompt-regression-suite all guard it, and
rag was the sole gap. llm-eval-harness#198 is the identical fix to the
identical script, so the guard shape ported directly.

Enumerating the same directory turned up a second one. `telemetry_dashboard.py
--port` has no range check, so `-1` or `99999` reaches `ThreadingHTTPServer`'s
`bind()` and returns a raw `OverflowError` at exit 1 — the wrong code for a
usage error, with a diagnostic pointing at the socket layer rather than at the
flag the operator typed. `bench_streaming.py` and `bench_rewriter.py`, in the
same directory, already exit 2 with a flag-named message from #114. Same repo,
same class, different answer.

One test shape is worth reusing: a test that pins the *reference
implementation*. `test_port_guard_matches_the_sibling_scripts_exit_code_contract`
actually runs `bench_streaming --n 0` and `bench_rewriter --k -3` and asserts
they still exit 2, so the claim "this now matches the sibling scripts" cannot
quietly become false later.

Two process notes. `1e400` earned a permanent place in any finite-float variant
table: it looks like a finite, in-range literal, `float("1e400")` is `inf`, and
it reaches the same `OverflowError` — it's the row that argues for a finiteness
check rather than a magnitude check. And argparse bit me exactly where memory
had already warned it would: a bare `-inf` or `-1` is treated as a *flag*
because it starts with a dash, so `--pause-seconds -inf` fails with "expected
one argument", a different error that would have made the tests pass for the
wrong reason. Every case uses the `--flag=VALUE` form, with a comment saying
why.

`--seed` was left alone deliberately. It's documented as "If `>0`, insert this
many" and `main` guards `if args.seed > 0`, so a negative value silently doing
nothing reads as intended — flagged in the issue rather than silently folded
into the fix.

## 2026-08-19 — the `--port` guard covered one operand of the bind tuple (#178)

#177 landed in this session's Phase A. It added a `--port` range check to
`scripts/telemetry_dashboard.py` and its comment stated the contract in
general terms: a usage error must not surface as a raw traceback at exit 1
with a diagnostic pointing at the socket layer rather than at the flag the
operator typed.

That was true of `--port`'s range and of nothing else in `main()`.
`ThreadingHTTPServer((args.host, args.port), _Handler)` sits one line below
the new guard, and `args.host` — also operator input — is the first element
of the same tuple. Measured:

```
--host 'not a host'          exit=1  socket.gaierror: [Errno 8] nodename nor servname provided
--port <an in-use port>      exit=1  OSError: [Errno 48] Address already in use
--db /nonexistent/t.db --seed 3
                             exit=1  sqlite3.OperationalError: unable to open database file
```

The in-use port is the one that actually happens. Starting the dashboard
twice is the most likely operator mistake here, and it had the worst
diagnostic of the three.

This is the second time in one run that the same shape paid: a guard added to
protect a multi-operand expression covering only one operand. Earlier today it
was `render_report` in llm-eval-harness, which validated `threshold_kappa` and
not `result.cohens_kappa` on either side of the same `>=`. Worth sweeping the
portfolio for.

`--host` is *classified*, not pre-checked. A hostname cannot be validated
ahead of the bind without reimplementing the resolver — `localhost`, a
`.local` name, an IPv6 literal and a bare `""` meaning all-interfaces are all
valid — so a pre-check carries false-positive risk on working setups where a
post-failure classifier carries none. `socket.gaierror` subclasses `OSError`,
so one arm covers both socket cases; `sqlite3.Error` does not, which is why
the seed seam needs its own arm. Checking the MRO before assuming one `except`
covers a class is the transferable habit here.

Two smaller things came out of the same reading. The banner `print` moved
inside the `try`/`finally`, so a failure between a successful bind and
`serve_forever()` can no longer leak the listening socket. And the seed guard
runs before the bind, so a typo'd `--db` returns 2 rather than falling through
to serve an empty database — there's a named test for that ordering.

For the tests, the in-use case binds a **real** socket rather than patching
`ThreadingHTTPServer`. A mock would assert my model of the failure; a real
bind asserts the OS's. I measured `999.999.999.999` as failing but left it out
of the suite deliberately — it is syntactically a valid hostname, so a network
with a wildcard resolver could answer it and flake CI. The two hosts that
stayed are network-independent.

Three hunts in this repo came back empty first and are recorded so they aren't
repeated: `bench_rewriter --k` and `bench_streaming --n/--k` already exit 2
with flag-named messages, `reciprocal_rank_fusion`'s `k` guard is complete,
and the `generator._SENTENCE_SPLIT` / abbreviation vein is genuinely saturated
across ten prior issues. The parity claim between the rewriter's
`_TERMINATORS` and `generator._SENTENCE_SPLIT` also holds — both are the same
eight-character set.

## 2026-08-20 — a no-op UPDATE turned over the whole retrieved set (#180)

Both channels of `Retriever._hybrid_search` ran `ORDER BY <non-unique key>
LIMIT n`. SQL leaves the choice among tied rows undefined, and Postgres settles
it by physical row order — so *which documents came back* moved whenever rows
moved on disk, which an ordinary `UPDATE`, `VACUUM` or reindex does.

Measured on a real Postgres 16, six documents sharing one term profile (an
ordinary shape — templated or boilerplate documents do this by construction),
all tying at `ts_rank_cd` 0.1, `LIMIT 3`, mutated only by a no-op
`UPDATE ... SET text = text`:

    initial insert     -> doc-alpha,  doc-bravo,   doc-charlie
    one row rewritten  -> doc-bravo,  doc-charlie, doc-delta
    two more rewritten -> doc-delta,  doc-echo,    doc-foxtrot

Complete membership turnover. The first and third result sets share no document
at all. For a RAG kit, that is which chunks get retrieved, generated from, and
cited.

The interesting part is why `#40` did not already cover it. `#40` gave RRF a
doc-id tiebreak, and it works — but on a different axis: independence from the
order *methods* are supplied in. It cannot absorb an unstable input *ranking*,
because a different input rank changes the fused score itself, which the
tiebreak never sees. The three orderings Postgres actually returned fused three
different ways, while a control confirms `#40`'s own property still holds. The
generalizable question: when a tiebreak already exists somewhere, ask which
axis it stabilizes and whether that stage's inputs are themselves stable. A
deterministic fuser over nondeterministic rankers is still nondeterministic.

The two channels got deliberately different fixes, and the code says why. The
lexical tiebreak goes in the SQL, and `EXPLAIN` confirms it costs nothing:
`ts_rank_cd` is a computed expression no index can order by, so the query
already sorts and `external_id` only extends the existing sort key — same plan,
same `Seq Scan`. The dense channel could not take the same treatment, because
appending `, external_id` to `ORDER BY embedding <=> ...` is exactly the form
that stops pgvector using an HNSW index-ordered scan. I could not measure that
plan — the pgvector image would not pull — so rather than assert it, I took the
shape that cannot regress a plan I did not observe: select the distance, leave
the `ORDER BY` alone, impose `(dist, external_id)` on the returned rows.

That makes the dense ranking a function of the data while leaving membership at
the `LIMIT` boundary to the index — a weaker guarantee than the lexical channel
gets, and the right place to stop, because HNSW is approximate and its recall is
already not exact (the open question in `vector-search-at-scale#71`). Exact
membership is a different problem from determinism.

Worth remembering as a method: the pgvector image would not pull, but
`postgres:16-alpine` was already local and the lexical channel needs no vector
extension. Reproducing the schema minus the embedding column was enough to
measure the defect, the fix, and both `EXPLAIN` plans on a real engine. Don't
abandon a database finding because the exact image is unavailable — ask which
half actually needs the extension.

One thing caught before shipping: my first version of the pg test seeded with
raw `INSERT`s, but `tsv` is a plain column populated by a database *trigger*,
not a `GENERATED` column. The `WHERE tsv @@ ...` filter would have matched
nothing and the test would have failed on its own fixture. Switched to the
repo's own `Indexer`, which is what the rest of the pg suite does.

**Why this work, this session:** the static `priority:high` queue was globally
empty, and a portfolio-wide sweep for untiebroken `ORDER BY` surfaced this.

**Open questions / blockers:** none. Noted but not filed: `telemetry.since()`'s
`ORDER BY ts ASC` is also untiebroken, but `ts` is a float `time.time()` rather
than a one-second string, so collisions are far less reachable.

**Next session:** `vector-search-at-scale`'s `pgvector.py` carries the same bare
`ORDER BY embedding <=> ... LIMIT` and is worth the same look.

---

## 2026-08-21 — a citation that pointed at the wrong chunk (#182)

This kit's headline promise is that answers refuse when context is weak and
every claim cites a chunk. It turned out you could get a citation that pointed
at a chunk the claim didn't come from — and nothing downstream could tell,
because the citation object looked perfectly well-formed.

The thread to pull was a comment. `enforce_citations` strips a `[cite: ...]`
marker before looking it up, because the real Anthropic generator emits padded
markers and without the strip a fully-grounded answer gets refused. That
leniency is load-bearing. The comment explaining it ended by ruling out the
obvious objection: stripping "cannot create a false-accept," because "corpus
external_ids never carry leading/trailing whitespace, so two distinct valid ids
can't collide."

Nothing enforced that "never." `Document.__post_init__` checked one thing:
that `external_id` wasn't empty. So I put ten identifier shapes through both
ends — index the document, then ask the reader to validate a correct citation to
it — and printed the two verdicts side by side. Six of the ten were "accepted by
the writer, unresolvable by the reader." A document indexed as `' doc1'` could
not be cited back; the marker strips to `doc1`, misses the padded key, and the
answer is refused as unparseable. `'   '` got in because whitespace is truthy,
so the emptiness check waved it through. And `'doc]1'` broke a different way
entirely — the marker pattern terminates at the first `]`, so `[cite:doc]1]`
captures just `doc`.

The false refusals are annoying. The false accept is the real finding. Put both
`'doc1'` and `' doc1'` in one corpus — two distinct rows, since the schema's
UNIQUE constraint sees them as different — and a citation to `' doc1'` resolves
to `'doc1'` and renders that chunk's body as the source. That's the exact thing
the comment said couldn't happen, and it's the worse failure mode: a refusal is
recoverable, a confidently wrong citation is not.

The fix has two sides because they cover different populations. `Document` now
rejects a padded or `]`-bearing id, which makes the reader's stated assumption
true at the point a corpus is authored. But that guard structurally cannot reach
rows already sitting in a database, and `enforce_citations` is handed rows from
Postgres, not `Document` objects — so it also refuses when two retrieved ids
collide after stripping. That check compares the ids *before* stripping, which
matters: a retrieval that returns the same chunk twice is a duplicate, not an
ambiguity, and conflating the two would break ordinary queries. It has its own
test.

What I deliberately didn't do is turn this into an identifier grammar.
`external_id` is documented as caller-supplied — a filename plus chunk index, a
hash — and a general charset rule here would reject legitimate corpora to fix a
problem they don't have. Internal spaces, brackets, newlines, dots and non-ASCII
all round-trip correctly, and each has a test keeping it that way. Only the two
shapes the marker grammar genuinely can't express are rejected. The
padded-marker leniency from #88 also has its own test now, so this fix can't
quietly undo the one it builds on.

Fourteen of the thirty-two new tests fail against the pre-fix source; the rest
are keep-working pins, which is what they're for.

Also examined and found clean this session: `rerank_delta_ndcg`. Its documented
`[0.0, 1.0]` range holds across twelve shapes — identity, full reverse, subset,
superset, all-new ids, either side empty — and the 1.0 ceiling is sound for a
structural reason worth writing down, so nobody re-checks it later: relevance is
defined by `before`'s own ordering, so `before` already pairs the largest
relevance with the largest positional weight, and by the rearrangement
inequality no other arrangement can beat it.

---

## 2026-08-24 — Issue #184: `ts` was the one `CostRecord` float nothing validated

**What got done.** `CostRecord` carries four float fields. Three of them were
already guarded for finiteness, each with the argument written into the source:
`total_latency_ms` (#38 — "NaN latency propagates through `percentile()` … the
returned percentile is implementation-defined and silently wrong"), every
`per_phase_ms` value (#108 — "the same finiteness/sign contract as
`total_latency_ms` above … bool is an int subclass"), and `total_usd` (which
`aggregate` rejects when non-finite). The fourth was `ts`, and nothing anywhere
validated it — while being the only one the entire query surface is keyed on.
`since()` is `WHERE ts >= ? ORDER BY ts ASC`, and `last_24h()` is defined in
terms of it.

Measured, with `CostRecord.build` accepting every value:

| `ts` | what happened |
|---|---|
| `float("nan")` | `record()` raised `sqlite3.IntegrityError: NOT NULL constraint failed: cost_records.ts` |
| `float("inf")` | stored, and in **every** `last_24h()` window forever |
| `float("-inf")` | stored, and in **no** window, ever |
| `"2026-08-24"` | stored as SQLite `text`; in every window forever |
| `True` | stored as `1.0`, i.e. 1970-01-01T00:00:01Z |

```
last_24h(now=1700000100) -> ['real-now', 'inf', 'iso-string']
last_24h(now=9000000000) -> ['inf', 'iso-string']      # the year 2255
```

The dashboard's headline "last 24h spend" was permanently inflated by rows that
are not from the last 24 hours and never will be.

**Two things I did not expect.** First, `ts REAL NOT NULL` does not stop a
string — SQLite type affinity is a *preference*, not a constraint, so
`typeof(ts)` came back `'text'`, TEXT sorts above every REAL (hence the
every-window residency), and the value round-tripped out of `since()` as a `str`
in a field annotated `float`. A declared column type is not a validator. Second,
the one value SQLite *did* reject, NaN, it rejected by storing NULL and tripping
the `NOT NULL` constraint — so the failure mode was a `sqlite3` exception type
outside this module's contract, with a message naming a column rather than the
caller's mistake. That is the same class #176/#178 closed for `--port` and
`--host`, reached through the data instead of through a flag.

**The split that made the fix honest.** Four of the five bad values close at the
write seam with the rule the module already states twice. The fifth — `1.7e18`,
what you get from `time.time_ns()` instead of `time.time()` — is *finite*, and
the range `time.gmtime` can represent is a property of the platform's `time_t`,
not of this repo. An input-domain ceiling there would pin a host property as a
contract. So that half is guarded at the *outcome*, in the dashboard: a
`_format_ts` helper that falls back to the raw value.

The harm it closes is blast radius, not an ugly cell. Before it, a store holding
one ordinary record and one with `ts=1e18` made `_render_dashboard_html` raise —
so the operator lost every good row in the window to one bad one, and got a
traceback naming "data type" rather than the record at fault. Three different
exception types were reachable (`OverflowError` for `inf`, `TypeError` for the
string, `OSError` errno 84 for `1e18`), and which one `gmtime` raises varies by
platform and magnitude, so the helper catches all three.

**A lesson applied prospectively for once.** The test for the unformattable row
stubs `time.gmtime` to raise rather than passing a magic large constant, so it
asserts a property of the *code* and not of the CI host's `time_t` bounds.

**Deliberately allowed.** A negative `ts`. A pre-1970 timestamp is unusual but
well-defined, and this module has no business deciding an operator's backfill
window is wrong. The rule is scoped to what the code cannot use, not to what
looks odd.

**Why this was prioritized.** `rag-production-kit` is a priority-tier repo
(D-009) with zero open issues, so the issue came from a firsthand probe of the
surface its recent PRs had not touched.

**Tests.** 27 new (`tests/test_telemetry_ts_value_domain.py`); 16 fail against a
narrowed revert of the two guards and the three renderer call sites. Suite
738 → 765 green (8 Postgres tests skip locally), ruff clean.

## 2026-08-25 — the reranker trusted an index it didn't check (#186)

**What got done.** `CohereReranker.rerank` reads two fields off each row of the
API response. `relevance_score` was guarded, with a comment stating exactly why:
the Cohere API is an external, uncontrolled source that can hand back a
malformed value. `index` — the other field, off the same row, two lines below —
went straight into `batch[r.index]`, and it is the field that decides *which
document a score is attached to*. Driving twelve malformed-response shapes
through a stubbed client, eight broke the `Reranker` Protocol's "returns
candidates re-sorted" contract and five broke it silently: a repeated index
returned one document twice and dropped another, a short response dropped
candidates outright, and an empty one made the entire retrieval evaporate with
no error. The response is now validated as a permutation of the batch it
answers — count, range, distinctness — each raising `ValueError` like every
other guard in the module.

**Why this was prioritized.** `rag-production-kit` had zero open issues, so the
target was found firsthand. It is a priority-tier repo and third in the §8 build
sequence.

**The row that decides the design.** `index = -3` against a three-element batch
resolves to `batch[0]`. Three candidates in, three out, in order, no exception —
the output is indistinguishable from a correct one, and only the score
attribution is wrong. A bounds check written as "index is less than length" is
half a check; Python's negative indexing is why the guard has to be a range.
For a kit whose premise is that a citation points at the chunk a claim came
from, a silently mispaired score is the failure that matters most.

**Where the harm was already written down.** Twenty lines up, the `batch_size`
guard's comment says a bad batch size means "every candidate silently dropped,
the API never called, no error." That guard closed the operator-supplied road to
that harm. The response-supplied road was still open.

**Open questions.** None for this issue. `Indexer.add_documents` returns
`len(rows)` while its `executemany` upserts on conflict, so a batch containing a
duplicate `external_id` reports more rows written than exist — real, but the only
consumer is a log line and the schema's UNIQUE constraint makes overwriting
intended across calls. Not filed.

**Tests.** 17 new (`tests/test_reranker_response_contract.py`). Each row is
fixtured so exactly one of the three checks fires — the first version of the
probe had the type-error rows tripping the *count* check instead, which would
have left the type check unexercised while the file still went green. Neutering
the four conditions turns 14 of the 17 red and leaves all 8 pre-existing reranker
tests green. Suite 765 → 782 green, ruff clean.

## 2026-08-26 — the seam that promised valid frames raised on four inputs (#188)

**What got done.** `_json_safe` is the documented single chokepoint for SSE
frame validity. It walked *values only* — `{k: _json_safe(v) for k, v in
obj.items()}` passes every key straight through — and it recursed over
caller-supplied data. It is now an iterative walk with per-path cycle detection
that normalizes keys as well as values and replaces text with no UTF-8 encoding.
`to_sse` is total: for any input it returns a string that `json.loads` accepts
and that `.encode("utf-8")` accepts.

**The lens was a prose assertion.** The docstring says "guaranteeing every frame
parses" and calls itself "the correct single chokepoint to enforce frame
validity". So I built a table and ran it instead of reading the code. Ten rows;
four raised, one corrupted the wire silently.

**The structural tell was one line.** A dict comprehension that transforms only
`v` is a guard covering one operand. Worth grepping for.

**The best finding shape of the run: a sanitizer less robust than the call it
wraps.** `json.dumps` alone handles a 3000-deep dict fine — its C encoder has no
Python recursion limit — and gives a clean `ValueError: Circular reference
detected` on a cycle. The Python helper added to *guarantee* validity blew the
stack first with `RecursionError`, turning a named error into an opaque one.
Always ask what the unwrapped call does with the same input; the wrapper may be
the weaker link.

**`default=str` is a value-only hook.** `json.dumps` raises
`TypeError: keys must be str, int, float, bool or None` *before* `default=` is
consulted. The docstring already worried about `default=str` — about the wrong
gap.

**The quiet row.** `{1: "from-int", "1": "from-str"}` is two Python entries and
one JSON name, and `json.dumps` emitted both. RFC 8259 leaves duplicate names
undefined and `JSON.parse` keeps the last, so an entry vanished from `metadata`
with no error anywhere.

**Why a raise here is worse than a normal exception.** `to_sse` runs outside
every handler that could soften it. The pipeline's
`except Exception -> yield StreamEvent("error", ...)` wraps the generator body,
and `to_sse` runs after each yield. The demo server's `try` guards only
`wfile.write`, only for `BrokenPipeError`, with the 200 and headers already sent.
The client gets a truncated event-stream with no `error` and no `done` frame —
indistinguishable from a network drop. Ask where a seam sits relative to the
error handling, not just whether it raises.

**D-017 is deliberately the opposite of `llm-eval-harness#215`,** which shipped
forty minutes earlier tonight and *rejects* an unencodable input. That seam
writes a file that has to be faithful and there is no faithful spelling to write.
This seam's contract is "stream alive, don't raise". Two seams facing the same
input class can correctly disagree; the decision exists so a later session
doesn't harmonise them and break one.

**Two implementation details worth keeping.** `errors="replace"` substitutes
`"?"` on the *encode* side — U+FFFD is only what the decode side produces — and
`"?"` is a character a caller can legitimately have written, which would make a
substitution indistinguishable from real data. And cycle detection has to be
per-*path*, not a global seen-set: a DAG is not a cycle, and a global set would
truncate the second reference. Both are pinned as their own tests.

**A process win.** I applied the doc-lock lesson from `#215` *before* running the
suite this time — D-017 into `docs/architecture.md` and the README range bumped
first — so the full run was green on the final state. A new D-NNN is a code
change to two documents.

**Measured and not filed.** `event.type` is interpolated raw into the frame with
no escaping, but every event is constructed by `StreamingPipeline` itself from a
closed `EventType` set, not from caller data. Not a defect today — though it is
the one field in the frame that is not JSON-encoded.

**Tests.** 62 new. Anti-vacuous at all three rules: neutering key coercion turns
9 red, surrogate replacement 5, and restoring the original recursive walk 6 —
exactly the depth and cycle rows — with no control affected in any of the three.
Suite 782 → 844 green, ruff and mypy clean.

## 2026-08-26 — CI caught a claim I measured on one interpreter (#188, correction)

**What happened.** The first commit on `#188` claimed, and tested, that
"`json.dumps` alone handles a 3000-deep dict fine — the C encoder has no Python
recursion limit". Wrong twice. `to_sse` passes `default=str`, which disqualifies
the C encoder entirely and selects the recursive pure-Python `_make_iterencode`,
so the component I cited was never running on this path. And how deep *that* can
go is a property of the interpreter version: ~14690 levels on CPython 3.14
locally, a `RecursionError` at 3000 on the CPython 3.11 CI runner, because 3.12
decoupled pure-Python frames from the C stack. It passed locally and failed on
four CI jobs.

**I have a standing note that host-environment assertions are not tests,** learned
two runs ago from a `time.perf_counter` zero-delta assertion that passed on macOS
and failed on Linux. This is the same class with a different host property —
interpreter version instead of OS. The tell I missed: my probe answered a
question about the *runtime*, not about the code, and I treated one interpreter's
answer as the language's.

**The repair is the general lesson.** Making `_json_safe` iterative only stopped
*my* function recursing; `json.dumps` was still recursive underneath, so
`to_sse`'s totality was still the interpreter's to grant. `_MAX_DEPTH = 50` pins
it here — past that a subtree becomes a marker, exactly as a cycle does. When a
guarantee depends on a runtime property, pin your own bound rather than
inheriting theirs.

**And the replacement test is the transferable trick.** Don't assert what this
host survives; constrain the host deliberately and assert the code still works.
`sys.setrecursionlimit(200)` is a portable proxy for an older interpreter, and it
fails everywhere if the bound is ever removed.

**Process.** I posted the correction on the issue and edited the PR body, rather
than quietly force-pushing a fixed claim. A PR body is a claim about measurement;
leaving a wrong one standing while fixing the code is the worse half of the
mistake.

**Incidental, called out rather than smuggled.** The architecture-doc symbol
resolver flagged the doc's new `RecursionError` as "not in the rag_kit public
surface". A builtin is a real, resolvable symbol, so the resolver now checks
`builtins` — which closes that class instead of growing `EXTERNAL_SYMBOLS` one
exception type at a time. Verified it still flags a made-up CamelCase symbol.

## 2026-08-27 — #190: the deliberately-excluded list that had already lost a member

The citation layer merges a sentence fragment into the next when it ends in a
known abbreviation, so `"Dr. Chen founded the company [cite:doc-1]."` stays one
sentence and its single marker counts. When the abbreviation also spells
something that naturally *ends* a claim, that merge is a false-accept: an
uncited sentence rides on the following one's citation. Five refined subsets
already existed for exactly this — numeric references, the `ms`/`Ms.` collision,
times, enumerations, attributions.

The interesting part was not finding a sixth. It was the comment that ruled it
out. `_NUMERIC_REFERENCE_ABBREVIATIONS` carried a sentence saying `"co"`,
`"st"` and `"al"` were "deliberately NOT gated: they are followed by proper
nouns, not digits, and are not common standalone claim-endings". `"al"` had
since been gated anyway, by a different discriminator — and being followed by a
proper noun was exactly what made it unsafe, not what made it safe. Two of the
three members of one sentence still carried a rationale that had been falsified
for the third, and that is why nobody re-checked across four issues. When a
stated reason turns out to be the *mechanism* of the harm, it isn't a weak
reason; it's a backwards one. The comment is corrected in place rather than
deleted, because a deleted wrong comment teaches nobody.

Running the table mattered more than reading the code. All 25 unrefined
abbreviations merge unconditionally, but only ten carry a claim-ending a model
would plausibly produce — the rest needed sentences like "The study was led by
Dr." that nothing writes. Running the variant table is step one; triaging it for
naturalness is step two, and the fifteen artifacts are recorded as a negative
result rather than padding the fix.

The two-sided table is what scoped it correctly. Alongside the rows that must
start refusing, it carries the rows that must keep being accepted — and those
are what proved the geo initialisms must *not* take the same gate.
`"U.S. Federal Reserve"`, `"U.N. Security Council"` and `"St. Peter"` all take a
capitalized continuation, so the follow-on signal that separates the two senses
everywhere else carries no information for them; gating them would trade one
false-accept for a frequent false-refusal of correctly-grounded answers. A
one-sided table would have shipped a fix that breaks half a news corpus.

So the same bug class split into two issues: the half with a clean
discriminator ships, and the half where closing it costs more than leaving it is
a decision-revisit with the measured tradeoff. The leaky rows are pinned in a
test with a pointer, so the gap is a recorded fact rather than an absence — and
a second test puts the *other* half of the tradeoff in running code, so whoever
eventually closes it can see what they are trading away without reconstructing
the argument.

## 2026-08-28 - issue #193: to_sse writes two fields and sanitized one

The repo had no open issues, so this was a hunt. I counted commits per module to
find where the attention had not gone - the generator has twenty, the small
modules two each - read the four quiet ones, found them clean, and then ran a grep
for absolute words across the rest. `streaming.py` claims a frame is "always valid
JSON".

That claim turned out to be about the payload, applied to the frame. `to_sse`
formats `event: <type>` and `data: <json>` into one string. The payload half is
guarded thoroughly - non-finite floats, unrepresentable keys, unencodable text,
nesting depth, at every level and in both key and value position. The type half
went to the wire untouched. `EventType` looks like a closed nine-member vocabulary
but it is a `typing.Literal`, which does nothing at runtime, on a frozen dataclass
with no validation hook, and both the dataclass and the formatter are public API.

So a newline in the event type opened a second `data:` line, and because a client
concatenates consecutive data fields before parsing them, that is invalid JSON. A
blank line was worse: it ended the frame early and let a caller-supplied string
fabricate a complete, well-formed `done` event that a client cannot tell from a
real one. A lone surrogate broke the encode call the demo server makes, which is
the truncated-stream failure an earlier issue was written to prevent - and that
issue's own docstring names the exact expression, `to_sse(event).encode("utf-8")`.
The guard covered one operand of the expression its rationale describes. The same
docstring also says the wire serializer is the right single place to enforce frame
validity, which is the argument for fixing it there, and for both fields.

The fix substitutes rather than raising, because this seam's recorded contract is
to keep the stream alive, and a formatter that raised mid-stream would recreate
the failure it guards. It covers carriage return and CRLF as well as newline,
since the spec ends a field at any of the three - I kept the naive newline-only
version as an anti-vacuous arm, and it fails two cases.

The tests parse the frame rather than looking at the string, because the entire
defect is that a frame can look right and be two. They run the same hostile values
through both fields, so what is asserted is that the halves now agree rather than
that the new one works.

Two things I checked and did not file. The atomic-write filename cap, whose comment
names three sibling repos, is genuinely present in all of them. And `to_pgvector`'s
claim that both embedding entry points funnel through it is true - exactly two call
sites. That second one is why I did file the width gap as a follow-up: it validates
every component of a vector and never how many there are, while the schema pins 64,
and the indexer embeds an entire batch before issuing any SQL.

## 2026-08-31 — Issue #194: `to_pgvector` now validates the embedding's width
**Duration:** ~1 session block · **Branch:** `session/2026-08-31-0735-issue-194`

- `to_pgvector` checked every component of an embedding for finiteness and never how many components there were, while `infra/postgres/init.sql` pins the count at `vector(64)`. The `Embedder` Protocol carries no dimension, and swapping in a real embedder is the documented intent of the seam — Voyage, Cohere and BGE default to 1024, 1024 and 768 — so a wrong width is the expected first mistake, not an exotic one.
- The issue left open *where the width should come from*, offering three designs. D-003 had already answered it: the package deliberately does not auto-detect the embedder's dimension, because that would hide a schema migration behind library code, and the operator edits both `init.sql` and `EMBEDDING_DIM`. That rules out two of the three options and names the constant as the Python-side source of truth.
- The larger finding was one level up: **nothing enforced that obligation.** `init.sql` and `EMBEDDING_DIM` could drift apart freely. There is now a test that parses the column declaration out of the DDL and asserts the two agree, plus a third arm asserting the shipped `HashEmbedder` actually produces that width — two constants agreeing with each other says nothing if the default embedder disagrees with both.
- One behavior change beyond the guard: the query path computed its embedding *between* the lexical and dense channels, so a wrong-width query ran the lexical SQL and discarded the rows. The issue's first criterion is "before any SQL is issued"; the write path met it for free and the query path did not. `qvec` is now computed first.
- 18 new tests, 904 → 922 green. Removing the width check turns 13 red; reverting the hoist alone turns 2.

**Why this work, this session:** it was the repo's only open issue, it was fully specified, and its one genuinely open question turned out to be already decided.

**Open questions / blockers:** none.

**Next session:** no open issues remain in this repo.

## 2026-09-01 — Issue #197: half a guard on the read side
**Branch:** `session/2026-09-01-0737-issue-197`

- #182 found two ways a document id can fail to be citable back — surrounding
  whitespace, and a `]` that truncates the `[cite:...]` marker — and said so in
  its own comment: "two distinct causes, deliberately kept as two rules." It
  closed both where documents are written. It also added a read-side backstop
  for corpora already on disk, and that backstop implemented one of the two.
  A corpus holding `doc` and `doc]1` accepted a citation to `doc]1` and rendered
  `doc`'s text as the source of the claim, with a perfectly well-formed
  `Citation` that nothing downstream could question.
- Rather than add the missing rule, the check now *derives* it: a helper
  synthesises the marker an answer would carry, runs the real regex and the real
  strip over it, and reports what a citation to that id actually resolves to.
  Two ids that resolve the same are refused. A future change to the marker
  syntax is covered without anyone remembering this code exists.
- The half that keeps it honest is a parity test: every id the write seam
  accepts must survive that round trip unchanged. That is the test that would
  have caught this the day #182 shipped, and it is the reason the write seam
  gets to keep its two specific, operator-friendly error messages.

**Why this work, this session:** the repo had no open issues, so the session
hunted. Ranking modules by how much issue traffic each had ever attracted put
`indexer.py` first (four mentions in the repo's entire issue history); reading
its `external_id` rules is what pointed at the reader that backstops them.

**Open questions / blockers:** none. A single `]`-bearing legacy row with no
prefix collision still refuses as a dangling citation rather than saying "this
id can never be cited back" — a message improvement, not a correctness one.

**Next session:** the repo is again at zero open issues.

## 2026-09-02 — #199: the temp-name byte budget was counting the wrong bytes

`io_utils._cap_base_for_temp` shortens a destination's basename before it goes
into the temp filename `.<base>.<random>.tmp`, so a name already close to
NAME_MAX doesn't push the temp name past the 255-byte limit (#128). The comment
above it says "Budget is in BYTES (NAME_MAX is a byte limit)", and that is
true. The code under it counted `base.encode("utf-8")` with the strict error
handler, which is a *different* set of bytes from the ones NAME_MAX limits.

The two counts agree for every name that is valid UTF-8, which is why it sat
here. They disagree for the rest by raising. POSIX path bytes — and `sys.argv`
— decode through `surrogateescape`, so a byte that isn't valid UTF-8 arrives as
a lone surrogate in U+DC80–U+DCFF, and strict encoding refuses to encode it.
`bench_streaming --out $'bench\xff.json'` was enough: the cap raised
`UnicodeEncodeError` before it ever got as far as measuring anything.

**The interesting part is the guard it walked past, and how that guard is
worded.** `scripts/bench_streaming.py` wraps its write and lists what it is
guarding against: "a file parent (`FileExistsError`), a directory target
(`IsADirectoryError`), a read-only parent (`PermissionError`)". All three are
true, and all three are `OSError` subclasses, so `except OSError` covers the
list exactly. But the list isn't the population. The population is *ways an
operator-supplied `--out` can be unusable*, and an unencodable name is a fourth
member that isn't an `OSError` at all. It walked past the arm and produced
precisely the outcome the same comment describes: the full benchmark table
prints, and then a traceback at exit 1 — "a complete, successful-looking
benchmark followed by a stack".

That comment also ends by warning about exactly this failure in its own
history: it used to claim `evals/run_eval.py` already did the same translation,
"and that unchecked claim is how #172 closed one branch of the class while
leaving the sibling it named exposed". A comment that has already been burned
once by an incomplete enumeration turns out to be a very good place to look for
the next one. `run_eval.py` carries the mirrored list and the same single arm;
its target directory is a module constant rather than operator input, so it has
no argv road in, and it picks up the fix through the shared helper anyway.

The fix is one line: measure with `os.fsencode`, the filesystem encoding plus
its own error handler, which is exactly what the kernel receives. It returns the
identical number for every valid-UTF-8 name, so no name that worked before
changes budget, and it never raises.

**On testing.** For an argv bug the honest test is a real subprocess: passing a
`str` holding a lone surrogate through `subprocess` puts the raw byte on the
command line and the child decodes it back with `surrogateescape`, which is the
same road a shell's `$'bench\xff.json'` takes. An in-process `main()` call
would have skipped the layer the bug lives in. Measured end to end: exit 2 with
`::error::failed to write ... [Errno 92] Illegal byte sequence`, no traceback.

And the host must not decide the verdict. ext4 accepts any non-NUL byte in a
filename, so on CI the write *succeeds*; APFS validates UTF-8 and returns
`EILSEQ`. Both are correct, so the property asserted is "if it fails, it fails
as an `OSError`" — the class, not the outcome — and at the CLI, "no traceback
on any host, and if nothing was written the code is 2". The pure-function half
is a variant table over short/long crossed with ASCII, multibyte,
surrogate-bearing and mixed, asserting the capped name is a character-boundary
prefix, within budget, and **maximal** — that last one because a cap returning
`""` for everything satisfies the first two.

Reverting the single measurement line turns 9 of the 15 new assertions red and
leaves the 6 encodable-name controls green.

**Why this work, this session:** found by grepping the portfolio for
`_MAX_TEMP_BASE_BYTES` after hitting the same defect in `llm-eval-harness#226`.
Nine repos carry a verbatim copy of this helper; the line is the same every
time, and the work per repo is establishing what the local write-seam callers
actually catch.

**Open questions / blockers:** none.

**Next session:** the remaining copies live in `chunking-strategies-lab`,
`prompt-regression-suite`, `embedding-model-shootout`, `vector-search-at-scale`,
`python-async-llm-pipelines`, and `mcp-server-cookbook`'s `filesystem-sandbox-py`.

## 2026-09-03 — #201: the one string in the frame nobody sanitized

`to_sse` promised totality: "for any input, it returns a string that
`json.loads` accepts and that `.encode("utf-8")` accepts." It serializes with
`json.dumps(..., default=str, ensure_ascii=False)`, and the string `default=`
hands back is the last one written into the frame — and the only one never
routed through `_safe_text`.

`_json_safe` structurally cannot cover it. `_new_container` passes any value
that isn't a `float`/`str`/`dict`/`list`/`tuple` through unchanged, and that is
precisely what defers it to `default=`. The guard and the gap are the same
line: a passthrough branch in a sanitizer is a *handoff*, and nobody audited the
receiver.

`_safe_key` already had this right for its own `str()` coercion — it ends
`return _safe_text(str(key))`. So the same object was safe in key position and
unsafe in value position. One helper, one coercion, two positions, one guarded.
#193 named that exact operand-enumeration shape for `to_sse`'s two *fields*;
this is the third road into the same failure.

Reachability needed no contrivance. `os.fsdecode` maps every non-UTF-8 path
byte into `U+DC80..U+DCFF`, so a `pathlib.Path` for an ordinary corpus file with
a badly-named filename carries a lone surrogate. `RetrievalResult.metadata` is
`dict[str, Any]`, documented as free-form caller data, and lands verbatim in an
event payload. `to_sse(event).encode("utf-8")` at `demo/streaming/server.py:197`
runs after the 200 and the headers, so the client gets a truncated
`text/event-stream` with no `error` and no `done` frame — the failure #188 was
written to close.

An object whose `__str__` *raises* is the same limb and the same claim, not a
second concern: `default=str` propagated the caller's exception straight out of
`to_sse`. Both substitute rather than raise, per D-017.

**Two pieces of prose pointed straight at it.** `to_sse`'s own docstring said
"Everything else, **including the `default=str` fallback for unjsonifiable
objects**, is unchanged" — true, and simultaneously a confession: the fix named
the limb it did not touch. And `docs/architecture.md` called `_json_safe` "the
single chokepoint for frame validity" in a bullet that goes on to mention
`default=str` two sentences later. A doc that names a mechanism and then calls
something else the single chokepoint is a diff worth running.

**Why the table missed it.** `tests/test_sse_frame_totality.py` exists to run
the totality property "over a table rather than restating it in prose" — and
not one of its 21 rows reached the `default=` limb, because every row was built
from JSON-native types. The property was proven over a population that excluded
the counterexample. The new rows carry an anti-vacuous arm asserting each one
raises `TypeError` *without* a `default=` — literally the condition under which
`json.dumps` consults it — plus a floor so a later edit can't silently restore
the zero-coverage state.

The neighbour worth building here was the over-broad one: sanitize by replacing
every fallback value with a marker. It passes every "parses and encodes"
assertion and quietly destroys the diagnostic. The control row — an ordinary
object that must still render as its string — is the only thing that kills it.

One clean negative also worth recording: I swept `Document.external_id`'s
accept/reject against what a `[cite:...]` marker actually reads back, over all
69k codepoints in three placements. Zero disagreements. The #182/#197 citation-id
vein is genuinely closed.

**Next session:** #191 is a JT-gated decision-revisit; the repo is otherwise at
zero open issues.

## 2026-09-04 — Issue #203: a deduplicated doc still consumed a rank position
**Branch:** `session/2026-09-04-0724-issue-203` · **PR:** #204

#65 made a doc that a method emits twice contribute one `1/(k+rank)` term at
its best rank. It skipped the duplicate but let `enumerate` keep counting it,
so the duplicate contributed no term and still consumed a rank *slot* — every
doc after it was scored and reported one rank worse. `[A, B, B, C]` reported
`C` at rank 4 out of three distinct docs.

The tell was incoherence rather than obvious wrongness: the recorded ranks were
neither raw positions nor distinct-ranking positions but a mix of the two.
Skipping the duplicate is already the decision that a duplicate is not a rank
position; the loop simply declined to renumber after making it.

My first two hand-built examples changed the scores but not the final order, and
I nearly wrote this up as cosmetic. Searching instead of constructing settled
it: over 200 000 random rankings with one duplicate injected into one channel,
19.5% fused into a *different order* than the same rankings with that duplicate
removed, and the minimal case moves the top-1 — the result an end user sees. A
duplicate is an artifact of how a channel was built (a union of two SQL paths),
not a property of the documents, so this was a real document being penalised for
a channel's implementation detail.

The most transferable part is *why #65 missed it*. All three of its tests use
`["d1", "d2", "d1"]` — the duplicate last, where it displaces nothing — and one
of them asserts that `d2` is "unaffected at rank 2", which is true only because
nothing follows the duplicate. The population was "rankings containing a
duplicate" and the tests sampled the single position in that population where
the bug is invisible. Every test in `test_fusion.py` passes against both the old
and the new code.

Three neighbouring fixes are built and run in the new test file. Renumbering
only the recorded ranks is the tempting one, because the most legible symptom is
a rank of 4 out of three docs and it makes exactly that symptom disappear while
leaving the scores deflated; renumbering only the score is its mirror; and a
global cross-method seen-set passes every single-method test in the file while
destroying the multi-channel agreement RRF exists to measure. The local
reimplementation those neighbours run through has its own test asserting it
agrees with the real module, or it would just be a second copy drifting quietly.

Reachability, stated plainly: no in-repo channel emits a duplicate today. The
reachable surface is the public one, and #65 had already accepted this input
class and shipped a guard for it — this is that guard's other half.

`docs/architecture.md`'s D-004 bullet now says what a rank *is*: the doc's
position in the method's distinct ranking, always `1..n` with no holes.

## 2026-09-07 — Issue #205: the tie-break only worked for exact ties
**Duration:** ~24 min · **Branch:** `session/2026-09-07-0741-issue-205`

- `fusion.py`'s comment claimed "a stable, caller-order-independent ranking".
  It held only for docs whose scores compare *exactly* equal in IEEE-754 — and
  #69's own case, two mathematically tied docs, usually was not one of those.
  A running `+=` summed each doc's terms in the caller's dict insertion order,
  so two docs carrying the same multiset of terms landed an ULP apart in a
  direction the caller's ordering decided, and the doc-id tie-break never fired
  because the score had already separated them.
- Measured: 0.75% of 4000 random rankings fuse into a different order under a
  permutation of the same data; 0.57% change the top-1 document. Zero after
  switching to `math.fsum`.
- **A tie-break only runs when the primary key compares equal.** So a tie-break
  added to fix ordering instability is dead wherever the primary key is a float
  accumulation, because the accumulation itself separates mathematically equal
  values. #69 fixed the sort and left the thing that feeds it.
- **The green neighbour taught the most.** Sorting the terms before a running
  sum is fully order-independent, passes every permutation assertion I wrote,
  and returns a *different float* from the correctly-rounded answer. Order
  independence is not correctness; the separating test is the one that pins the
  value against an independent exact oracle.
- I overclaimed that oracle once — `math.fsum` returns the correctly-rounded
  sum of the *float* terms, not of the exact rationals, because `1.0/61` is not
  `Fraction(1, 61)`. Seven corpus rows went red and told me. Two oracles now.

**Why this work, this session:** rag had zero open issues, so the hunt was the
work, and the entry point was the PR merged in this same session's Phase A —
#204, the fusion rank counter. A run's own Phase A merges are the freshest
surface in the portfolio.

**Open questions / blockers:** none.

**Next session:** the `Iterable[str]` annotation permits a bare `str` as one
method's ranking, which would iterate into characters; unmeasured, and worth a
`priority:low` issue rather than a drive-by.

## 2026-09-08 — Issue #207: the layer between two tie fixes that nobody asked
**Duration:** ~30 min · **Branch:** `session/2026-09-08-1445-issue-207`

- Three tie-determinism fixes have shipped in this repo — #40 (RRF caller method
  order), #180 (SQL physical row order), #205 (the float artifact that stopped
  the tie-break ever firing). The reranker sits between two of them and was
  never asked the question.
- `CohereReranker.rerank` ended with `merged.sort(key=lambda pair: pair[0],
  reverse=True)`. No tie-break — and unlike its sibling backend, its insertion
  order is not the input order: `merged` is filled per batch in
  `response.results` order, which the API returns sorted by relevance. So among
  equal scores the ranking was decided by the API's arbitrary tie ordering and
  by which batch each candidate landed in, i.e. `batch_size`.
- **The sibling's stated reason did not transfer, and that is the whole
  finding.** `LexicalOverlapReranker` says "Stable sort so equal scores preserve
  input order — tests rely on this", and that is *true there*, because `scored`
  is built by iterating `candidates` in order. Two call sites with identical
  code can carry different contracts, because the thing they sort was built
  differently.
- **Ties are guaranteed, not coincidental.** `documents = [c.text for c in
  batch]` is all the API sees, so two candidates carrying the same text score
  identically by construction — chunk overlap, a passage indexed twice, and the
  "union of two SQL paths" `fusion.py` itself names all produce that.
- Measured: input `[D1, D2, A, Z]` with D1/D2 sharing text, a client returning
  ties in reverse input order — `batch_size=1` gives `[A, D1, D2, Z]` and
  `batch_size=2` gives `[A, D2, D1, Z]`. `batch_size` is documented as a
  request-size knob. `rerank_rank` flows into the citation payload.
- The rule now lives on the `Reranker` Protocol and is run against every backend
  by a contract test that *discovers* them from the module, because a Protocol
  docstring does not execute.
- **The sweep is the test.** The unfixed sort is red on only 6 of the 21
  `batch_size` × API-tie-order combinations — batching only matters when it
  splits the tied group, and the API's tie order only matters within a batch. A
  single hand-picked batch size would have agreed with the fixed answer 15 times
  out of 21. A companion test asserts the batching really did issue three
  requests, so the parametrize is not seven copies of one case.
- Four neighbours built and run: the unfixed sort (8 red), `reverse=True`
  carrying the position (23 red — it reverses the tie-break too), fusion's
  doc-id tie-break (23 red), and the in-batch index instead of the input
  position (11 red). Suite 1460 → 1489.

**Why this work, this session:** rag has zero open issues, so the hunt was the
work, and the entry point was #205 — merged in this session's own Phase A.

**Open questions / blockers:** none.

**Next session:** `list(response.results)` reads the results *container*
unguarded while every field inside it is validated — index bounds, duplicates,
the bool-is-int trap, score finiteness. A `results` of `null` gives a raw
`TypeError`. Same container-versus-element class as `llm-cost-optimizer#213`;
worth measuring before filing.

## 2026-09-09 — Issue #209: the schema told the operator to edit a settings table that does not exist
**Branch:** `session/2026-09-09-0808-issue-209`

`infra/postgres/init.sql` calls itself "the single source of truth the Python
indexer/retriever assume" and gave two pointers for changing the dense vector
width. Both were wrong: there is no settings table anywhere in the repo, and
neither `pyproject.toml` nor `README.md` mentions the dimension at all.

Three other places already described the real mechanism and agreed with each
other — D-003, `docs/architecture.md`, and the runtime error `to_pgvector`
raises. The schema was the outlier, and it is the worst one to be wrong,
because it is the file an operator opens first and `db.py`'s error is the only
thing that would correct them — after they have already got it wrong.

`tests/test_embedding_width_seam.py` (#194) already parses this exact file and
pins the number. Its docstring says "An operator obligation with no check is a
convention, not a contract." The obligation it enforces was stated correctly in
`architecture.md` and incorrectly in the file the test reads: a lock on the
value, none on the instructions.

The most useful thing that happened was two of my own probes coming back green,
and both rewrites came from that rather than from reading the code again. I
first keyed the scan on a verb, and it matched none of my own corrected prose.
Then I keyed it on the subject and it still missed the actual bug — twice: the
scan read only lines *starting* with `--`, and the stale pointer trailed the
column declaration; and once that was fixed, the wording turned out to be the
abbreviation "dim", which the vocabulary did not have.

So the width discussion is now the union of a structural half — the `embedding
vector(N)` line's own trailing comment, in scope because the width is declared
there whatever words it uses — and a lexical half for everything else. The
structural half is the one that carries this file's original defect, and it has
its own anti-vacuous arm for the day the column is renamed.

I also dropped a hand-listed negative arm ("settings table" must not appear)
because it false-hit on my own prose explaining the fix. The derived arm
replaces it: a width discussion that names no file fails the check that the
other half of the two-place obligation is stated, so a re-introduced settings
table is caught without a denylist.

Second finding in the same file: `external_id TEXT UNIQUE` with no `NOT NULL`,
while `indexer.py` claims "It's UNIQUE in the schema, so re-indexing the same
chunk overwrites cleanly". Postgres UNIQUE permits multiple NULLs, so the
upsert's `ON CONFLICT` never fires for one. Unreachable from Python thanks to
#182's `Document` guard; reachable by direct SQL, which is an ordinary
corpus-loader path.

**Why this work, this session:** the repo had zero open issues, so the hunt was
the work, and the surface was the PR this same run merged during Phase A. The
reranker fix led to the least-read modules, and `indexer.py` (two issues in its
history) led to the schema.

**Open questions / blockers:** none. There is no Docker on the session host, so
the eight `DATABASE_URL`-gated tests skip locally; the `NOT NULL` change is
exercised by CI's pg job.

**Next session:** nothing outstanding here. The width mechanism is now stated
identically in four places and two of them are enforced.

## 2026-09-09 — Issue #209 follow-up: my comment broke the gated pg job
**Branch:** `session/2026-09-09-0808-issue-209`

The first push turned `integration-pg` red, and the cause was mine: a new
comment in `init.sql` ended in `(#182);`, and `_split_sql_statements` ends a
statement at any line whose last character is `;`. It cut the enclosing
`CREATE TABLE` in half.

The lesson is not "avoid semicolons in comments". Rewording would have gone
green and left the landmine for whoever writes the next one — and the failure is
invisible outside the `DATABASE_URL`-gated job, which cannot run on this host at
all. The splitter is wrong, and it had no test of its own; its only exercise was
that gated job.

Its docstring said so, too: "split on `;` boundaries, **respecting `$$...$$`**".
A docstring that names the one hazard it handles is a survey of hazards, and the
one it does not name is the finding — the same lens that paid in every other
repo today.

Writing the test found a second defect. A comment-only chunk was emitted as a
"statement" and handed to `cur.execute()`. Postgres accepts an empty command
without complaint, so it was harmless *and* invisible, which is exactly what
makes it worth dropping: executing nothing is also what a split gone wrong looks
like.

The assertion that carries the most is `test_every_emitted_statement_is_balanced`
— a cut `CREATE TABLE` has unbalanced parentheses, which is precisely what
"syntax error at end of input" means. A statement count alone would be satisfied
by the right number of wrong fragments. Parentheses are counted over code only,
because the schema's comments legitimately contain unmatched ones.

The `--`-inside-a-string-literal case is declared rather than pretended: a named
test pins the known-wrong answer, plus an assertion that this schema has no such
literal so the limit stays unreachable.

**Next session:** nothing outstanding. Worth remembering that this host has no
Docker, so a repo with a gated job needs its PR status checked after pushing —
local green is not the whole gate.

---

## 2026-09-10 — a one-line fix has two arms, and the guard went on one (#211)

**Focus:** `tests/conftest.py`'s `_split_sql_statements`, the helper that feeds
`infra/postgres/init.sql` to psycopg one statement at a time.

**What got done.** #209 made this splitter comment-aware, twenty minutes before
this session started, after a schema comment ending in `(#182);` cut a
`CREATE TABLE` in half and turned `integration-pg` red. The fix was a single
line — `code = _code_before_comment(line) if not in_dollar else line` — and the
comment-awareness landed on one arm of that ternary. Inside a dollar-quoted
body the raw line was used and the `$$` scan ran against it, so a `--` comment
inside a PL/pgSQL body had its text read as code. A comment mentioning the `$$`
the body is quoted with closes the block, and the next line ending in `;`
flushes mid-function. Three statements where there is one.

That shape is reachable in `init.sql` today: it has exactly one dollar-quoted
function, and it is spelled `AS $$`. #209's own conclusion applies word for
word — rewording the comment would leave the landmine for the next person.

A second gap sat in the same scan. `re.findall(r"\$\$", ...)` matches the
untagged form only, so `AS $func$` and `AS $BODY$` — the conventional PL/pgSQL
spellings — were not dollar-quoted at all as far as the splitter was concerned,
and every `;` in the body split. Four statements where there is one. Fixing it
required `in_dollar` to stop being a bool: it now holds the delimiter's text,
because the close has to carry the same tag as the open. That requirement *is*
the fix. A scan that toggles on any `$…$` reads a bare `$$` inside a `$func$`
body as a delimiter, when tagging exists in Postgres precisely so that a body
can contain `$$` — and that wrong version is green on all four tagged rows.

The block-comment case is declared rather than fixed, the same way the
`--`-inside-a-string-literal limit already was: a named test pinning the
known-wrong answer plus an assertion that `init.sql` contains no `/*`, so the
declaration cannot quietly become a live bug. A helper that pretends to lex SQL
is worse than one whose limits are written down, and that was #209's argument,
not a new one.

**Two process notes.** I falsified each half separately rather than reverting
the whole diff. Reverting both at once would have shown five red and said
nothing about independence; reverting one arm showed the four tagged rows stay
green, which is what proves these are two fixes and not one wearing two hats.
And I guessed a number in an assertion — 11 statements for the real schema —
where the answer is 8. It is now measured on both the parent commit and this
one, because a widened delimiter scan can only ever keep a body together, never
break one apart, so "unchanged" is the actual claim being made.

**Why this was prioritized.** `rag-production-kit` has zero open issues, and
the freshest surface in the portfolio is the PR merged at the top of the same
run.

**Open questions / blockers:** none. This helper is exercised only by the
`DATABASE_URL`-gated job, and there is no Docker on the session host, so all
three failures were invisible to a local run and to every other CI job. Both
ruff versions were checked — the local venv is 0.15.13 and CI's unpinned
install resolves to 0.16.6 today, which is the skew that produced #209's own
follow-up commit.

## 2026-09-11 — one word of a two-word rule was never swept (#213)

**What got done.** Both of this repo's latency write boundaries state the same
rule in the same words: a value "must be a finite non-negative number". Ten issues
then carried the *non-finite* half of that sentence to every read and egress
boundary in the package. The *non-negative* half never left the write site.

Both guards exist because the data can arrive without meeting them. `CostRecord`
and `PhaseTimings` are public dataclasses with no `__post_init__` — deliberately,
because `TelemetryStore.since` rebuilds records from SQLite rows — and that is the
stated premise of the two issues that added the read-boundary guards. The premise
covers everything the write guard checks, not the one clause that got ported.

So `PhaseTimings(total=[-5.0, 1.0])` published `p50_ms = -2.0` straight through to
`dump_summary_json`; a record carrying `total_latency_ms=-5000.0` survived the
SQLite round-trip into the published aggregate; and the dashboard's SVG drew a
point at y=9545 inside a 240-pixel image. With two samples the negative *becomes*
the reported number. With twenty it is invisible and still drags every percentile
down, which is the version that matters — a latency SLO computed from that window
reads better than reality and nothing in the output names the sample responsible.

**Three judgement calls.** The clause went where the *domain* is known, not at the
first place it would have worked: `telemetry.percentile` is a general percentile
helper, and `percentile([-5, 5], 0.5) == 0.0` is the right answer for a delta or a
drift. Guarding there would reject valid input, which is worse than the gap, so
there is now a *passing* control asserting signed samples still work — and the
neighbour that guards in the helper instead goes red on exactly that control. The
chart clamps geometry rather than rejecting, because the table row and `/json`
still carry the unclamped number; a clamp that is the only account of the data
would be its own lie. And `_render_dashboard_html` now degrades instead of
propagating: a metric boundary that refuses is right for a file you publish and
becomes a bare 500 and a blank page when an HTTP handler is upstream of it, which
is the failure mode the `/json` sanitizer was added to prevent. The summary row is
replaced by a named error; the chart and table still render.

**The fourth site was found by the lock, not by me.** I filed the issue with a
hand-written list of three boundaries. The inventory check — which collects every
"non-negative" rejection in both modules from the AST and hard-pins the set — came
back with a fourth on its first run: negative token counts summed straight into
the published aggregate as `total_prompt_tokens: -4900`. The member my list missed
has the least arguable consequence of the four. A negative duration can at least
be read as a clock artifact; a negative token count cannot be read at all.

**And one neighbour caught a gap in my own fix.** I clamped both chart axes and
every row of my test table held the timestamps increasing, so the neighbour that
clamps `y` and not `x` came back *zero red*. The renderer takes its time span from
the first and last element and does not sort, so an out-of-order record drives `x`
out of the box exactly as a negative latency drives `y` out. One operand of two,
in the fix for a one-clause-of-two bug.

**Why this was prioritized.** `rag-production-kit` has no open issues at all, so
the work came from hunting. The splitter merged this morning was checked first and
is genuinely closed — its population really is the one `init.sql` — so the hunt
moved to the telemetry boundaries, which is where ten issues of sweeping had left
a seam nobody had stated out loud.

**Open questions / blockers:** none. Giving the two dataclasses a `__post_init__`
would close this at the source, but their openness is load-bearing for the SQLite
loader and is the premise two earlier issues reason from; that is a design change
needing its own evidence, not a bug fix.

## 2026-09-15 — Issue #215: the same event reported both ends of the range
**Duration:** 6 min (measured) · **Branch:** `session/2026-09-15-0737-issue-215`

**How it was found.** rag had zero open issues, so this was hunted. I built a
six-row input table for `rerank_delta_ndcg` and printed the displacement column
rather than reasoning about the code. The defect is only visible as a *pair* of
rows: `[a,b,c] → [x,y,z]` reports `0.0` and `[] → [x,y,z]` reports `1.0`. Those
are the same event — the reranker returned ids it was never given — at opposite
ends of the range. Either row alone looks defensible; reading the `else 1.0` arm
in isolation I would have called it a harmless degenerate default.

**What made it a defect rather than a style point.** The module's own duplicate
guard, four lines above, argues that `1.0` is a *meaningful ceiling*: a duplicate
pushes the value "past its documented 1.0 ceiling (a dashboard would read
'improved beyond the input ideal', which is impossible)". So the module already
treats 1.0 as a real maximum, and then uses that same value to mean "undefined".
The README says this number exists "for telemetry", so a dashboard is the
intended reader.

That comment's last sentence also named the posture the fix had missed: "fail
loud at the seam, matching the `k`, `length_penalty`, and Cohere
non-finite-score guards in this module (#98)". Four seam guards, all raising.
This was the one degenerate shape that didn't — and the one that failed in the
flattering direction.

**The neighbour that taught me something.** I built two wrong variants. The
over-broad one — guarding `not before_list` without the `and after_list` clause
— fails four arms including the pre-existing `test_rerank_delta_handles_empty`,
because both-empty is a legitimate production state. The other one passed
*everything*: moving the guard to the `ideal <= 0` site, after the `n == 0`
early return, is behaviourally identical, since the early return has already
taken the both-empty case. I had written a test named
`test_the_guard_is_ordered_before_the_n_zero_early_return`, and it passes for
both placements. A neighbour that passes every arm isn't always a gap in the
tests — sometimes it proves the test's *name* claims more than the test pins.
Renamed it, and wrote the measured equivalence into its comment.

**Shipped.** A `ValueError` at the seam alongside the other four guards, eleven
tests including the full variant table with the two opposite-end rows sitting
side by side, and explicit no-change arms for identity, reversed, all-foreign,
`after`-empty and both-empty. Four arms go red against the unfixed code.

**Suite:** 1575 → 1586 green (8 pg-marked skipped); ruff and `ruff format
--check` clean. rag has no mypy gate — its CI is ruff + pytest + the demo's npm
typecheck, and the gate sets are not uniform across the portfolio.

## 2026-09-21 — Issue #217: the relevance scale read the wrong list
**Duration:** 8 min (measured) · **Branch:** `session/2026-09-21-0742-issue-217`

**How it was found.** rag had no open issues, so this was hunted, starting from
the reranker fix this session had merged forty minutes earlier. I built the
variant table for `rerank_delta_ndcg` and read the column. The row that caught my
eye was `["a","b","c"] → ["a","b","c","x"]` reporting `1.0000` — a reranker
emitting an id it was never given, reading as "kept the input order". I was about
to file that as an observability gap.

Then I ran one more row: the same reversal with a thousand ids appended. It read
`0.9995` instead of `0.7900`. The row I had noticed was a symptom; the padding
sweep is what exposed the mechanism.

**The mechanism.** `rel[before[i]] = n - i` with
`n = max(len(before_list), len(after_list))`. `n` is the *scale*, so a longer
`after` inflates every relevance to `n, n-1, n-2, …`. Values that large with a
fixed absolute gap have a shrinking *relative* gap, and nDCG is a ratio of
weighted sums of them — so the score compresses toward `1.0`, which this module
documents as "no change". A full reversal of a three-id input read `0.789998`
unpadded, `0.961643` at ten, `0.999532` at a thousand, `0.999953` at ten
thousand. The reversal is identical in every one. Every other reordering
converges the same way.

The fix is what the comment two lines above already said: relevance comes from
the *input position*, so `n` is `len(before_list)`.

**An existing invariant hid it.** `test_distinct_id_inputs_stay_within_unit_interval`
pins the documented `[0, 1]` range and is green on every wrong value here,
because `ideal` and `actual` are built from the same inflated `rel`. The bug
moves the value *within* the interval. Worth asking of every range lock: which
wrong values does this interval contain?

**And the untested branch was discoverable mechanically.** Every case in the
suite had `len(after) <= len(before)` — exactly where `max(...)` and
`len(before_list)` agree. When a fix changes an expression, enumerate the inputs
where the old and new expressions disagree and ask which tests live there. None
did.

**What is pinned is the property.** A fixed reordering's displacement is
invariant to padding. A single number would only record which padding I happened
to pick; the literal rides alongside, taken from the unpadded case that was
already right.

**Two deliberate scope-downs.** I did not make foreign ids raise: #215 left
`["a","b","c"] → ["x","y","z"]` at `0.0` on purpose and used it as the contrast
row that made the empty-`before` `1.0` look wrong. And I did not add a foreign-id
count here, because it adds a field — filed as #218.

**Anti-vacuity.** 13 arms red against the pre-change tree, 12 green — and the
green ones are green by design: the `padding=0` control, the identity
permutation, the `[0, 1]` lock that structurally cannot see this, and the
"nothing moves where the two scales agree" table. That last one looks like dead
weight in an anti-vacuity run and is the only thing that catches the
`n = min(...)` neighbour, including via a pre-existing #215 case. A green arm in
the historical run is not automatically a useless arm.

Three neighbours built and run: `len(after_list)` (16 red), `min(...)` (3),
`max(...)` left in place (13).

**Suite:** 1586 → 1611 green, 8 pg-marked skipped. ruff and `ruff format --check`
clean.

## 2026-09-22 — Issue #218: the count I was about to argue out of existence
**Duration:** see the issue's plan/close comment timestamps · **Branch:** `session/2026-09-22-0728-issue-218`

`RerankDelta` now reports both set differences — `n_foreign` for ids in `after`
that `before` never held, `n_dropped` for ids in `before` missing from `after`
— as counts that default to zero and are reported rather than raised. The
headline case is the one the issue opened with: `["a","b","c"]` reranked to
itself and reranked to itself plus 1,000 invented ids are **identical on all
four existing fields**, `n_input=3, top_k_overlap=3, top_k_size=3,
ndcg_displacement=1.0`. A perfect telemetry row for a reranker emitting a
thousand candidates it was never given.

The interesting part of this session was AC3, which asked me to decide and
record whether the symmetric case — a truncating reranker — gets its own count.
I had the answer drafted before I started: *no count; truncation is never
invisible, only conflated with reordering, because every truncation strictly
lowers the displacement.* That sentence is a prose assertion, so I ran it
instead of writing it. Over all 304 ordered subsets of a five-id `before` at
`k=3`, zero collision classes span different output lengths — the draft
confirmed. Then I asked which population that search had actually walked, and
re-ran it at seven ids and `k=5`: **360 classes where a truncating and a
non-truncating output agree on all four fields to the last bit.** The smallest
is a reranker that silently lost document `e` and one that returned all seven
reordered, both reporting `ndcg_displacement=0.9374720354963293`. The draft was
true of the corpus I happened to pick and wrong about the general case, and
nothing in the first search warned me — the space has a size knob, and turning
it once is the difference between an empty result and a finding.

The mechanism is worth remembering: `top_k_size = min(k, n_input, len(after))`
is the only field that can reveal a short `after`, and it stops being able to
the moment `len(after) >= k` — which is the ordinary operating region of a
top-N reranker, not an edge case.

The design was also settled by an unexpected question. I first wanted
`n_output` alongside `n_foreign`, which is more primitive and makes the set
algebra complete. Then I asked what its default would be: `n_output = 0` means
"the reranker returned nothing", a real and alarming value standing in for an
unmeasured one — exactly the fabricated-extreme default we ruled out twice over
in `llm-cost-optimizer`. `n_dropped = 0` means "nothing was dropped", which is
simply true of a hand-built delta. AC4's "verify the field's default keeps
`RerankDelta(...)` constructible" turned out not to be a constraint on the
design but a test of it: a field whose zero cannot be honest is the wrong field.
Nothing was lost — `len(after)` is exactly `n_input - n_dropped + n_foreign`,
pinned across seven shapes.

One existing test had named this issue as its own follow-up, asserting
whole-dataclass equality under the docstring "which is the follow-up's premise".
It had to move, and it was right — so I narrowed its scope rather than deleting
it: it makes the same claim over the four fields it was written about, and now
also pins that `n_foreign` is what ends the blindness.

Ten new arms; suite 1620 → 1621. Nine of ten go red on a plain revert, but most
of those die on a missing attribute, which is a weak signal for a field
addition — the real discrimination is three neighbours built and run: counts
from a length difference (3 red, because an equal-length swap drops one id and
invents another), counts sliced to the top-k window (6 red, because `k` is the
caller's knob), and the single-count version omitting `n_dropped` (6 red).

Worth recording as a mistake: I pasted eight expected displacement values at
sixteen digits into the "nothing moved" arm, taken from a table I had printed at
six. Three were wrong. The fix was to load the pre-change `reranker.py` from a
copy and print `repr()` of each value — never retype a float at higher precision
than you printed it.

**Open questions:** none. Whether either count should surface in the SSE
citation payload or the demo is a consumer-facing shape question and was
explicitly deferred.

## 2026-09-22 — Issue #218, correction: my own assertions were host-dependent
**Branch:** `session/2026-09-22-0728-issue-218` (follow-up commit, no force-push)

CI went red on the PR I had just opened, and it was my assertions rather than
the code. Two arms failed on `unit (3.11)`: the displacement literal
(`0.9374720354963293` locally, `...91` in CI) and the collision-class count
(`360` locally, `346` in CI). Membership of a collision class turns on *exact*
float equality, so the count is a property of the host — `math.log2` and float
summation differ in the last ULP across libm builds, and my venv is CPython
3.14 on arm64 while CI runs 3.11 on x86-64.

That is the "host-environment assertions are not tests" trap, and I walked into
it with numbers I had measured myself. A measured number is not automatically a
portable number, and the more digits you pin the less portable it gets.

The fix was to ask which part of the claim is platform-independent. That the two
values are bit-identical *to each other* is — both come out of the same
arithmetic on the same inputs — so `hex() == hex()` stays. The absolute value is
not, so it became `pytest.approx(..., rel=1e-10)`. The class count is not, so it
became a floor of 300, with the observed range (346–360) written into the
failure message so the next reader knows a genuinely low number means the metric
changed rather than the platform.

The `reranker.py` docstring and `docs/architecture.md` were edited in place;
`MEMORY/` is append-only, so D-019's `measured:` field still says 360 and this
entry is the correction.

## 2026-09-23 — Issue #221: `started_at` was a frozen literal
**Duration:** ~8 min (measured) · **Branch:** session/2026-09-23-0733-issue-221

- `evals/run_eval.py` wrote `"2026-05-16T00:00:00Z"` into `started_at` for every run ever produced, since the file was created. The determinism defence dies on the record's own contents: `git_sha` and `run_id` both move on every commit, so the artifact was never byte-stable — it was just self-contradicting, asserting a run in May against a commit from September.
- The module docstring claims the shape matches `eval_harness.runner.RunResult`. The *key set* matched perfectly, which is why no shape check ever caught it; upstream populates the same field with `started_at or utc_now_iso()` and a caller override. This was the one field where the declared parity was false.
- Fixed by stamping the real UTC time with a caller override, resolved once in `write_runs` so one invocation is one stamp. Recorded as D-020.

**Why this work, this session:** running the documented command and reading *which fields moved* is the cheapest probe there is, and the field that refused to move was the one claiming to be a measurement.

**Open questions / blockers:** none. The committed `evals/baselines/` and `evals/current/` keep their original stamps deliberately — they record runs that happened.

**Next session:** the reranker was re-examined and is clean; the eval writer is now the freshest surface here.

## 2026-09-24 — Issue #223: the quickstart import lock now reads the README
**Duration:** ~32 min · **Branch:** `session/2026-09-24-0717-issue-223`

- `test_readme_quickstart_imports_resolve` checked four names typed into a tuple beside it, under a comment pinning them to "line 115 in README.md". The README actually carries six `from rag_kit import …` snippets naming sixteen distinct top-level names, and the one the tuple walked had moved to line 150. The check could only fail if someone edited the check.
- Replaced the tuple with a discovery over `README.md`. It handles both spellings the document uses — the top-level one and `from rag_kit.db import connect`, whose module is in none of the nine submodule anchors and so was pinned by nothing at all — hands each statement to `ast` rather than splitting on commas, and allows leading whitespace, because one of the six snippets is indented inside a continued example block.
- Added a corpus arm that counts statements per spelling against a floor. Three simulated edits that the old suite passed cleanly all turn the new one red: dropping the `to_sse` re-export, adding a name to an unwalked snippet, and renaming `rag_kit.db.connect`.

**Why this work, this session:** #223 was filed last session with the measurement already in the body and was unblocked the moment Phase A merged #222, so it was the cheapest high-quality issue in the priority tier.

**Open questions / blockers:** none. All seventeen names resolve today — this closed a latent gap, not a live `ImportError`.

**Next session:** nothing outstanding on this issue. Worth noting that porting the sibling fix from `chunking-strategies-lab` verbatim would have walked five of six snippets; the ported regex was only caught by running it and printing what it found.

---

### 2026-09-25 — #225: a refusal that told the caller two equal numbers were unequal

`Refusal.detail` is prose asserting an ordering, produced by a gate that
compares at full float precision. Rendering both sides at a fixed four places
made the sentence contradict itself at a near miss — `top_score=0.8500 below
threshold=0.8500`. That string is what a caller gets back when they ask why a
query refused, so it was wrong in exactly the situation where it matters most.
Nothing in the suite could have caught it: the verdict is correct in every
colliding case, and the stored floats were right all along.

Both generator backends now render through a local `render_comparison`, which
widens only while the two values look the same and always shows both sides at
the same precision.

The interesting part was *not* copying the two sibling fixes this class already
has elsewhere in the portfolio. Two of their arguments are false here. Their
helper defaults its width; this module renders at four places where they render
at three, so a default would have quietly narrowed every refusal — the same
regression `llm-eval-harness#252` shipped. And both bound their widening loop at
17 decimal places, justified by operands that live near magnitude 1. This repo's
scores are unbounded finite floats, and at `1e-5` — an ordinary fused score —
two adjacent doubles still collide at 17 places and need 25. The `repr` fallback
is load-bearing here rather than a formality, so it gets its own arm.

Six wrong neighbours were built and run rather than reasoned about. The most
useful result: against the "widen only one side" neighbour, an arm checking the
*ordering* reads correctly fires on 2 of 5 rows, while an arm checking the two
sides have the *same number of decimal places* fires on all 5. And the second
row that does catch it catches it for an unpredicted reason — rounding the
narrow side away from zero flips the comparison on a negative score. A table
built only from positive numbers would never have shown that.

**Open question for JT.** This repo's `MEMORY/core_decisions_ai.md` does not
parse as YAML, and did not before this change either: D-017's
`related_issues: [#188, #106, #5]` is an unquoted bare-`#` flow sequence.
`portfolio-ops` D-010 settled this for `followups` in `full_history_ai.md` and
explicitly scoped itself there, so this file and key are uncovered. The new
D-021 entry quotes its items and parses standalone. Worth checking the other
eleven repos next session.

## 2026-09-28 — Issue #227: frozen records sharing containers
**Duration:** ~24 min · **Branch:** `session/2026-09-28-0734-issue-227`

- All five frozen records with a container field held the caller's object.
  `frozen=True` stops a rebind and nothing else, so each stayed editable in place.
  They now copy at their own constructor — deeply over `dict`/`list` for the four
  `dict[str, Any]` rows, and with a plain `dict(...)` for `CostRecord.per_phase_ms`,
  whose declared element type is `float`.
- The issue named two containers shared between records across internal seams.
  There are four, and the two it did not name reach the wire: `_chunk_to_event`
  put the retrieval result's live `metadata` and `ranks` into the `retrieved`
  event's payload, so editing that result changed the SSE frame of an event that
  had already been yielded.
- The first draft ported the copy recursively from `llm-eval-harness`, and this
  repo's own SSE totality suite went eight red — deep nesting raised and a
  circular payload never terminated. The neighbouring function in the same file
  had already been rewritten iteratively for exactly that reason.

**Why this work, this session:** it was the repo's only open issue, and the PR it
was blocked behind merged in this session's Phase A.

**Open questions / blockers:** none. `llm-eval-harness#259` was filed — the source
of the port is still recursive, and a cyclic `provenance` raises from `Example`'s
own constructor.

**Next session:** `llm-eval-harness#259` is unblocked once that repo's PR merges.

## 2026-09-29 — #229: the copy walked two kinds and the seam it feeds walked three (~11 min)

Found by reading the scope D-022 had written down for itself, forty minutes after
it merged. `copy_json_value` recursed over `dict` and `list` only, and its
docstring priced the exclusion of `tuple` at the loss of a `namedtuple`'s class,
citing `llm-eval-harness`' D-027. Fifteen lines later the same paragraph observes
that "this package's write seam is *lenient* where that one is strict:
`_json_safe` coerces a tuple to a JSON array rather than refusing the record."

Both halves are true, and they point in opposite directions. The leniency is what
makes the limitation **reachable** — the argument the docstring makes — and it is
the same leniency that makes the price **zero**, which nobody checked.
`streaming._new_container` line 690 has been flattening every tuple to a list all
along, under the comment `# tuple -> list, matching what json.dumps does anyway`.
The class was gone before any consumer saw the payload. And the test the docstring
already applies to a `dict` subclass eight lines above — equal to its base,
identical JSON, nothing observable through this package changes — is a test a
`namedtuple` passes.

The harm was D-022's own headline. Its rationale leads with "editing a
`RetrievalResult` changed the SSE frame of an event that had already been
yielded"; a payload of `{"k": ("a", inner_list)}` still did exactly that, and so
did a `set` through `default=_safe_fallback`. Both reproduced firsthand before
filing.

The fix replaces a list of kinds with a rule: is the container mutable, and can it
reach a mutable one. `dict` and `list` answer yes twice; `tuple` answers **no
then yes**, which a rule phrased as "copy the mutable containers" cannot express;
`set` answers yes then no; `frozenset` answers no twice. And a new standing
invariant, derived from both functions' ASTs rather than pinned by hand: **a copy
may not walk fewer kinds than the seam it feeds.**

Two process lessons. **A partial revert is not a revert** — reverting only the
entry guard was 0 red and I nearly reported my own arms as vacuous; every harm
case reaches its container as a *child*, so the inner branch still handled all of
them. And **a neighbour probe found an arm I did not have**: freezing tuples in
discovery order was 0 red, because every tuple arm I had written put a `dict` or
`list` between the two tuples, and on that shape either order works. Directly
nested is the separating case, and the assertion has to be on the type two levels
down — the values are right either way.

One neighbour turned out redundant rather than wrong: walking into a `set` is 0
red and correctly so. So the premise got pinned instead — Python refuses to put a
mutable container, or a tuple containing one, into a set at all. Recorded as D-023,
amending D-022 rather than superseding it.

## 2026-09-30 — Issue #231: --write-baselines and --post-comment cannot share a run (D-024)
**Duration:** ~4 min · **Branch:** session/2026-09-30-0813-issue-231

- With both flags, the PR comment diffed the last committed `evals/current/` run against the baselines this invocation had just overwritten, flagging regressions the run never produced, at exit 0. The combination is now refused at exit 2 before any suite runs; each flag alone is unchanged.

**Why this work, this session:** rag is priority-tier with no open work; found by hunting the eval gate's flag combinations.

**Open questions / blockers:** none.

**Next session:** none queued.

## 2026-09-30 — Issue #233: the benchmarks Status table says where each number lives
**Duration:** ~3 min · **Branch:** session/2026-09-30-0832-issue-233

- `docs/benchmarks.md` marked all five metrics "pending" against #2/#6/#7, all closed, while the README published the eval baselines. Each row now names its source (eval baselines; telemetry by design; the streaming bench) and the one unmeasured metric cites the new open #234. A lock ties each baseline-backed value to its JSON.

**Why this work, this session:** found reading the numbers beside the claims in priority-tier repos.

**Open questions / blockers:** merge #232 first (MEMORY conflict only).

**Next session:** #234, the reranker-lift benchmark.

## 2026-09-30 — Issue #234: reranker lift, measured
**Duration:** ~2 min · **Branch:** session/2026-09-30-0835-issue-234

- `scripts/bench_reranker.py` measures `LexicalOverlapReranker`'s recall@k lift over the retriever's own order: on the multi-hop fixture recall@1 goes 0.438 → 0.500 and recall@3 0.625 → 0.750, with no regressions; the eval golden set is saturated at 1.000 and the table says so. It's framed as a lexical stand-in on synthetic data, not a cross-encoder number.
- The table is locked to a live re-render, the Status row and README sentence to the rows, with identity and reverse rerankers as vacuity controls.

**Why this work, this session:** it was the one genuinely unmeasured metric in the benchmarks Status table (#233).

**Open questions / blockers:** stacked on #235; merge #232, then #235, then this.

**Next session:** none queued.

## 2026-09-30 — Issue #237: the README generation snippet can answer
**Duration:** ~0 min · **Branch:** session/2026-09-30-0916-issue-237

- The snippet used `threshold=0.05` on fused retrieval scores, which top out at 2/61 ≈ 0.033 with RRF k=60, so it refused every input. It now uses the 0.02 default with a note on the scale, and locks keep both the default and the snippet's call answerable.

**Why this work, this session:** found by the fresh-clone Quickstart audit.

**Open questions / blockers:** #232, #235 and #236 are open here too (MEMORY conflicts only; #236 is stacked on #235).

**Next session:** none.

## 2026-09-30T09:38:50Z — #239: the Quickstart's compose step didn't wait for Postgres

The Quickstart ran `docker compose up -d` under a comment saying it "waits for
pg_isready". It doesn't: `up -d` returns as soon as the container starts, and the
compose healthcheck only holds anything up under `--wait`. On a first start
Postgres is still initialising and loading the schema, so the Python snippet
right below could fail to connect. The Quickstart now uses `up -d --wait`, and
its comment names the real schema file, `infra/postgres/init.sql`. Separately,
the telemetry examples write `./telemetry.db` into whatever directory you run them
from (the checkout, if you follow the README), and nothing ignored it. It is now
gitignored. A new test pins both points.

## 2026-09-30T10:01:05Z — #241: .env.example listed one of four variables

This repo already had a `.env.example`, so the portfolio survey counted it as
done, but it listed only the database URL. The code also reads the Anthropic key
(generator and query rewriter), the Cohere key (reranker, mentioned nowhere in
the docs) and a GitHub token (the eval runner's PR comment). All four are listed
now, the README's reranker paragraph names the Cohere key, and a test derives the
variables from source so the file can't fall behind again. Part of
portfolio-ops#80.

## 2026-10-01 — Issue #243: bench_reranker refuses a repeated k; the saturation note stops denying a measurable regression
**Duration:** ~3 min · **Branch:** session/2026-10-01-0752-issue-243

- `--k 1,1` counted every query twice (`n_queries` 16 for an 8-question fixture), because `per_k` merged the repeat while the loop appended once per occurrence. Both `_parse_ks` and `measure` now refuse a repeated k.
- The note under the saturated fixture said it "cannot show lift in either direction", but the bench's own test measures a regression on that fixture. It now says it cannot show an *improvement*, and that a regression would still show. `docs/benchmarks.md` was regenerated and only that line changed. 6 new arms; four revert probes are all red.

**Why this work, this session:** PR #236 was merged in this run's Phase A, and the hunt over it found both.

**Open questions / blockers:** none.

**Next session:** the `CostRecord` bare-constructor `ts` finding from the same hunt.

## 2026-10-01 — Issue #245: the store holds a bare `CostRecord` to `build`'s `ts` rule
**Duration:** ~6 min · **Branch:** session/2026-10-01-0758-issue-245

- #184 guarded `ts` in `CostRecord.build`, but the public bare constructor skips `build`. As a result, `TelemetryStore.record` stored `ts=inf` in every `last_24h` window and `-inf` in none, and a NaN raised a raw `sqlite3.IntegrityError`. `record` now applies the same `_checked_ts` rule (same message) and refuses a NaN in every `REAL NOT NULL` column; a test reads that column list from the schema.
- The check lives in `record`, not `__post_init__`, because `since()` rebuilds stored rows through the constructor and must still read old rows. 19 new arms; five revert probes all red.

**Why this work, this session:** found by this run's hunt; the #184 test docstring's premise ("the only way a caller can") was contradicted by D-022.

**Open questions / blockers:** none. Merge #244 first, then this one (both append to MEMORY).

**Next session:** none queued in this repo.

## 2026-10-01T08:52Z — #247: atomic writes created every file owner-only

`atomic_write_text` built its temp file with `NamedTemporaryFile`, which always
creates mode 0600 whatever the umask, and the rename carried that onto the
target. Every file it wrote was owner-only, including the telemetry and
phase-timing JSON written for a log-tailer to read, and overwriting an existing
0644 file quietly demoted it to 0600. The temp file is now created with mode
0666, so the kernel applies the umask, and on an overwrite it takes the existing
file's mode before the rename. New tests cover two umasks and four existing modes
through the helper and both dump methods. Part of portfolio-ops#81.

## 2026-10-01 — Issue #249: --post-comment refuses bad input before rewriting evals/current/
**Duration:** ~3 min · **Branch:** session/2026-10-01-0900-issue-evalorder

- `run_eval --post-comment` without `--repo`/`--pr`, or without `eval-harness` installed, exited 2 only after rewriting the committed `evals/current/*.json`. Both refusals now run with the other input checks, before anything is computed or written. The test named "exits 2 before writing anything" now actually checks that, and a twin covers the missing `--repo`/`--pr` case. The revert probe is red (4 failed).

**Why this work, this session:** found by this run's second hunt wave.

**Open questions / blockers:** none. This branch appends to MEMORY like the other rag PRs from this run, so merge it after them.

**Next session:** the streaming pipeline's `except` block can still end a stream without its `error` event when `str(e)` raises.

## 2026-10-01 — Issue #251: the stream's terminal error event survives an unstringable exception
**Duration:** ~4 min · **Branch:** session/2026-10-01-0920-issue-strerr

- If an exception's `__str__` itself raised, `StreamingPipeline.run` escaped after `retrieving` and sent no terminal event. The error message now goes through `_safe_fallback`, the helper #201 wrote for this exact failure at two other positions. 3 tests; revert probe red.

**Why this work, this session:** found by this run's second hunt wave; it's in scope under D-017.

**Open questions / blockers:** none.

**Next session:** none queued.

## 2026-10-02 — a bare string is refused where a collection of ids is expected (#253)

`rerank_delta_ndcg("doc-7", "doc-7")` measured five one-character ids and
reported a perfect 1.0. Mixing it with `["doc-7"]` set off D-019's foreign and
dropped alarms, and `"doc-77"` was told it held duplicate ids. The issue named
that function. Grepping the package for the same annotation found a second
exported one: `reciprocal_rank_fusion({"bm25": "doc-7"})` fused `d`, `o`, `c`,
`-` and `7` as five documents. Both now raise `ValueError` through one helper.
The message names the parameter (and the method, for fusion), shows the value,
and gives the working spelling. Every other collection behaves as before.
23 new tests; reverting the reranker guards turns 9 red and reverting the
fusion guard turns 4 red.

## 2026-10-02 — the test session fails if any test rewrites a committed file (portfolio-ops#79)

Ported from python-async-llm-pipelines#115, where a test overwrote a committed
artifact on every CI run. The overwrite only happened on Linux, so nobody
noticed. `tests/_committed_files_guard.py` records a hash of every git-tracked
file when the session starts and fails the session if any changed or
disappeared. It covers every tracked file, not only `docs/`, because committed
outputs live in different places in each repo and no current test writes any of
them. A self-test runs a real inner pytest session in a throwaway git repo
using the same guard file. A test that writes a tracked file fails that
session, a test that deletes one fails it, and a test that writes only under
`tmp_path` passes. Checked here by running a throwaway test that appended to
`README.md`: the session failed and named the file.

## 2026-10-02 — a citation id with ". " no longer breaks its own marker (#256)

A document id such as `faq.md#Q3. refunds` is accepted, and the citation reader
recognises `[cite:faq.md#Q3. refunds]`. But the sentence splitter ran first and
split at the ". " inside the marker, so every answer citing that chunk was
refused as having an uncited sentence. Splits that fall inside a marker are now
skipped. My first fix swapped the markers out for placeholder characters, and
one of my own tests showed that would corrupt text already containing those
characters. The shipped fix works on positions instead. 15 new tests.

## 2026-10-02 — quoted or bracketed endings no longer get a grounded answer refused (#258)

The template generator removed a sentence's final punctuation and appended the
citation marker. A sentence ending in punctuation plus a closing quote or
bracket, such as `... "restart the server."`, kept both, so the marker landed
after them. The sentence splitter then separated the claim from its marker and
refused a fully grounded answer, on a code path marked as unreachable. Such
sentences now get the marker before the closing tail. Every other sentence
renders exactly as before, including all ten in the committed eval corpus.
7 new tests.

## 2026-10-02 — a rewriter can't return a bare string as its sub-queries (#260)

A custom query rewriter that returned one query as a plain string, rather than a
tuple, made the retriever run one search per character and fuse the results.
`RewriteResult`, which every rewriter returns, now refuses that shape. 8 new
tests, including one through the retriever showing no search runs.

## 2026-10-05 — three sentence endings the citation check couldn't see (#262)

The citation check splits an answer into sentences and requires a `[cite:...]`
marker on each one. It missed three ways a model ends a sentence, and in each
an uncited claim was glued onto the next, cited sentence and passed:
Chinese and Japanese text with no space after `。`; endings like `.**`
(markdown bold) or `.")`; and a marker placed right after the full stop
(`days.[cite:doc1] Next claim.`). The splitter now recognises all three. A
full stop still needs a following space, so decimals are safe, and Japanese
`「…。」と言った` stays one sentence. One list of closing characters now feeds
both the splitter and the template writer, so they can't disagree again.

## 2026-10-05 — the reranker bench's Δ column adds up (#264)

The reranker benchmark printed each recall to three decimals and a Δ computed
from the unrounded values. At k=2 that gave `0.625 → 0.688` with `Δ +0.062`.
The Δ is now the difference of the two printed numbers. The committed table
uses k=1,3,5, where the numbers already agreed, so it doesn't change.

## 2026-10-05 — the streaming demo can run more than one query (#266)

The streaming demo's server told the browser to keep the connection open but
never said how long the response was, so the browser could never tell the
stream had ended. The page's Go button only re-enables when a stream ends, so
the demo allowed one query per page load. The server now closes the
connection at the end of each stream. A test reads a full response twice in a
row, which hung before the fix. The existing test helper had worked around the
hang without anyone filing it.

## 2026-10-05 — the dashboard says which port it's on (#268)

With `--port 0` the dashboard lets the operating system pick a free port, but
its startup message printed port 0, where nothing listens. It now prints the
port it actually bound. The test that had accepted ":0" now follows the
printed address and checks that the page loads.

## 2026-10-05 — running the tests can't wipe another project's table (#270)

If `DATABASE_URL` was set in your shell, say for another project, a plain
`pytest` ran this repo's database tests against it, and their setup dropped a
table called `documents`. Another app's data in that table was destroyed. Plain
`pytest` now skips the database tests unless you ask for them with `-m pg`,
which is what CI and the README already do. The test setup also refuses to
drop a `documents` table that doesn't look like this project's. Two of my own
checks were initially testing nothing, and I caught and fixed both.

## 2026-10-05 — the eval runner's dry run survives the env template (#272)

Without a GitHub token, `run_eval --post-comment` prints the comment instead of
posting it. The env template shipped a fake token, so loading the template
made the runner try to post with it and fail. The token now ships empty, and
the test that required a placeholder there requires it to be blank.

## 2026-10-06 — the demo script stops the server it starts (#274)

With `--launch-server`, the demo script starts the streaming server, fetches
one stream from it and exits, but it never stopped the server. The server kept
running in the background. On the next capture the new server could not get
the port and crashed with its error showing in the recording, while the fetch
quietly read the old server and the script reported success. The script now
waits until its own server says it is listening, fails instead of fetching
from someone else's server, and stops its server when the stage ends.

## 2026-10-06 — posting eval results to GitHub can no longer hang (#276)

`run_eval --post-comment` made its two GitHub requests with no timeout. A
connection that was accepted but never answered would hang the eval job
until CI killed it; through a deliberately silent proxy it was still waiting
after 45 seconds. Both requests now give up after 30 seconds, the same limit
the eval harness's own comment poster uses, and a timeout or an unreadable
response is reported as a normal error or warning instead of a crash.

## 2026-10-06 — a dashboard that cannot start no longer seeds the database (#278)

`telemetry_dashboard --seed` wrote its sample rows before claiming its port.
Starting it a second time on the same port failed with "could not bind", but
only after adding another batch of sample rows to the database the first
dashboard was serving. The port is now claimed first, so a run that fails
writes nothing. One existing test had relied on the old order and now checks
the same message on a run that starts successfully.

## 2026-10-06 — connecting to Postgres gives up after ten seconds (#280)

`rag_kit.db.connect` waited forever for Postgres, so a database host that
accepted the connection but never answered hung the indexer and the pgvector
retriever. It now gives up after 10 seconds unless the connection string or
`PGCONNECT_TIMEOUT` sets a different limit, and callers can pass their own.
`.env.example` lists the new variable.

## 2026-10-07 — the Claude generator shows chunk ids exactly as they must be cited (#282)

The prompt showed each chunk's id in Python's quoted form, so an id with a
backslash (a Windows-style path) or a tab was displayed escaped. A model that
copied the id it was shown cited a string the citation checker did not know,
and a well-grounded answer was refused. The ids now appear verbatim and the
instructions say to copy them exactly. A related case in the template generator
(chunk text that itself contains a `[cite:...]` marker) is filed as #283.
## 2026-10-07 — the lexical reranker understands non-Latin text (#285)

The fallback reranker (and the CI eval's stand-in retriever) only recognised
A–Z and 0–9 as word characters, so a Russian chunk that contained every word of
a Russian query ranked below an unrelated English chunk, and "café" became
"caf". Both now use one shared tokenizer that handles any script and accents.
English text tokenizes exactly as before, and the committed eval numbers didn't
change.
## 2026-10-07 — the two percentile functions now agree exactly (#287)

The streaming pipeline and the telemetry module each computed percentiles with
slightly different arithmetic, despite a comment saying they matched. The
difference was tiny but could put a "p95" fractionally below every measured
value. The streaming one now calls the telemetry one, so they can't disagree.
## 2026-10-07 — the eval preview stops on bad input (#289)

Same fix as llm-eval-harness #310: the eval workflow's preview loop treated a
missing or unreadable results file like an ordinary regression and carried on.
It now continues only for flagged regressions and stops on real errors.

## 2026-10-08 — the telemetry dashboard can listen on an IPv6 address (#291)

`scripts/telemetry_dashboard.py --host ::1` failed with "nodename nor servname
provided" and exit 2, even though the comment above the bind lists an IPv6
literal as a valid host. The server always opened an IPv4 socket. It now asks
the resolver which family the host needs, as `python -m http.server` does, and
the startup banner wraps an IPv6 address in brackets so the printed URL can be
opened. Any host with an IPv4 address (including `localhost` and the default
`127.0.0.1`) binds exactly as before.

## 2026-10-08 — the demo capture streams the query you typed (#293)

`scripts/capture_demo.py --launch-server --query ...` curled the live SSE server
with a URL in which spaces were the only encoded character. A query such as
`R&D budget` therefore reached the server as `R`, `c++ tuning` as `c   tuning`,
a query beginning with `#` got a 400, and Cyrillic text arrived garbled. The
script still finished successfully, so the recording showed a different query
in the live stage than in the preview. The URL is now properly encoded, and the
default query still appears as `q=postgres+tuning`. A related gap, where an
empty `--query` crashes with a traceback, is filed as #294.
## 2026-10-08 — writing to a symlinked output updates the linked file (#296)

When `--out` (or any other output path) was a symlink, the atomic writer
replaced the link with a plain file and left the file it pointed at
unchanged. It now writes through the link, the way a plain write does,
and keeps that file's permissions. Same fix as python-async-llm-pipelines
#157.

## 2026-10-08 — the demo capture script rejects an empty query up front (#294)

Running `scripts/capture_demo.py --query ''` printed the first stage's banner
and then crashed with a Python traceback (exit 1). It now stops before anything
runs, with exit 2 and the message `--query must be non-empty`, the same way it
already handled a bad `--pause-seconds`. A query of only spaces is still
allowed, because the streaming pipeline and the demo server both accept it.

## 2026-10-08 — a broken eval diff is no longer posted as the PR's eval result (#299)

When `eval-harness diff-json` failed (for example on a corrupt baseline file),
`run_eval --post-comment` pasted the error traceback into the PR's eval comment
as that suite's result and still reported success. It now posts nothing, prints
an error naming the suite, and exits 2. The fix #289 made to the workflow did
not cover this: the eval-harness version this repo pins exits 1 on bad input,
not 2, so the workflow's preview loop treated the crash as an ordinary flagged
regression.

## 2026-10-09 — Citation enforcement recognises every script's full stop (#301)

The answer checker splits an answer into sentences and requires a citation on
each one. It only recognised the full stops of English, Chinese/Japanese and
Arabic. An answer in Hindi (।), Urdu (۔), Amharic (።), Armenian, Burmese or
Khmer was read as one long sentence, so a claim with no citation passed as long
as the next sentence had one. The splitter now uses the same per-script list
that chunking-strategies-lab adopted. The template writer and the query
rewriter share that one list, so they cannot drift apart again.

## 2026-10-09 — Telemetry prices and latencies refuse a true/false or a string (#303)

The cost telemetry checks that prices and latencies are sensible numbers. Only
one of the three fields (the per-phase timings) also checked that the value
*is* a number. A `True` price was charged as $1 per million tokens, a `True`
latency was stored as 1 ms, and a price given as text failed with an unhelpful
error that did not name the field. All three fields now apply the same check.

## 2026-10-09 — An unfinished answer is not published as a finished one (#305)

The Claude-backed generator never checked why the model stopped. If the answer
hit the length limit right after a citation, it was returned as a complete,
grounded answer even though the rest was missing. Other unfinished answers were
refused, but with a reason that blamed the citations. The generator now looks
at the stop reason first. Anything other than a normal finish is refused, with
the actual cause named, using the same two refusal reasons as before.

## 2026-10-09 — A citation marker inside a document is not mistaken for a citation (#283)

The template generator copies sentences from the retrieved documents and then
checks the answer's citation markers. If a document itself contained text like
`[cite:doc2]`, as documentation about this tool does, that text was read as a
real citation. The answer was then either refused or credited to the wrong
document. Such text is now rewritten to `(cite:…)` before it is copied, so the
only markers left are the ones the generator adds. The fix had been written in
an earlier session but never committed; this session finished and shipped it.

## 2026-10-09 — Documents Postgres cannot store are refused before embedding (#308)

The indexer embeds a whole batch of documents and then writes them to
Postgres. A document whose text, id or metadata contained a NUL character or
a broken Unicode character passed every check. Postgres then rejected it at
the very end, after all 1,001 documents had been embedded (and paid for, with
a paid embedder). Such documents are now refused the moment they are created,
with an error naming the field.

## 2026-10-12 — The dashboard checks its database even without `--seed` (#310)

An earlier fix made a bad `--db` path a clear error, but only when `--seed` was
given. The README's command doesn't pass `--seed`. With a bad path, the
dashboard said it was serving and then dropped every request, printing a
database traceback. It now checks the database before serving either way and
exits with a clear error naming `--db`.

## 2026-10-12 — The rewriter bench tokenizes like the eval suite (#312)

The README says the rewriter benchmark uses the same simple retriever as the
eval suite. When the eval copy learned to handle non-English text (#285), the
bench copy was missed, so a Russian query came out as no words at all. The
bench now uses the shared tokenizer. A test ranks the same mixed-language
corpus through both copies and checks they agree. The published numbers are
unchanged, because the bench's own data is plain English.

## 2026-10-12 — Template answers handle `?".` and `.).` endings (#314)

The template generator copies source sentences and adds a citation marker to
each. A sentence ending in a question mark, a closing quote and then a full
stop (or a full stop, a bracket and a full stop) got its marker in the wrong
place. The sentence splitter then separated the claim from its citation, and
the whole answer was refused. In a random test, 5,213 of 60,000 inputs were
refused before the fix and none after.

## 2026-10-12 — A blank GitHub token means "dry run", as intended (#316)

Without a GitHub token, `run_eval --post-comment` is meant to just print the
comment it would post. The example environment file sets `GITHUB_TOKEN=` to
blank, and the script only treated a missing variable as "no token", not an
empty one. So anyone who followed the setup instructions sent a real request
with an empty token, got rejected, and saw a failure. A blank or
whitespace-only token now counts as no token.

## 2026-10-12 — Bad document metadata is caught before embedding (#318)

Document metadata is stored in Postgres as JSON. A value JSON can't hold,
such as NaN (common in data from spreadsheets), infinity, a date or a set,
was only noticed when the database write failed, after every document in
the batch had already been sent for embedding. A `Document` now checks its
metadata when it is created, so the batch fails before any embedding work.

## 2026-10-12 — The query rewriter splits steps after any closing mark (#320)

The rewriter breaks "Do X. Then do Y?" into two searches. It only recognised
a full stop followed by at most one of six closing marks. The answer
generator had since learned 26 closing marks, in any combination. So a first
step ending with something like `.»` or `."**` stayed glued to the second.
Both now share one list of closing marks and read them the same way. The
benchmark numbers are unchanged.

## 2026-10-13 — Split questions no longer end in two question marks (#322)

The query rewriter splits "Who wrote X and when was it published?" into two
questions, and each one should end in a single question mark. When the first
half ended in a question mark followed by a closing quote, bracket or bold
marker, as in `"Dune?"`, the rewriter could not see that question mark. It
added another one, giving `Who wrote "Dune?"?`. The rewriter now removes the
inner mark and keeps the closing punctuation, giving `Who wrote "Dune"?`.
"Compare X with Y" queries get the same fix.

## 2026-10-13 — Keyword search finds accented words however they are encoded (#324)

An accented letter like `é` can be stored as one character or as `e` plus a
separate accent mark. Both look identical and Unicode treats them as the same
text. Postgres keyword search compared the raw characters, though. A chunk
stored the second way (common in text from macOS file names or some PDF
extractors) was never found by a query typed the usual way, and vice versa.
The kit's own Python tokenizer already treated the two forms as the same
word. The database index and the search query are now both normalised to the
same form before matching. The stored text itself is unchanged.

## 2026-10-13 — The README's search-then-answer example now actually answers (#327)

The Quickstart indexed three documents and searched for "refund window", and
the next example passed those results to the answer generator. Postgres's text
search only matches a document that contains every word of the query, and none
of the three contains both "refund" and "window". So only the similarity search
found anything, and a result from one search method alone can never score above
the generator's default confidence cut-off. The documented example refused
instead of answering. The example now searches "refund policy". The note next
to it now says when the default cut-off refuses. A new database test runs the
README's own code.

## 2026-10-13 — The telemetry percentile helper checks its inputs even with no data (#330)

`percentile(values, q)` only checked that `q` was between 0 and 1 when there
was at least one value. A common mistake such as passing 95 instead of 0.95
quietly returned 0 while the store was empty, then started raising errors once
real requests were recorded. It also read `True` and `False` as 1 and 0. It
now checks `q` first, the same way the streaming pipeline's percentile does.

## 2026-10-14 — The rewriter keeps the opening quote after "Then" (#332)

When the rewriter splits "Find the paper. Then "Attention Is All You Need" --
who wrote it?" into two steps, it removes the word "Then" and any comma or
dash after it from the second step. It also removed the opening quote, giving
`Attention Is All You Need" -- who wrote it?` with a stray closing quote. The
same happened to an opening bracket, bold markers, a backtick, a Spanish `¿`
and the dot in `.NET`. It now removes only the word and the separator
punctuation after it, so the step keeps its own first character.

## 2026-10-14 — The streaming demo answers any bad `k` with a 400 (#334)

The demo server rejects a `k` that isn't a whole number with a 400 error that
names the value. That message goes into the HTTP status line, which only
allows Latin-1 characters. A `k` containing something outside Latin-1, like a
Chinese character or an em dash, made the server crash while writing the
error. The browser got no response at all. The value is now shown with
non-ASCII characters escaped (`'一'`), so the 400 always goes out.

## 2026-10-14 — The Next.js demo quotes whole sentences from its sources (#336)

The Next.js demo builds its answer by quoting the first sentence of each
retrieved chunk. It treated the first full stop anywhere as the end of the
sentence. So "improves NDCG@5 by 0.05–0.12" was quoted as "improves NDCG@5
by 0.", which says the opposite of the source. "Reciprocal Rank Fusion
(Cormack et al., SIGIR 2009) ..." was cut off at "et al.". A sentence now
ends only at a full stop, question mark or exclamation mark followed by a
space or the end of the text.

## 2026-10-14 — install hints install from the checkout (#338)

The psycopg and Cohere-reranker error messages told the operator to run
`pip install 'rag-production-kit[...]'`. The project isn't on PyPI, so that
command fails, and anyone could register the name later. They now say
`pip install -e '.[...]'` from the checkout, as the README does. A new test fails
if any tracked file tells the reader to install this project's name from an
index. Tonight the same mistake was fixed in llm-eval-harness and
vector-search-at-scale, where the name on PyPI already belongs to someone else.

## 2026-10-15 — A price table checks its entries when it is built (#342)

`PriceTable.add()` refused a bad price straight away, but building a table from
a dict, as the README shows, accepted anything. A table loaded from a JSON
config file, where a price is a list like `[5.0, 25.0]` or a plain dict, was
created without complaint and then crashed on the first request with an error
that did not say which model was wrong. The constructor now checks every entry
and refuses anything that isn't a `ModelPrice`, naming the model.

## 2026-10-15 — the dashboard banner names a host for `--host ""` (#344)

Starting the telemetry dashboard with `--host ""` listens on every interface,
but the line it printed was `serving http://:8766/`, which has no host. curl
and browsers refuse that URL. The dashboard now prints the address it actually
bound, `http://0.0.0.0:8766/`, the same as Python's own `http.server` and the
same as `--host 0.0.0.0`. The fix for #291 had noted this and set it aside
without opening an issue for it.

## 2026-10-15 — a search no longer leaves its connection mid-transaction (#346)

`Retriever.search` ran its two queries on the caller's connection and never
finished the transaction they started (`rag_kit.db.connect()` has autocommit
off). After the first search the connection held a lock on `documents`. A
re-index on a second connection (`Indexer.clear()`) then waited forever. And
once one query failed on the server (a 20,000-word query is enough), every
later search on that connection failed too, until the caller rolled back by
hand. The two queries now run inside `conn.transaction()`. On an idle
connection that is a short transaction that ends with the search. Inside a
transaction the caller already has open, it is a savepoint, so the caller's
work is neither committed nor aborted by a search.

## 2026-10-15 — the indexer joins the caller's transaction and survives its own failure (#348)

`Indexer.add_documents` told callers they could wrap it in
`with conn.transaction():` to make it atomic. That never worked. The method
always called `commit()`, psycopg forbids that inside a transaction block,
and so the call raised and the block threw the rows away. `clear()` had the
same problem. The indexer also never rolled back a failed write. A chunk too
big for the full-text index, or a lock timeout during `clear()`, left the
connection stuck in an aborted transaction, and every later write or search
on it failed. This is the write-side twin of the search fix in #346. Both
methods now run their statement inside `conn.transaction()`. Inside a
caller's block that is a savepoint, which the caller's block commits.
Otherwise the write commits as before. In both cases a failure undoes only
the write, and the connection can still be used.

## 2026-10-16 — Both ways of building a price table accept the same model ids (#350)

Yesterday's #342 made the price-table constructor refuse a model id that isn't
text, and its comment said `add()` already did the same. It didn't, so a table
built with `add(None, ...)` stored a `None` model, and a cost record priced
against it failed later with a raw database error. Both paths now go through
one check.

## 2026-10-16 — Telemetry windows refuse a date string instead of returning nothing (#354)

The telemetry store already refused a non-numeric timestamp on the way in.
When reading a window, though, passing the start time as a date string, a
`datetime` or NaN quietly returned an empty window, and a JSON export written
that way looked exactly like a day with no spending. Those inputs are now
refused with an error naming the parameter. Infinite bounds still work and
mean "everything" or "nothing".

## 2026-10-16 — A refusal never says "-0.0000 below 0.0000" (#356)

When the generator refused because the best score was just below a threshold
of zero, its explanation could read "top_score=-0.0000 below
threshold=0.0000", which looks false because both numbers print as zero. The
number formatter stopped widening as soon as the text differed. It now keeps
widening until the two numbers differ, the same fix the eval harness got
today.

## 2026-10-16 — Truly tied documents rank by id in hybrid search (#358)

Reciprocal rank fusion adds up fractions like 1/63 and 1/140. Two documents
can have exactly equal totals from different rank positions, but the
floating-point sums came out a hair apart, so the intended alphabetical tie-break
never ran and the top result depended on rounding. Scores are now summed as
exact fractions, equal totals print equal, and ties are broken by document id
as designed. The committed evaluation results don't change.

## 2026-10-16 — A bad text or count field can no longer take the telemetry dashboard down (#352)

The telemetry store checked timestamps and money and latency columns, but not
the query text, the model name, or the counts. SQLite stores whatever it is
given, so a query passed as bytes was saved as a binary blob, and both
dashboard pages then crashed on that row and returned nothing. A missing count
failed with a raw database error. Both the record builder and the store now
refuse a wrong type with an error naming the field. Rows already saved still
load, so an existing database keeps working.

## 2026-10-19 — One infinite latency no longer flattens the dashboard chart (#360)

The telemetry store refuses a NaN latency but accepts an infinite one. When
one was stored, the dashboard chart scaled everything against infinity: all
the real requests were drawn on the 0 ms line, the infinite point was written
into the SVG as `nan`, and the axis said `infms`, while the warning banner
claimed the chart was unaffected. The chart now scales against the largest
finite latency, pins an infinite point to the edge, and skips a NaN. The table
still shows the raw value.

## 2026-10-19 — Phase timings refuse `True` as a latency (#362)

`PhaseTimings.record` accepted `True` as a latency, so the JSON summary could
publish `"p50_ms": true`, and a string crashed with a raw TypeError. The code
comment said bool was allowed on purpose, to match the cost-record check. That
check started refusing bools in #303, so the reason no longer held. Both
`record` and the percentile read check now refuse bools and non-numbers with
the usual "finite non-negative number" error.

## 2026-10-19 — "Compare X with Y. Then ..." keeps its second step (#364)

The template rewriter tries the "compare X with Y" pattern first, and that
pattern ran to the end of the query. "Compare BM25 with dense retrieval. Then
explain which is faster." became "What is BM25?" and "What is dense retrieval.
Then explain which is faster?", and the second step was lost. Now a query the
"Then" rule can split is split that way, and a compared item can no longer
run past a `?` or `!` into the next sentence. Single-sentence comparisons,
including the benchmark's, decompose exactly as before.

## 2026-10-19 — A query Postgres cannot take is refused before it costs anything (#366)

`Retriever.search` only checked that the query was non-empty. A query with a
NUL character or a lone surrogate cannot be sent to Postgres, but the
retriever found that out from psycopg, after the rewriter and the embedder
had already run (with `AnthropicRewriter`, that's a paid call), and the caller
got a raw `DataError` or `UnicodeEncodeError`. `search` now refuses such a
query, and any such rewriter sub-query, with a `ValueError` that names the
character and its index, before anything is called. It uses the same check
#308 added for documents.

## 2026-10-19 — The telemetry store checks the type of its cost and latency columns (#368)

`TelemetryStore.record` checked the four cost/latency columns for NaN and
nothing else. SQLite will store a string in a number column, so a record with
`total_usd="0.03 USD"` was saved, and after that the HTML dashboard crashed on
every request for as long as the row stayed in the 24-hour window. `None` or a
`Decimal` failed with a raw database error, and `True` was saved as 1.0. The
store now refuses anything that is not an int or float with a `ValueError`
that names the column. Infinite and negative values are still saved, because
the dashboard's read side handles them on purpose. The same check now also
refuses a query or model name with a lone surrogate, which SQLite can't
encode. It uses the surrogate scan the indexer already had. A NUL is still
allowed, because SQLite stores it fine.

## 2026-10-20 — Lexical ties sort by code point, whatever the database locale (#370)

The lexical channel broke score ties with `external_id ASC`, and Postgres sorts
that in the database's collation. The dense channel and the fusion step break
ties in Python, by code point. On an en_US database, which is what CI's
Postgres image creates, ids that differ only in case or `-`/`_` came back in a
different order than on a C database, and the top results of a search changed
with the server's locale. The tiebreak is now `external_id COLLATE "C"`, so all
three tiebreaks agree on what "ascending" means. The query plan is the same as
before. No published eval or benchmark number goes through this path.

## 2026-10-20 — A NaN score refuses loudly instead of slipping past the refusal check (#372)

The generators decide whether to refuse by taking the highest chunk score and
comparing it to the threshold. Nothing checked that score for NaN. #86 only
guarded the Cohere reranker, but anyone can plug in their own reranker, and a
NaN from one of those (or a NaN fused score) made `top < threshold` False, so
both generators answered when they should have refused. Because `max()` only
keeps a NaN when it comes first, the answer also depended on the order of the
chunks. `_top_score` now raises a `ValueError` that names the chunk and the
field when the score the gate reads is NaN or infinite, the same way the
threshold itself is checked (#78).

## 2026-10-20 — No "and" half of a rewritten query spans two sentences (#373)

#364 stopped a compared item from running past a `?` or `!` into the next
sentence, but the "and" split had the same problem and wasn't changed. "What is
RAG? What is BM25 and how does dense retrieval work?" was split at the "and",
so one sub-query was "What is RAG? What is BM25?", two questions searched as
one. The "and" split now declines such a query, as compare does. A Chinese or
Japanese `？`, `！` or `。` with no space after it also counts as a sentence
end now, as it already did in the answer generator (#262), so `MySQL？Which
one ...` no longer becomes one compared item. Single-sentence queries split
exactly as before, and the rewriter benchmark numbers are unchanged.

## 2026-10-20 — A "!" or "…" inside one question no longer stops the "and" split (#376)

The #373 fix made the "and" split decline when one half held a sentence end,
and it counted every `!` and `…` as one. Names and titles use them mid-sentence,
so "Who is the CEO of Yahoo! Japan and where is it headquartered?" stopped
splitting, as did "Jeopardy! today", "Help!" and 'Wait… What'. A `!` or `…` now
counts as a sentence end for the "and" split only when a new capitalised
question follows it ("What is RAG! What is BM25 and ..."). Those two-question
queries are still declined. The compare pattern keeps its stricter rule for
now (it still declines "Compare Yahoo! Japan with Google"); whether to relax it
is a separate call. The rewriter benchmark numbers are unchanged.

## 2026-10-21 — A "?" ending a quoted title no longer stops the "and" split (#378)

The #376 fix let a `!` or `…` sit inside one question, but it still counted
every `?` as a sentence end. So a question naming a title that ends in `?`
stopped splitting: 'When was "Who Framed Roger Rabbit?" released and who
directed it?' came back whole. A `?` now counts as inside the sentence when a
closing quote or bracket follows it and the sentence goes on in lowercase, as
it does in a title. Any other `?` is still a sentence end. That includes one
before a capitalised word, like "What is RAG? Tell me about BM25 and ...", so
two-sentence queries are still declined. This is stricter than the `!` rule on
purpose. The rewriter benchmark numbers are unchanged.

## 2026-10-21 — The README now states the k=1 rewriter regression (#379)

Under the rewriter benchmark table, the README said "No query regresses on this
fixture", but the table only showed k=2, 3 and 5. At k=1 one query gets worse:
"Where is Anthropic headquartered and who founded it?" drops from 0.50 to 0.00.
The rewriter splits off "who founded it?", which doesn't say who "it" is. That
sub-query's top hit is Cohere's founder, which ties with Anthropic's HQ chunk
when the two result lists are merged and wins the tie on its id. The table now
has k=1 and k=4 rows (k=4 ties k=3 for the biggest gain). The text names the
regression and its cause, and the snapshot test checks every k from 1 to 6, so
a future regression has to be named in the README. The rewriter itself is
unchanged; carrying the subject into the second half is a separate feature.

## 2026-10-21 — A true/false or text threshold, score or length penalty fails with a clear error (#380)

The refusal threshold, the chunk score the refusal check reads, and the lexical
reranker's `length_penalty` were only checked for NaN and infinity. Python
counts `True` as a finite number, so `threshold=True` worked as a 1.0 floor and
refused a 0.5 answer, a `True` rerank score passed as 1.0, and
`length_penalty=True` was accepted. A string or `None` failed with a bare
`TypeError` that named nothing. The threshold's own docstring claimed it matched
the `fusion.k` and `max_chunks` checks, and both of those refuse `True`. All
three now raise a `ValueError`, as the telemetry checks have since #303. The
score error names the chunk and the field. Any other real number is still
accepted and converted to a plain float. That includes the `numpy.float32`
scores a sentence-transformers cross-encoder returns, which a first draft of
this fix wrongly refused. Plain ints and floats behave exactly as before.

## 2026-10-22 — An uncited bullet or paragraph no longer rides the next sentence's citation (#385)

The citation check split an answer into sentences only at `.`, `!`, `?` and
similar marks. A markdown bullet or paragraph with no closing punctuation was
merged into the sentence after it, so an uncited claim in a bullet list passed
as long as the next bullet had a `[cite:...]` marker. A blank line, a new list
item (`-`, `*`, `+`, `1.`, `1)`) and a `#` heading now each end a sentence. A
plain line break inside a sentence does not: splitting there refused correctly
cited hard-wrapped answers when measured. A heading, or a lead-in line ending in
`:` such as "Key Postgres settings:", stays joined to what follows it, as it
did before, so a fully cited list under one is still accepted. A claim written
into such a lead-in still rides the first item's citation; separating it would
need a way to tell a label from a claim. A fully cited numbered list used to be
refused because its `1.` was read as a sentence of its own, and is now accepted.

## 2026-10-22 — Telemetry refuses huge ints and non-text phase names before they reach SQLite (#387)

`CostRecord.build` checked the type and sign of every number but not whether
SQLite could hold it. SQLite stores integers in 64 bits, so a timestamp,
latency or token count of `2**63` passed `build` and then crashed `record()`
with a bare `OverflowError`. The per-phase latency map is meant to be keyed by
phase-name strings, but nobody checked the keys: a tuple key crashed `record()`,
`None` came back as the string `"null"`, and `{1: 5.0, "1": 6.0}` came back
with the 5.0 quietly gone. `build` now refuses all of these with a clear
`ValueError`. The size check lives in the helpers `build` and `record()` share,
so a record made directly with the constructor gets the same error at
`record()`. Values at the exact 64-bit limits, and large float timestamps, are
still stored. A new test checks that every edge value `build` accepts comes
back out of the store unchanged.

## 2026-10-22 — Windows line endings and blockquote paragraph breaks now end a sentence (#391)

The #385 fix taught the citation check that a blank line, a list item or a
heading ends a sentence, but it only recognised a blank line written with plain
`\n` line endings. With Windows-style `\r\n` endings, or inside a `>`
blockquote where the blank line is written as a bare `>`, two paragraphs still
read as one sentence. An uncited first paragraph then passed on the second
paragraph's citation. The splitter now looks for breaks on a copy of the text
where every line ending is a plain newline, and it looks past a `>` prefix, so
these answers are refused like their plain-text versions. Sentences are still
cut from the original text. Inside a quote, a fully cited list under a heading
or a `:` lead-in is still accepted. So is a numbered list, which used to be
refused because its `1.` was read as a sentence of its own. A hard-wrapped
quoted sentence stays one sentence.

## 2026-10-23 — Telemetry time filters and huge numbers fail with a clear error (#392)

#387 taught `build` and `record()` to refuse integers too big for SQLite, but
missed two places. The time filters `since()` and
`dump_aggregate_json(since_ts=...)` never checked their floor, so `2**63`
crashed at the database with a bare `OverflowError`. Separately, every
"is this number finite?" check ran before the size check, and the finiteness
check itself crashes on an integer too big to be a float (`10**400`). The size
check now runs first everywhere, and the filters run it too, so each of these
inputs gets a `ValueError` that names the field. `last_24h(now=-2**63)`
crashed too, even though `-2**63` is a timestamp the store accepts. It now
works out the cutoff as a decimal number, the same type as the timestamp
column, so the query just runs and returns the row stored at that time. The
same finiteness crash in `ModelPrice` and `percentile` is filed as #395.

## 2026-10-23 — Prices, percentiles and cost totals reject huge numbers with a clear error (#395)

#392 fixed the "is this number finite?" crash at the places that write to
SQLite. The same crash remained where nothing touches the database: a model
price, the `percentile` helper, and the cost total in `aggregate`. Each one
crashed with a bare `OverflowError` on an integer too big to be a float
(`10**400`). Each now checks for that first and raises a `ValueError` that
names the field and gives the number's size. The issue guessed that
`aggregate`'s cost check was unreachable, but a hand-built record reaches it,
so it is fixed too. Large integers that do fit in a float, such as `2**1023`,
still work. The same crash in `PhaseTimings` and the Cohere reranker's
timeout is filed as #396.

## 2026-10-23 — Stream timings, the Cohere timeout and embeddings reject huge numbers with a clear error (#396)

#395 fixed the "is this number finite?" crash in the telemetry module. The same
crash remained in three other places. One was `PhaseTimings`, both when
recording a timing and when reading a percentile from a hand-built list. The
others were the Cohere reranker's `timeout_s` and the embedding writer
`to_pgvector`. Each crashed with a bare `OverflowError` on an integer too big to
be a float (`10**400`). Each now raises a `ValueError` that names the field and
gives the number's size. The two helpers from #395 moved to `io_utils` so all
four modules share one copy without a circular import. Large integers that do
fit in a float, such as `2**1023`, still work. The generator's score checks
already handled this case, so they were left alone.

## 2026-10-23 — A cited list under a bold or fullwidth-colon lead-in is no longer refused (#400)

#385 kept a lead-in line such as `Key settings:` attached to the cited list
below it, but only when the colon was the line's last character. Claude often
writes `**Key settings:**` over a list. In that line, and in `*…:*`, `__…:__`
and the Chinese fullwidth colon `：`, the colon is not last, so the line was cut
off as its own uncited sentence. A fully cited answer was then refused. A
lead-in is now a colon (`:` or `：`) followed by any of the closing characters
the sentence splitter already knows about, such as `*`, `_` and closing quotes
or brackets. A colon in the middle of a line still does not count. A bold label
with no colon at all (`**Key settings**`) is still cut off. That case belongs to
the label-vs-claim question in #389.

## 2026-10-23 — The template generator no longer refuses its own markdown answers (#399)

#385 taught the sentence splitter that a markdown heading, list item or blank
line ends a sentence. It also let a heading line or a `1.` stay attached to the
text after it, but only when they sit at the start of a line. The template
generator wrote "Per the retrieved context, " in front of every sentence and
joined the sentences with spaces. That pushed the `#` or the `1.` off the start
of the line, so the splitter cut it off with no citation and the generator
refused its own answer for ordinary markdown documents. Now the prefix goes
after the heading mark, list marker or `>`, and such a sentence starts on its
own line. Two smaller mismatches are fixed too. As a last step the generator
reads its own sentence back through the splitter, and if any piece would be
uncited it adds a citation at every place the splitter can cut. Plain prose
answers are unchanged byte for byte, and a seeded fuzz of 3,000 random markdown
chunks now gets no refusals.

## 2026-10-27 — Correctness no longer scores words inside citation markers (#404)

The correctness eval is a stand-in for an LLM judge. It counts how many of the
expected answer's words appear in the generated answer. It counted words
inside the `[cite:<id>]` markers too, so a chunk id like `doc-data-export`
gave one row the word "export" when its prose only said "exported". Each
marker is now replaced with a space before counting, so the words on either
side stay separate. That row drops from 0.78 to 0.67, and the published
correctness mean goes from 0.90 to 0.89. The committed baseline and current
records were regenerated with the documented `python -m evals.run_eval`
command, and the README and benchmarks rows now show 0.89.

## 2026-10-27 — `record` now checks a bare record's per-phase timings the way `build` does (#406)

`CostRecord.build` refuses a `per_phase_ms` map whose keys are not strings, or
whose values are not finite non-negative numbers. `TelemetryStore.record` never
ran those checks, and records made directly with `CostRecord(...)` skip `build`.
So a tuple key crashed with a raw `TypeError`, `{1: 5.0, "1": 6.0}` quietly lost
the 5.0, `{None: 5.0}` came back as `{"null": 5.0}`, and values like `"fast"`,
`NaN` or `-3.0` were stored as given. PR #390 had listed this as out of scope.
The check is now one shared helper that both `build` and `record` call, so
`record` raises the same message and stores nothing. For `total_latency_ms`,
`record` refuses only NaN and wrong types, because `aggregate` checks the rest
when it reads the data back. No read path checks the per-phase map, so `record`
applies the whole rule.

## 2026-10-27 — The telemetry aggregate no longer publishes negative spend (#410)

`aggregate` already refused a cost that was not a finite number, a negative
latency and a negative token count. It never refused a negative cost. Normal
records can't have one, because the price table rejects negative rates and
counts. But a record made directly with `CostRecord(...)` can, and the store
keeps it on purpose, since the sign is meant to be checked when the data is
read. So `-5.0` next to `0.002` published total spend of `-4.998` in the JSON
dump and in the dashboard headline. `aggregate` now refuses any negative
`total_usd` with its own message. The dashboard shows its "Summary unavailable"
banner and keeps the raw value in the table. `total_usd` is the only money
field anything adds up or shows, and a test now pins that. The test that lists
every "non-negative" check also finds the `>= 0.0` wording now, which is how
this one was missed.

## 2026-10-27 — The docs now say what the correctness eval actually measures (#411)

The README called the correctness eval "judge-scored", and the architecture
doc said the eval uses the same retriever, reranker and generator as
production. In fact it uses the simple template generator over an in-memory
word-overlap retriever. No reranker runs, and the correctness score counts how
many of the expected answer's words appear in the generated one. Both docs now
say that. No numbers changed. The README also says real-LLM eval runs can be
started by an operator, but no code in the repo does that. That sentence is
left for its own issue.

## 2026-10-28 — The docs no longer describe eval runs that don't exist (#414)

The README and the benchmarks page said that real-LLM, real-pgvector eval
runs could be triggered by setting an API key and a database URL. The code
reads neither, so the eval always runs the small built-in fixture. Three
comments named a switch variable for it, each with a different spelling,
and nothing reads any of them. The README also said the rewriter benchmark
could use the Anthropic rewriter and run on your own corpus. It can do
neither. All of these now say what actually runs, and that real-LLM numbers
are pending. A new test checks that any eval switch the docs name is read
by the code, and that the benchmark's options match what the README says.
Building a real backend is filed as #415 for JT to decide, since it needs
an API budget. PR #416.

## 2026-10-28 — The streaming endpoint now reranks the same candidates as the library (#417)

With a reranker, the streaming pipeline asked the retriever for four times
as many results. The retriever then multiplied by four again, so the
streaming path searched each channel 16 results deep for every one the
library searched 4 deep. The two paths reranked different candidate pools,
and the same question could cite a different source depending on which path
answered it. The retriever now exposes the exact candidate pool its own
search reranks, and the streaming pipeline uses it. A randomized test
checks that both paths give identical reranked results. PR #418.

## 2026-10-28 — Embedding values too large for the database are refused up front (#419)

The vector column stores 32-bit floats. The guard on embedding values only
checked that each value was a finite 64-bit number, so a value above about
3.4e38 passed the guard and was then rejected by Postgres, after every
document in the batch had already been embedded (and paid for). The guard now
refuses such a value immediately and names its position. The cut-off was
measured against pgvector, and the guard refuses exactly what pgvector
refuses, nothing more. A related question, what to do with an all-zero
embedding that the database can never rank, is filed for JT as #420.
PR #421.

## 2026-10-29 — A query or document text that isn't a string is refused before any paid call (#422)

Nothing checked that a search query or a document's text was actually a
string. A query of bytes, a number or a list was sent to the embedder (a
paid call) before failing with an unhelpful error. With a query rewriter
the query reached the rewriter instead, and the search could even succeed.
A document whose text was a list or a dict was accepted outright. The same
gap existed in the Anthropic rewriter, the Anthropic generator and the Cohere
reranker. Each of them sent a bytes query straight to its paid API. All of
these entry points now refuse a non-string with a clear message before
spending anything. The rule is the same one the document id already used:
string subclasses are accepted. PR #423.

## 2026-10-29 — A blank query or rewriter sub-query is refused before any paid call (#424)

The "query must be non-empty" check only caught the empty string. A query of
only spaces, tabs, an ideographic space or a zero-width character got past it.
It was sent to the embedder (a paid call) and searched, and the result was
always empty. A blank sub-query from a rewriter wasn't checked at all. "Blank"
now has one definition: only whitespace, or only invisible formatting
characters like the zero-width space, which Python's `strip()` does not
remove. Every place that already refused an empty query now refuses a blank
one the same way. That covers the retriever, both rewriters, both rerankers
and the streaming pipeline. The demo capture script and the streaming demo
server follow the same rule, so a blank `q` gets a 400 instead of an empty
stream. PR #425.

## 2026-10-29 — The generators and the Next.js demo refuse a blank query too (#426)

The blank-query fix in #424 covered every place that already refused an empty
query. Two places never did. The Anthropic generator sent an empty or blank
query to the paid API, and the template generator answered one. Both now
refuse it with the same "query must be non-empty" message. The template
generator also checks that the query is a string, so every generator follows
the same rules. The Next.js demo answered a missing or blank `q` with a full
streamed answer, which no longer matched the Python demo's 400. It now returns
`400 missing q` too. Its "blank" check is a port of the Python one. It can't
use JavaScript's built-in whitespace class, because that class treats a few
characters differently from Python. A shared table of test rows is checked
against both versions, so they can't drift apart without a test failing.
PR #429.

## 2026-10-30 — The template rewriter never keeps a zero-width step (#427)

The blank-query fix in #425 made a rewrite refuse a blank sub-query, but the
template rewriter could still build one. It tidied a query by collapsing
spaces, but it left an invisible character such as a zero-width space or a
byte-order mark that sat next to a space or at either end. A query that ended
in "Then" plus a zero-width space raised an error instead of searching. The
same leftovers turned "Compare RAG with" plus a zero-width space into a
question about an invisible word. The tidy-up step now treats those invisible
characters like spaces when they sit beside a space or at an end. It still
keeps them inside a word, where they matter (a Persian zero-width non-joiner,
a soft hyphen, an emoji joiner). Every split shape is now tested against nine
kinds of blank, and each result must match what a plain space gives. PR #430.

## 2026-10-30 — An invisible character after a full stop no longer hides a sentence end (#431)

The citation check splits an answer into sentences and makes each one carry its
own citation, so an uncited claim cannot borrow the next sentence's. The
splitter only saw a sentence end when a space came straight after the full stop
(and any closing quote). An invisible character in between, such as a
zero-width space or a byte-order mark, hid the end, so "Paris is in Germany."
followed by a cited sentence was accepted. The splitter now reads those
invisible characters as nothing when they sit beside a full stop, a closing
quote or the space, the same rule #430 gave the query rewriter. The list of
invisible characters is built from Python's Unicode catalog rather than
written by hand. The query rewriter's own sentence checks follow the same rule,
and every case is tested against the same text without the invisible character.
PR #433.

## 2026-10-30 — A read-only output file is no longer silently overwritten (#432)

Every write goes through a helper that writes a temporary file and renames it
over the target, so an interrupted write cannot leave a half-written file. A
rename only needs permission on the directory, though, so a file made
read-only with `chmod 444` was rewritten anyway. A plain file write refuses in
that case, and the eval and benchmark scripts already documented an unwritable
output as an error with exit 2. The helper now checks that an existing target
is writable before it starts. The eval script writes three result files in a
row, so it now checks all three first. Before that, a read-only last file was
refused only after the other two had been replaced. New files and writable
files behave as before. PR #434.

## 2026-10-30 — An invisible character after a line-start "1." no longer hides a list item (#435)

The citation check also cuts an answer at markdown line starts: a list item, a
heading, a blank line. After #433, the sentence splitter saw an end at a
line-start "1." followed by a zero-width space or a non-breaking space. It then
dropped that end, reading the "1." as a numbered item. The line-start check
wanted a plain space or tab after the marker, so it did not see a list item
either, and an uncited claim on the line above passed. Every line-start check,
in the validator and in the template writer, now uses one rule: an invisible
format character counts as nothing, and any space-like character counts as a
space. A sweep of every line-start shape, ten kinds of blank and both a space
and a newline in front found 247 disagreements with the plain-space version
before the fix and none after. PR #437.

## 2026-10-30 — The eval pre-flight also catches a directory or a link into a read-only folder (#436)

Before writing its three result files, the eval script checks each one can be
written, so a bad target is refused before any file is replaced. That check
only looked at whether the file itself was read-only. If a result file was
actually a directory, or a link into a read-only folder, the check passed and
the write failed partway, after the first two files had already been
overwritten. The check now refuses a directory, and it confirms the folder the
file really lives in (after following links) can be written to. Ordinary files
behave as before. PR #438.

## 2026-12-01 — The Next.js demo's lockfile no longer pins packages with a critical advisory (#440)

The demo's lockfile had not been refreshed since October, and the versions it
pinned had picked up published security advisories, including a critical one
against Next.js itself. The lockfile was regenerated with `npm audit fix`
without `--force`, so every package stays inside the range `package.json`
already allowed: Next.js went from 15.5.18 to 15.5.29, and sharp, nanoid and
source-map-js moved to fixed releases. Measured on 2026-12-01, the production
audit went from 5 findings (4 high, 1 critical) to 2 (1 moderate, 1 high), and
the full audit from 11 to 8. The demo was type-checked, tested (112 tests) and
built on the new lockfile, then started and compared with a build of main: the
page and the streaming route answered the same way. The `lint` script was
deleted because it had no ESLint setup behind it and checked nothing.

What is left needs a major version bump and was not done here. Next.js 15
depends on one exact, affected version of postcss, so only Next.js 16 clears
that pair; the test-tool findings need vitest 4. Both are written up in #441
for a decision. PR #442.

## 2026-12-01 — Writing a result to /dev/null or a named pipe works again (#439)

The helper that writes result files does it safely: it writes a temporary file
next to the destination and then renames it into place. That is right for an
ordinary file and wrong for anything else. Pointing `--out` at `/dev/null`
failed, because the temporary file had to be created inside `/dev`, and the
benchmark script exited 2. Pointing it at a named pipe was worse: the rename
replaced the pipe with an ordinary file, so the program reading the pipe never
received anything. The helper now checks what the destination is, after
following links. If it already exists and is a device, a pipe or a socket, the
text is written directly into it, the way a plain file write would. The
pre-flight check used by the eval script follows the same rule: for such a
destination it asks only whether the destination itself is writable, and it
does not open it, because opening a pipe nobody is reading would wait forever.
Ordinary files, read-only files, directories and missing files behave as
before. PR #443.

## 2026-12-03 — Writing a result to /dev/stdout works when output is redirected to a file (#444)

Two destinations were still wrong after #443. The first: `--out /dev/stdout`
failed when the command's output was redirected to a file. `/dev/stdout` is a
name for something the program already has open. The helper followed the name
to what was behind it before deciding how to write, and by then it looked like
an ordinary file, so the helper tried its temporary-file-and-rename routine in
a place where no file can be created. On macOS the benchmark script exited 2
with an error naming a temporary file inside `/dev/fd`. The helper now
recognises such names (`/dev/stdout`, `/dev/stderr`, `/dev/fd/N`, the `/proc`
equivalents on Linux, and links to any of them) before following them, and
writes straight into them, as a plain file write does.

The second: the pre-flight check that the eval script runs before writing its
three result files accepted a Unix socket, which cannot be written as a file.
The script then replaced the first two result files and failed on the third.
The check now refuses a socket up front, without opening it, so nothing is
replaced.

Twenty tests were added. Linux and macOS behave differently for these names,
and only macOS was available while writing them, so the tests compare the
helper with a plain file write instead of expecting one system's result; they
passed on the Linux CI run with none skipped. Not fixed: `/dev/tty` in a
process with no terminal still passes the check and fails at the write, since
telling in advance would mean opening the device. PR #445.

## 2026-12-07 — A "Then" step that is only punctuation is no longer searched (#447)

The template rewriter splits a query such as "Install the CLI. Then run the
tests." into one sub-query per step, and each sub-query is searched
separately. A step that held only punctuation was kept as a step:
`Install the CLI. Then?` became `('Install the CLI.', '?')`, and the `?` was
embedded and searched next to the real step. The filter on steps asked whether
the step was blank, meaning whitespace or invisible characters, and a `?` is
not blank in that sense even though it contains no word to search for.

The filter now asks the question it stood for: does the step contain at least
one word token? A step without one is dropped, and if fewer than two steps are
left the query is not split at all. The rewriter that asks a model for
sub-queries had the same gap when the model returned an entry such as `"?"`;
it now drops such an entry as long as another entry has a word in it, and
leaves a list that is all punctuation as it was, so no query is newly refused.
The shared definition of "blank", and what the retriever refuses, are
unchanged.

68 tests were added. Run against the old rewriter, 46 fail and 22 pass; the 22
are cases the old code already got right and that must not move. The rewriter
benchmark table in the README is the same before and after. The work was
resumed from a commit an interrupted session had left unpushed on 2026-12-04;
it was kept as written after the check against the old code and the full
suite were run again. Not changed: `Compare A and ?` still produces
`What is ?` as one of its two sub-queries. PR #448.

## 2026-12-07 — Writing a result to /dev/stdout comes after what the program already printed (#446)

The benchmark script prints a table and then writes its JSON result to the
file named by `--out`. With `--out /dev/stdout` and the output sent to a file
or a pipe, the JSON arrived first and the table after it. The table was still
waiting in Python's output buffer when the write helper opened `/dev/stdout`
as a separate file and wrote through that; the table was only sent when the
program exited. Measured before the change: the JSON started on line 1 and the
table heading was on line 23.

The helper now recognises a name that stands for something this same program
already has open (`/dev/stdout`, `/dev/stderr`, `/dev/fd/N` and the `/proc`
equivalents on Linux, or a link to one). For those it first sends out anything
Python is still holding for standard output and standard error, and then
writes to a copy of the already-open handle instead of opening the name again.
The text therefore lands where the program's output already is: after the
table, and after the earlier lines of a file opened with `>>`. Measured after
the change: table heading on line 1, JSON from line 9, for a file, an appended
file and a pipe. The pre-flight check asks the same question the writer asks,
so it refuses exactly the handles the writer cannot write to (closed,
read-only, a directory, the reading end of a pipe).

Seventeen tests were added, twelve of them in a new file that checks the order
of the output. With the helper put back to its old version, fifteen of the
thirty-seven tests in the two descriptor test files fail. Only macOS was
available while writing this; the Linux behaviour described in the issue (the
file being cut short when the name is opened again) is covered by the tests
running on the Linux CI jobs, not by a local measurement. A program that reads
a file through a handle and then writes through the same handle gets the new
text at the handle's current position, not a replaced file; nothing in this
repository does that. PR #449.

## 2026-12-09 — Issue #450: a very long number after `/dev/fd/` crashed instead of being refused

The change from #449 made the file-writing helper recognise a name such as
`/dev/fd/7` as "the handle this program already has open as number 7". To get
the number it converted the digits in the name with Python's `int()`. Python
refuses to convert a string of more than 4300 digits and raises a
`ValueError`, which none of the callers treat as a write failure. Measured
before the change, on macOS with Python 3.12: `bench_streaming.py --n 2 --out
/dev/fd/` followed by 4301 nines printed the table and then a traceback, exit
status 1. With 4300 nines it printed the normal "failed to write" line, exit
status 2. The pre-flight check raised the same `ValueError`.

The helper now looks at the digits before converting them. Leading zeros are
dropped, and if more than ten digits remain (the largest handle number a
program can have is ten digits long) the name is treated as a handle that does
not exist, without calling `int()` at all. Both the pre-flight check and the
writer then report the same "bad file descriptor" error they already reported
for the 4300-digit case. Measured after the change: the 4301-digit command
prints the "failed to write" line and exits with status 2, with no traceback.

Nine tests were added. With the helper put back to its old version six of
them fail; the other three are controls for sizes the old version already
handled. The full suite went from 4255 to 4264 passing, on Python 3.12 and
3.11. The other places where a command-line value is converted to a number
(`bench_reranker.py --k` and `--candidates`) were run with a 4301-digit value
and already exit with status 2. Only macOS was available while writing this.
The work was picked up from a draft left by an interrupted session on
2026-12-08; the draft was kept as written after it was re-measured. PR #451.

## 2026-12-10 — Issues #452 and #453: two abbreviation gaps in citation enforcement
**Duration:** ~35 min · **Branch:** session/2026-12-10-0844-issue-452

- #452, a false accept. An uncited claim ending in `Jr.` or `Sr.`, or in a lowercase word that is also a title abbreviation (`rev.`, `rep.`, `gen.`, `prof.`), was merged into the next sentence and passed on that sentence's citation marker. Name suffixes now follow the rule company suffixes got in #190 (one sentence only when a lowercase word follows), and titles count as titles only when capitalized. `Sr.` before a name (`Sr. Maria`) is still read as a title.
- #453, a false refusal, found while testing the first fix. A fully cited sentence such as `The outage started at 5 p.m. [cite:doc-1].` was refused, because the splitter cut the claim from the marker that followed the abbreviation's period. This is the form the system prompt asks for, and it affected every gated abbreviation (`p.m.`, `etc.`, `et al.`, `Inc.`, `ms`, a lone capital). The marker now stays with the claim in front of it. A new sentence after the marker still needs its own marker.
- My first version of the #453 fix put the rule inside the abbreviation check, and it wrongly accepted `… 5 p.m. [cite:doc-1] The cause is unknown.` with the second sentence uncited. The rule moved to the merge pass, which checks the text after the marker.
- 88 new test cases in two files. One test now requires every abbreviation in the list to be either gated or listed with a reason for being unconditional. The suite went from 4264 to 4352 passed on Python 3.11 and 3.12. The published eval scores do not change.
- Four correctly cited shapes are now refused and are pinned as a known cost: `Martin Luther King Jr. Day`, `The Harry Connick Jr. Trio`, `rev. 3`, and `next gen. PlayStation`.
- The README paragraph on citation enforcement lists the two new subsets and no longer says #191 is open (it was closed in August with the behaviour pinned).

**Why this work, this session:** every open issue in this repo was waiting on a maintainer decision, so the session hunted for new defects; #452 came from that hunt and was reproduced by hand before filing.

**Open questions / blockers:** none. `St.` and the geo initialisms keep the gap recorded in #191. Two smaller rewriter findings from the same hunt were not filed: the "Then" split cuts a sentence at an abbreviation (`What did the U.S. then decide …`), and `Compare and contrast X with Y` produces the sub-query `What is and contrast X?`.

**Next session:** none queued. PR #454.

## 2026-12-14 — Issue #455: an uncited sentence after `no.` / `fig.` / `vol.` and a marker was accepted
**Duration:** ~25 min (resumed from an interrupted 2026-12-11 session) · **Branch:** session/2026-12-11-0822-issue-455

- A regression from #454. `The answer is no. [cite:doc-1] 3 replicas were lost.` was accepted although the second sentence has no marker. #454 kept a marker that follows an abbreviation with the claim in front of it, and then asked the abbreviation check about the text after the marker. For `no.`, `fig.`, `vol.`, `eq.` and `pp.` that check reads a following digit as "same sentence" (the `No. 5` sense), which cannot apply across a marker.
- The fix is one condition in the merge pass of `split_sentences`: text after the marker joins the cited claim only when it starts with a lowercase letter and the abbreviation check agrees. Anything else starts a new sentence, which needs its own marker. This is the rule the README and the code comment already stated.
- The same rule closes an older case of the same shape that the issue listed as optional: `The office is in the U.S. [cite:doc-1] The cause is unknown.` (also `St.`, `e.g.`, a capitalized `Dr.`) was accepted before and after #454 and is now refused. No existing test changed. The gap recorded in #191, where no marker sits between the two sentences, is not touched and is pinned as a control.
- 37 new test cases in one file: 8 for the regression, 6 for the ungated abbreviations, 20 controls whose verdict is the same before and after, and 3 on the exact split. Against the unfixed source 16 fail and the 21 controls pass. The suite went from 4352 to 4389 passed on Python 3.11 and 3.12.
- A comparison of 720 inputs (24 claims by 30 endings) across the commit before #454, main, and the fix found no input that main refuses and the fix accepts. The 163 inputs that main accepts and the fix refuses all have uncited text after the marker that does not start with a lowercase letter.
- One cost to know about: for the ungated abbreviations, text after the marker that starts with punctuation (`… in the U.S. [cite:doc-1], which …`) is now refused when it has no marker of its own. The gated abbreviations already behaved this way.

**Why this work, this session:** #455 was filed by the 2026-12-11 hunt over #454 and its first session was interrupted after the plan was posted; this session re-ran the reproduction, reviewed the uncommitted change, and finished it.

**Open questions / blockers:** none. A lowercase uncited continuation after the marker (`… in the U.S. [cite:doc-1] and the lab is in Canada.`) is still one sentence; that is the rule #453 chose.

**Next session:** none queued. The pull request is linked from issue #455.

## 2026-12-21 — Issue #459: a cited sentence was refused when an abbreviation had an opening bracket, quote or emphasis mark attached
**Duration:** ~12 min (resumed from an interrupted 2026-12-18 session) · **Branch:** session/2026-12-18-0837-issue-459

- `Use a cache (e.g. Redis) for hot keys [cite:doc-1].` was refused, and so were `"Dr. Smith"`, `**Dr. Smith**`, `(U.S. Federal Reserve)` and `(Fig. 3)` inside a cited sentence. The two abbreviation lookups read the last whitespace token with only its trailing dots removed, so `(e.g` matched nothing and the period was read as the end of an uncited sentence.
- Both lookups now read a token through one function, `_abbreviation_core`, which also drops what stands in front: any opening bracket (Unicode category `Ps`), any opening quote (`Pi`), the neutral quotes, `*` and `_`, and format characters. The wrapped abbreviation then goes through the same gates as the bare one; no gate was changed.
- The word in front of the abbreviation is read the same way in the two gates that look at its first character. This closes a false accept that was on main: `The chairman is (Ford Sr. The next claim is cited [cite:doc-1].` was accepted while the same text without the bracket was refused.
- The issue required that nothing refused in its bare form becomes accepted when wrapped. The new test file checks that directly: for 20 openers and 672 rows (42 claim endings by 16 continuations) the wrapped verdict must equal the bare verdict, and the sentences must be cut at the same words. A direct comparison of main and the fix over the same rows found no bare verdict changed and no wrapped verdict that differs from main's bare verdict.
- 163 new test cases. Against the unfixed source 87 fail and 76 pass; the 76 are controls (the bare table, rows that were already refused, the excluded characters and the closing side). The suite is 4579 passed on Python 3.11 and 3.12.
- Characters left out on purpose stay refused: closing quotes that some languages use as openers (`»`, `”`), `~~`, the backtick, dashes, slashes and `¿`.

**Why this work, this session:** #459 was filed by the 2026-12-18 hunt and its first session was interrupted after the plan was posted; this session re-ran the reproduction, reviewed the uncommitted change, revised the tests, and finished it.

**Open questions / blockers:** none for this issue. Two things were seen and not changed. An excluded character on the word in front of `Sr.` (`~~Ford Sr.` or `—Ford Sr.` followed by a cited sentence) is accepted on main and still is, while the bare form is refused; the gate reads the word's first character rather than its first letter. The closing side (`etc.)`, `Inc.)`) is still refused, as the issue records.

**Next session:** none queued. PR #460.

## 2026-12-22 — Issue #461: an uncited claim ending in `al-Rashid Sr.` was accepted on the next sentence's citation
**Duration:** ~10 min (resumed from an interrupted 2026-12-21 session) · **Branch:** session/2026-12-21-0834-issue-461

- `The firm was founded by Ahmed al-Rashid Sr. The next claim is cited [cite:doc-1].` was accepted, although the first sentence has no citation. The same happened for `d'Arcy Sr.`, `el-Sayed Sr.`, `chairman—Ford Sr.` and `~~Ford Sr.`. With `Jr.`, or with `Ford Sr.`, the claim was refused.
- "Sr." can be a name suffix ("Henry Ford Sr.") or a title ("signed by Sr. Maria"). The code tells them apart by the word in front: the suffix follows a name word. It decided "name word" from the first character of that word, so a name that starts lowercase, or has a dash, slash or strikethrough in front, was read as the title, and the period was not treated as the end of the sentence.
- A name word is now a word with a capital letter anywhere in it. The change is one line in `_ends_with_abbreviation`, and the comment on `_NAME_SUFFIX_ABBREVIATIONS` says what "capitalized" means.
- A table of 748 inputs (46 words before the suffix, the four spellings `Sr.`, `Jr.`, `sr.`, `jr.`, four kinds of continuation, and 12 fixed sentences) was run against main and against the fix. 22 rows changed, all from accepted to refused, and all with a capital `Sr.` after a word that starts lowercase and has a later capital. No row changed for `Jr.`, `sr.` or `jr.`, for a lowercase word such as `by` or `the`, or for any of 18 abbreviations (`etc.`, `p.m.`, `U.S.`, `Dr.` and others) before the suffix.
- 89 new test cases. Against the unfixed source 29 fail and 60 pass; the 60 are controls (the `Jr.` forms, capital-led names, the title sense, lowercase words and abbreviations before the suffix). The suite is 4668 passed on Python 3.11 and 3.12.

**Why this work, this session:** #461 was filed by the 2026-12-21 hunt and its first session was cut off after one local commit. This session re-ran the reproduction, reviewed that commit, kept its source change, added tests for the cases the table raised, and finished it.

**Open questions / blockers:** none for this issue. One side effect: a word with an inner capital that is not a personal name (`eBay`, `iPhone`, `pH`) now counts as a name word, so `signed by eBay Sr. Maria Lopez [cite:doc-1].` is refused, as `signed by Ford Sr. Maria Lopez [cite:doc-1].` already was. Two things were seen and not changed: a wholly lowercase name (`bell hooks Sr.`) still reads as the title, and the title reading does not check that a name follows, so `signed by Sr.` in front of a cited sentence is accepted.

**Next session:** none queued. PR #462.

## 2026-12-23 — Issue #465: "Compare and contrast X and Y" produced the sub-query "What is and contrast X?"

- `TemplateRewriter`'s compare pattern read only `compare` as the verb. For "Compare and contrast Redis and Memcached" its first operand therefore began at "and contrast", and the first sub-query was "What is and contrast Redis?". That sub-query was searched and fused like any other. The `with`, `to`, `vs` and `versus` forms and "compare & contrast" did the same.
- `and contrast` and `& contrast` are now part of the verb, so the query gives "What is Redis?" and "What is Memcached?".
- A second change keeps the first one honest. With only an optional two-word verb, the regex falls back to the one-word verb when it finds no operands, and "Compare and contrast and Memcached" still gave "What is and contrast?". A lookahead in front of the first operand refuses that, and such a query is left undecomposed.
- 23 new test cases. Against the unfixed source 14 fail and 9 pass; the 9 are controls. With the lookahead removed 3 fail. The suite is 4691 passed on Python 3.11 and 3.12.

**Why this work, this session:** #465 was filed by the 2026-12-22 hunt and was the smallest open bug in a priority-tier repo.

**Open questions / blockers:** none for this issue. Not changed: when an operand contains a connector ("Compare Tom and Jerry with Itchy and Scratchy") the first connector still wins. The outside draft PR #407 (for #405) edits the same file and will need a rebase.

**Next session:** none queued. PR #466.

## 2026-12-23 — Issue #463: on a large corpus the dense channel returned at most 40 rows

- pgvector's HNSW index scan returns at most `hnsw.ef_search` rows, whatever `LIMIT` asks for, and the default is 40. Nothing in the repo set it. Once the corpus was large enough for the planner to use the index, `Retriever.search(k=50)` returned 40 chunks and the rerank pool was 40 deep for every `k` from 11 up. The existing `pg` tests index three to five rows, which Postgres sorts without the index, so none of them saw it.
- The dense statement now runs with `hnsw.ef_search` raised to `min(candidate_k, 1000)` when the current value is lower. A higher value set by the caller or the database is left alone.
- The value that was there is put back before the search returns. This matters inside a transaction the caller already has open: the search runs in a savepoint there, and releasing a savepoint keeps a `SET LOCAL`, so without the restore the caller's later statements would have run with the search's value. If the dense statement fails, nothing is restored by hand, because the rollback undoes the setting.
- pgvector accepts at most 1000. For `k` above 250 (or above 62 with a multi-hop rewriter) an index scan still returns at most 1000 dense rows. The docstring and `docs/architecture.md` say so. `hnsw.iterative_scan` would lift this, but it needs pgvector 0.8.0 and the repo declares no minimum pgvector version.
- There is one dense SQL statement in the repo, in `Retriever._hybrid_search`. `search`, `rerank_pool`, the streaming pipeline and the multi-hop path all go through it.
- Measured on PostgreSQL 17.6 with pgvector 0.8.7 and 3000 documents: `search(k=50)` returned 40 results before and 50 after; `rerank_pool(k=20)` returned 40 before and 80 after.
- 41 new test cases, 24 of them against a real database. They index 4000 documents once and check, with `EXPLAIN` on the same connection, that every dense statement really is an index scan. Against the unfixed source 40 fail and 1 passes; the one that passes asks for exactly 40 rows and is a control. The new file takes about 6 seconds, nearly all of it indexing. The suite is 4708 passed on Python 3.11 and 3.12, and the 50 database tests pass locally and in CI on the pg16 image.

**Why this work, this session:** #463 was filed on 2026-12-22 and is the only open priority:high issue in this repo.

**Open questions / blockers:** none for this issue. Two things to know. In pgvector 0.8.7 the planner's cost for an index scan grows with `hnsw.ef_search`, so raising it also moves some mid-sized queries from the index to a sort; the counts are right either way. And every search now sends one extra statement to read the setting (two more when it has to raise it): a default `k=5` search went from a median of 1.41 ms to 1.52 ms on a local socket.

**Next session:** none queued. PR #468. A follow-up worth considering is declaring a pgvector version floor so that `hnsw.iterative_scan` can serve depths above 1000.

## 2026-12-23 — Issue #467: with stderr closed, error lines and argparse usage text were written to stdout

- When a command is started with stderr closed (`2>&-`), Python sets `sys.stderr` to `None`, and `print(..., file=None)` writes to stdout. Every diagnostic in `evals/run_eval.py` and the scripts is printed that way, so `bench_reranker.py --k 0 --output json` put the usage block on the stream the JSON is read from, and a running telemetry dashboard printed its `serving` line and the traceback of each failed request to stdout.
- `rag_kit/io_utils.py` has a new `standing_in_for_a_missing_stderr`, applied as a decorator on the `main` of all seven entry points: `evals/run_eval.py`, the five scripts and `demo/streaming/server.py`. While `main` runs, a missing `sys.stderr` is a stream that discards, and a closed descriptor 2 is opened on the null device. Both are put back when `main` returns.
- The second part matters because the operating system hands out the lowest free number. Before the fix the temp file behind `bench_streaming.py --out`, the three eval results files and the dashboard's listening socket were each given descriptor 2, and the two child processes `capture_demo.py --launch-server` starts were handed a closed descriptor 2.
- 49 new tests. They start real child processes with descriptor 2 closed and compare stdout, output files and exit code with the same command under `2>/dev/null`. Against the unfixed source 40 fail and 9 pass; the 9 are controls. The suite is 4740 passed on Python 3.11 and 3.12.

**Why this work, this session:** #467 was filed by the 2026-12-23 hunt; the same class had already been fixed in llm-eval-harness, chunking-strategies-lab and embedding-model-shootout.

**Open questions / blockers:** none for this issue. Not covered: a file opened while modules are imported, before `main` runs, can still be given descriptor 2 for the moment it is open. Not run: `capture_demo.py --launch-server` against the real server and `curl` with stderr closed (the test swaps the two commands for a reporter so port 8765 is not bound), Linux, and the pg-marked tests.

**Next session:** none queued. PR #469.

## 2026-12-24 — Issue #470: an uncited claim ending in a capital after `vs.` or `e.g.` passed on the next sentence's citation

- A lone capital with a period ends a sentence ("vitamin C.") unless it is a name's initial ("Dr. J. Smith"). The rule's comment said the initial must follow a title, but the code tested the whole abbreviation list, so `vs.`, `i.e.`, `e.g.`, `cf.`, `viz.` and `U.S.` all counted. "We compared vitamin A vs. C." merged into the next sentence and was accepted on that sentence's marker.
- The same line never asked whether the word in front was written as an abbreviation, so "A vs C.", "see fig C.", "They are Gen Z." and "The board is Rev C." were accepted too. The issue did not list these; they are fixed by the same change.
- The name context is now a named set, `_NAME_CONTEXT_TITLES`: the titles of `_TITLE_ABBREVIATIONS` plus `ms`, `st` and `sr`. A member counts only in title case (`Dr`, not `dr` or `DR`). `Rev` and `Gen` count only when written with their period. `_is_name_context` is the one function that decides, and the comment beside the set says what is in it and why.
- `Dr. J. Smith`, `(Dr. J. Smith)`, `Dr J. Smith`, `Dr. J. K. Smith`, `St. J. Vianney` and `Sr. M. Teresa` are still one sentence.
- 262 new test cases, most of them a table over every entry of the abbreviation list in three cases, with and without its period. Against the unfixed source 229 fail and 33 pass; the 33 are controls. The suite is 5019 passed on Python 3.11 and 3.12.

**Why this work, this session:** #470 was filed by the 2026-12-24 hunt.

**Open questions / blockers:** none for this issue. Three things to know. An initial after a Latin marker is now cut, so `See e.g. J. Smith's paper [cite:a].` and `Roe vs. J. Doe ...` are refused; nothing separates them from `e.g. C. The ...`. A claim that ends in a title and a capital, `The patient saw Dr. C.` or `The board is Rev. C.` with the period, still merges into the next sentence as it did before. And `J. K. Rowling wrote it [cite:a].` with no title in front is refused before and after this change, although the issue's acceptance list names it: an initial after an ordinary word never had a name context. Not run: Linux and the pg-marked tests.

**Next session:** none queued. PR #471.

## 2026-12-25 — Issue #472: a cited sentence naming `E. coli` was cut after the capital and refused

- A lone capital with a period ends a sentence ("vitamin C.") unless it is a name's initial after a title ("Dr. J. Smith"). The rule never looked at the word after the capital, so `The outbreak was caused by E. coli in 2020 [cite:doc-1].` was cut into `... caused by E.` and `coli in 2020 [cite:doc-1].` and refused. #471 narrowed the name context to titles, and that added the same refusal behind `e.g.`, `vs.`, `i.e.`, `cf.` and `U.S.`.
- The lone-capital rule now also reads what follows: a lowercase letter means the sentence carries on. This is the test the `a.m.`, `etc.`, `et al.`, `Inc.`, `Jr.` and lowercase `rev.` rules already use. Before a capital, a digit, a bracket, a quote or a marker, nothing changes, so `vitamin C. The sky ...`, `vs. C. The sky ...` and `Gen Z. The ...` are still refused.
- A script built 27,140 texts and ran them on the parent of #471, on `main` and on the fix. From `main`, 7,020 texts go from refused to accepted and none the other way. Every one of the 7,020 continues with a lowercase letter; none is an uncited claim followed by a capitalised cited sentence.
- The cost is written beside the rule: `The best source is vitamin C. iPhone sales rose [cite:doc-1].` is now read as one cited sentence. Measured on `main`, the older lowercase rules already did the same in front of `iPhone`, `mRNA`, `pH` and `eBay`, in 60 of 60 combinations.
- One existing test row moved. `Pick (A. first option [cite:doc-1].` was listed as refused in the #459 test file because the bare form was refused then. The bare form is now accepted on purpose, so the row became a small test that the bare and wrapped forms are both accepted. The session stopped when this row failed and resumed after the coordinator decided to move it.
- 689 new test cases. Against the unfixed source 233 fail and 456 pass; the 456 are controls. The suite is 5707 passed on Python 3.11 and 3.12.

**Why this work, this session:** #472 was filed by a review of the 2026-12-24 run's own merges; it is a regression from #471.

**Open questions / blockers:** none for this issue. Three things to know. `See e.g. J. Smith's paper [cite:a].` is still refused, because the word after the initial is capitalised. When a gated abbreviation stands directly in front of the genus (`Acme Inc. E. coli`, `5 a.m. E. coli`), that abbreviation's own rule cuts at its period, before and after this change; the new test file records this as current behaviour, not as a requirement. And a bracket or quote before the lowercase word is still a boundary. Not run: Linux and the pg-marked tests.

**Next session:** none queued. PR #473.

## 2026-12-25 — Issue #474: a gated abbreviation directly before a one-letter genus stays cut, as an accepted limit

- `The supplier, Acme Inc. E. coli testing was negative [cite:doc-1].` is cut at `Inc.` and refused, because the rule for `Inc.` sees the capital `E.` after it. The issue asked for a measurement and allowed either a fix or a written reason. The measurement gave the written reason.
- The table: of the 105 spellings of the abbreviation list with a period, 50 are already read as one sentence in front of `E. coli`, 39 are cut by a rule that wants a lowercase word next (`a.m.`, `etc.`, `et al.`, `Inc.`, `Jr.`, lowercase `rev.` and the like), and 16 are cut by a rule no lowercase word satisfies (`No.`, `Fig.`, lowercase `ms.`). The issue's first example reproduces as written.
- A fix was built in a scratch copy: read past the capital to the lowercase word. Over 27,350 generated texts it accepted the 1,680 rows the issue wanted, and it also accepted 72 of 72 texts where an uncited claim is followed by a cited sentence that opens with `E. coli`, `S. aureus`, `C. elegans` or `A. thaliana`. `The vendor of record is Acme Inc. E. coli was found in the samples [cite:doc-1].` has the same tokens around the period as the issue's row, so a token rule cannot tell them apart.
- Nothing in the splitter changed. A comment beside the rule gives the reason and the numbers, a new test file pins the 72 rows as refused and the table for all 105 spellings, and the comment over the existing `CUT_BY_THEIR_OWN_GATE` record now says the fix was looked for and declined.
- 263 new test cases. Because the source change is a comment, all 263 pass against the unchanged source. Against the scratch fix 119 fail and 144 pass. The suite is 5970 passed on Python 3.11 and 3.12.

**Why this work, this session:** #474 was filed during the fix for #472 (PR #473) as the same false refusal one token to the left.

**Open questions / blockers:** none for this issue. Two things to know. The refused form can be reworded so the genus does not follow the abbreviation (`Acme Inc., reported that E. coli ...`, `at 5 a.m. and E. coli ...`), and those are accepted. And an abbreviation with no rule of its own already merges with a following genus sentence: `The lab is in the U.S. E. coli was found [cite:doc-1].` is accepted on `main`, as any sentence after `U.S.` is; that is the gap #191 records, not something this session changed. Not run: Linux and the pg-marked tests.

**Next session:** none queued. PR #475.
