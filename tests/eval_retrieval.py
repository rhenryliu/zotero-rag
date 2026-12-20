"""Retrieval eval over ``tests/eval_queries.json`` (hand-written, library-specific).

Each query was written from one chunk of the library and records that chunk's
``doc_id`` plus a short verbatim ``anchor`` string from its text. Gold chunks are
resolved by whitespace-insensitive substring at run time (not by chunk id), so
the labels survive a re-chunk as long as the extracted text is unchanged. A query
whose anchor no longer matches any chunk is listed in a warning; it still counts
at document level but can only miss at chunk level. ``aliases`` lists the
``doc_id`` of other Zotero copies of the same work, which count as gold too
(title dedup may keep either copy).

Two modes:

* ``pipeline`` -- runs ``RAGPipeline.retrieve`` exactly as ``query`` does
  (rerank, title dedup, relevance floor, diversity selection) and scores the
  final top-k. This is the regression check for any retrieval change.
* ``rerankers <name> ...`` -- reorders the active table's first-stage candidates
  with the named ``rag.config.RERANKERS`` entries and compares them against plain
  vector order, using the production device, batch size and token cap. Run ONE
  reranker per invocation for the larger models: MPS memory is not reliably
  released between models in a single process.

MRR is truncated at the list length, so it is MRR@top_k in ``pipeline`` mode and
MRR@``RERANK_CANDIDATES`` in ``rerankers`` mode; do not compare the two.

With ~50 queries a difference of one or two hits is a tie. Run from the repo root:

    conda activate zotero-rag
    python tests/eval_retrieval.py pipeline
    python tests/eval_retrieval.py rerankers bge
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import RERANK_CANDIDATES, RERANK_DEVICE, RERANKERS, TOP_K  # noqa: E402
from rag.embedding import embed_query, embedder_id  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.reranking import RERANK_BATCH_SIZE, RERANK_MAX_TOKENS  # noqa: E402

QUERIES_PATH = Path(__file__).with_name("eval_queries.json")

# Rank assigned when the gold item is absent from the candidate list.
MISSING = 10**9

# Far-off-domain probes for the relevance floor: ``pipeline`` mode should return
# no hits for these.
OFF_TOPIC: list[str] = [
    "What hydration ratio gives the best sourdough bread crumb?",
    "How does CRISPR-Cas9 achieve target specificity in mammalian cells?",
    "What are the tax implications of exercising incentive stock options?",
    "Which exercises best rehabilitate a torn anterior cruciate ligament?",
    "How did the Treaty of Westphalia change European diplomacy?",
    "What dopant concentration maximises silicon solar cell efficiency?",
]


def load_queries() -> list[dict]:
    """Load the eval queries.

    Returns:
        Query dicts with ``question``, ``doc_id``, ``page``, ``title`` and ``anchor``.
    """
    with open(QUERIES_PATH, encoding="utf-8") as f:
        return json.load(f)


def squash(text: str) -> str:
    """Collapse all whitespace runs to single spaces.

    Anchors are stored squashed, so matching ignores line-break differences.

    Args:
        text: Chunk text.

    Returns:
        The text with whitespace normalised.
    """
    return " ".join(text.split())


def is_gold_chunk(hit: dict, query: dict) -> bool:
    """Return whether a retrieved chunk is the query's gold chunk.

    Args:
        hit: A chunk dict with ``doc_id`` and ``text``.
        query: An eval query dict.

    Returns:
        True when the chunk contains the anchor.
    """
    # Anchors are unique across the index except between Zotero duplicate copies
    # of one work, so matching on the anchor alone is deliberate.
    return query["anchor"] in squash(hit["text"])


def gold_ranks(hits: list[dict], query: dict) -> tuple[int, int]:
    """Return the 1-based ranks of the gold document and gold chunk.

    Args:
        hits: Retrieved chunks, best first.
        query: An eval query dict.

    Returns:
        ``(doc_rank, chunk_rank)``; ``MISSING`` when absent.
    """
    gold_docs = {query["doc_id"], *query.get("aliases", [])}
    doc = next((i for i, h in enumerate(hits, 1) if h["doc_id"] in gold_docs), MISSING)
    chunk = next((i for i, h in enumerate(hits, 1) if is_gold_chunk(h, query)), MISSING)
    return doc, chunk


def summarise(ranks: list[tuple[int, int]], k: int) -> str:
    """Format hit counts and MRR for a list of ``(doc_rank, chunk_rank)`` pairs.

    Args:
        ranks: One pair per query.
        k: Cut-off for the "in top k" columns.

    Returns:
        A one-line summary.
    """
    n = len(ranks)
    doc = [d for d, _ in ranks]
    chunk = [c for _, c in ranks]

    def mrr(values: list[int]) -> float:
        return sum(1.0 / v for v in values) / n

    return (
        f"doc@1 {sum(d == 1 for d in doc)}/{n}  doc@{k} {sum(d <= k for d in doc)}/{n}  "
        f"doc MRR {mrr(doc):.3f}  |  chunk@1 {sum(c == 1 for c in chunk)}/{n}  "
        f"chunk@{k} {sum(c <= k for c in chunk)}/{n}  chunk MRR {mrr(chunk):.3f}"
    )


def open_pipeline() -> RAGPipeline:
    """Open the pipeline, refusing to run if the active embedder has no table.

    ``RAGPipeline._prepare`` ingests the whole library when the table is missing
    (and may then evict another embedder's table); an eval must never do that.

    Returns:
        A pipeline whose active table already exists.
    """
    pipeline = RAGPipeline()
    if pipeline._table_name(embedder_id()) not in pipeline._table_names():
        sys.exit(f"No table for the active embedder {embedder_id()!r}; run `ingest` first.")
    return pipeline


def unresolved_anchors(pipeline: RAGPipeline, queries: list[dict]) -> list[str]:
    """Find queries whose anchor no longer matches any chunk of its document.

    Args:
        pipeline: A pipeline with the active table available.
        queries: Eval query dicts.

    Returns:
        The questions whose gold chunk cannot be located (document-level scoring
        still works for these).
    """
    table = pipeline._prepare()
    rows = table.to_lance().to_table(columns=["doc_id", "text"]).to_pylist()
    by_doc: dict[str, list[str]] = {}
    for row in rows:
        by_doc.setdefault(row["doc_id"], []).append(squash(row["text"]))
    lost = []
    for q in queries:
        texts = [t for d in (q["doc_id"], *q.get("aliases", [])) for t in by_doc.get(d, [])]
        if not any(q["anchor"] in text for text in texts):
            lost.append(q["question"])
    return lost


def run_pipeline(top_k: int) -> None:
    """Score the final output of ``RAGPipeline.retrieve`` for every query.

    Args:
        top_k: Number of chunks requested from ``retrieve``.
    """
    pipeline = open_pipeline()
    queries = load_queries()
    lost = unresolved_anchors(pipeline, queries)
    if lost:
        print(f"WARNING: {len(lost)} gold chunks not found in the index (chunk-level misses):")
        for question in lost:
            print(f"  - {question}")
    ranks, empty, fallback = [], 0, 0
    start = time.time()
    for query in queries:
        hits = pipeline.retrieve(query["question"], top_k)
        empty += not hits
        # A reranked hit carries its absolute score; its absence means retrieve()
        # fell back to vector order (reranker off or failed), with no relevance floor.
        fallback += bool(hits) and "score" not in hits[0]
        ranks.append(gold_ranks(hits, query))
    per_query = (time.time() - start) / len(queries)
    print(f"pipeline (top {top_k}): {summarise(ranks, top_k)}")
    print(f"  {per_query:.1f}s per query; {empty} on-topic queries returned nothing")
    if fallback:
        print(f"  WARNING: {fallback} queries fell back to vector order (reranker off or failed)")
    refused = sum(not pipeline.retrieve(q, top_k) for q in OFF_TOPIC)
    print(f"  off-topic probes refused: {refused}/{len(OFF_TOPIC)}")


def first_stage(pipeline: RAGPipeline, question: str) -> list[dict]:
    """Return the active table's vector-search candidates for a question.

    Args:
        pipeline: A pipeline with the active table available.
        question: The query text.

    Returns:
        ``RERANK_CANDIDATES`` chunk dicts in vector order.
    """
    table = pipeline._prepare()
    return table.search(embed_query(question)).limit(RERANK_CANDIDATES).to_list()


def run_rerankers(names: list[str], top_k: int) -> None:
    """Compare ``RERANKERS`` entries on the same first-stage candidates.

    Args:
        names: Keys of ``rag.config.RERANKERS`` to evaluate.
        top_k: Cut-off for the "in top k" columns.
    """
    from sentence_transformers import CrossEncoder

    pipeline = open_pipeline()
    queries = load_queries()
    candidates = [first_stage(pipeline, q["question"]) for q in queries]
    base = [gold_ranks(c, q) for c, q in zip(candidates, queries)]
    reachable = sum(chunk < MISSING for _, chunk in base)
    print(f"gold chunk among the {RERANK_CANDIDATES} candidates: {reachable}/{len(queries)} (ceiling)")
    print(f"{'vector order':<14} {summarise(base, top_k)}")
    for name in names:
        spec = RERANKERS[name]
        model = CrossEncoder(
            spec.model, device=RERANK_DEVICE, trust_remote_code=spec.trust_remote_code
        )
        model.max_seq_length = RERANK_MAX_TOKENS
        model.predict([("warm-up query", "warm-up passage")])
        ranks, seconds = [], []
        for cands, query in zip(candidates, queries):
            start = time.time()
            scores = model.predict(
                [(query["question"], c["text"]) for c in cands], batch_size=RERANK_BATCH_SIZE
            )
            seconds.append(time.time() - start)
            # Stable sort: tied scores keep vector order.
            order = sorted(range(len(cands)), key=lambda i: float(scores[i]), reverse=True)
            ranks.append(gold_ranks([cands[i] for i in order], query))
        median = sorted(seconds)[len(seconds) // 2]
        print(f"{name:<14} {summarise(ranks, top_k)}  |  {median:.2f}s per query")
        del model


def main() -> None:
    """Parse arguments and run the selected mode."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    pipe = sub.add_parser("pipeline", help="Score RAGPipeline.retrieve end to end.")
    pipe.add_argument("--top-k", type=int, default=TOP_K)
    rer = sub.add_parser("rerankers", help="Compare RERANKERS entries on fixed candidates.")
    rer.add_argument("names", nargs="+", choices=sorted(RERANKERS))
    rer.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    if args.mode == "pipeline":
        run_pipeline(args.top_k)
    else:
        run_rerankers(args.names, args.top_k)


if __name__ == "__main__":
    main()
