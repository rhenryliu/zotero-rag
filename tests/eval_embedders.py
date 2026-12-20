"""Compare embedders on ``tests/eval_queries.json`` WITHOUT re-ingesting.

Switching ``EMBEDDER`` re-embeds the whole library (hours for the larger models)
and can evict another embedder's table, so this script never goes through
``ingest`` (it exits if the ACTIVE embedder has no table yet, rather than letting
the pipeline build one). It reads chunk texts from the active table, embeds a fixed sample
(every gold chunk plus random distractors) directly with each named
``rag.config.EMBEDDERS`` entry, and searches by brute-force cosine in memory.

The sample is EASIER than the real index (most sibling chunks of the gold papers
are left out), so use the numbers to rank embedders against each other, not as
absolute recall. Vectors are used at native dimension (``MRL_TRUNCATE_4B`` is not
applied). ``--siblings`` adds every chunk of the gold papers for a harder,
slower test. With ~50 queries a difference of one or two hits is a tie.

    conda activate zotero-rag
    python tests/eval_embedders.py qwen3-0.6b qwen3-4b
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import embedding_text  # noqa: E402
from rag.config import EMBED_BATCH, EMBED_NUM_CTX, EMBEDDERS, INSTRUCTION_TASK  # noqa: E402
from rag.embedding import embedder_id  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

QUERIES_PATH = Path(__file__).with_name("eval_queries.json")

# Random non-gold chunks added to the sample; fixed seed so runs are comparable.
N_DISTRACTORS = 4000
SAMPLE_SEED = 1

# Cut-offs reported for the gold chunk's rank.
RECALL_AT: tuple[int, ...] = (1, 5, 10, 32)


def build_sample(siblings: bool) -> tuple[list[dict], list[str], list[int]]:
    """Build the evaluation sample from the active table.

    Args:
        siblings: Also include every chunk of each gold document.

    Returns:
        ``(queries, texts, gold_index)`` where ``gold_index[i]`` is the position in
        ``texts`` of query ``i``'s gold chunk. Queries whose anchor no longer
        matches a chunk are dropped (and reported).
    """
    with open(QUERIES_PATH, encoding="utf-8") as f:
        queries = json.load(f)
    pipeline = RAGPipeline()
    if pipeline._table_name(embedder_id()) not in pipeline._table_names():
        sys.exit(f"No table for the active embedder {embedder_id()!r}; run `ingest` first.")
    table = pipeline._prepare()
    rows = table.to_lance().to_table(columns=["id", "doc_id", "title", "text"]).to_pylist()
    rows.sort(key=lambda r: r["id"])  # table order changes on compaction; keep the sample fixed
    for row in rows:
        row["squashed"] = " ".join(row["text"].split())  # anchors are whitespace-squashed
    gold_docs = {d for q in queries for d in (q["doc_id"], *q.get("aliases", []))}
    gold_rows: list[dict] = []
    kept: list[dict] = []
    for query in queries:
        match = next(
            (
                r
                for r in rows
                if r["doc_id"] in (query["doc_id"], *query.get("aliases", []))
                and query["anchor"] in r["squashed"]
            ),
            None,
        )
        if match is None:
            print(f"WARNING: gold chunk not found, skipping: {query['question'][:70]}")
            continue
        kept.append(query)
        gold_rows.append(match)
    # Drop every anchor-matching chunk (the gold chunk and any duplicate-copy twin)
    # from the distractor pool, so a twin cannot outrank its own gold.
    anchors = [q["anchor"] for q in kept]
    rest = [r for r in rows if not any(a in r["squashed"] for a in anchors)]
    sample = list(gold_rows)
    if siblings:
        sample += [r for r in rest if r["doc_id"] in gold_docs]
        rest = [r for r in rest if r["doc_id"] not in gold_docs]
    sample += random.Random(SAMPLE_SEED).sample(rest, min(N_DISTRACTORS, len(rest)))
    # Embedded exactly as ingest embeds them (title prefix per EMBED_TITLE_PREFIX).
    return kept, [embedding_text(r["title"], r["text"]) for r in sample], list(range(len(gold_rows)))


def embed(model: str, texts: list[str]) -> np.ndarray:
    """Embed texts with an Ollama model and L2-normalise them.

    Args:
        model: Ollama model tag.
        texts: Texts to embed.

    Returns:
        A ``(len(texts), dim)`` float32 array of unit vectors.
    """
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        resp = ollama.embed(
            model=model, input=texts[start : start + EMBED_BATCH], options={"num_ctx": EMBED_NUM_CTX}
        )
        vectors.extend(resp["embeddings"])
    arr = np.asarray(vectors, dtype=np.float32)
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9, None)


def main() -> None:
    """Embed the sample with each named embedder and report gold-chunk ranks."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("names", nargs="+", choices=sorted(EMBEDDERS))
    parser.add_argument("--siblings", action="store_true", help="Add all chunks of the gold papers.")
    args = parser.parse_args()

    queries, texts, gold_index = build_sample(args.siblings)
    print(f"{len(queries)} queries over {len(texts)} chunks")
    for name in args.names:
        spec = EMBEDDERS[name]
        # Same asymmetry as rag.embedding: instruction on queries only.
        prefix = f"Instruct: {INSTRUCTION_TASK}\nQuery: " if spec.instruct else ""
        start = time.time()
        doc_vecs = embed(spec.ollama_model, texts)
        query_vecs = embed(spec.ollama_model, [prefix + q["question"] for q in queries])
        elapsed = time.time() - start
        scores = query_vecs @ doc_vecs.T
        ranks = np.array(
            # Strict ">" resolves exact ties in the gold chunk's favour.
            [int((scores[i] > scores[i, g]).sum()) + 1 for i, g in enumerate(gold_index)]
        )
        recall = "  ".join(f"R@{k} {int((ranks <= k).sum())}/{len(ranks)}" for k in RECALL_AT)
        print(f"{name:<12} {recall}  MRR {float((1 / ranks).mean()):.3f}  ({elapsed:.0f}s to embed)")


if __name__ == "__main__":
    main()
