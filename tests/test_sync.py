"""End-to-end check of ``RAGPipeline.sync`` on a throwaway library and index.

Builds a small Zotero-shaped directory (PDFs plus a minimal ``zotero.sqlite``) and
a fresh index in a temp folder, with embedding replaced by deterministic fake
vectors -- so it needs neither Ollama nor the real library and never touches the
real index. Covers: old-format manifest backfill, a removed PDF, a PDF replaced by
a shorter one, the first PDF of a multi-PDF folder removed (the bare ``doc_id``
shifts to the next file), a quote in a ``doc_id``, a touched-but-unchanged PDF, a
title change, a PDF with no text, a failed metadata lookup, an unreadable
replacement, ``--dry-run``, and a second run that changes nothing. Run:

    conda activate zotero-rag && python tests/test_sync.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import fitz
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag.pipeline as pipeline_module  # noqa: E402
from rag.embedding import effective_dim, embedder_id  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

# Texts handed to the fake embedder, so the test can assert what was (re-)embedded.
EMBEDDED: list[str] = []


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Return deterministic unit vectors (seeded by each text's hash).

    Args:
        texts: Chunk texts.

    Returns:
        One ``effective_dim()``-long unit vector per text.
    """
    EMBEDDED.extend(texts)
    out = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
        vec = np.random.default_rng(seed).standard_normal(effective_dim())
        out.append((vec / np.linalg.norm(vec)).tolist())
    return out


def write_pdf(path: Path, marker: str, pages: int) -> None:
    """Write a PDF whose every page carries ``marker`` in ordinary prose.

    Args:
        path: Destination path (parent folders are created).
        marker: Word that identifies this file's content in the index.
        pages: Number of pages; 0 writes a single blank (textless) page.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for page_no in range(max(pages, 1)):
        page = doc.new_page()
        if pages:
            lines = [
                f"{marker} page {page_no} line {i}: the quick brown fox jumps over the lazy dog."
                for i in range(40)
            ]
            page.insert_textbox(fitz.Rect(50, 50, 550, 800), "\n".join(lines), fontsize=8)
    doc.save(path)
    doc.close()


def write_zotero_db(zotero_dir: Path, titles: dict[str, tuple[str, str]]) -> None:
    """Write a minimal ``zotero.sqlite`` holding a title and date per attachment key.

    Args:
        zotero_dir: The fake Zotero data directory.
        titles: ``{attachment_key: (title, date)}``.
    """
    db = zotero_dir / "zotero.sqlite"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE fields (fieldID INTEGER, fieldName TEXT);
        CREATE TABLE itemData (itemID INTEGER, fieldID INTEGER, valueID INTEGER);
        CREATE TABLE itemDataValues (valueID INTEGER, value TEXT);
        CREATE TABLE items (itemID INTEGER, key TEXT);
        CREATE TABLE itemAttachments (itemID INTEGER, parentItemID INTEGER);
        INSERT INTO fields VALUES (1, 'title'), (2, 'date');
        """
    )
    for n, (key, (title, date)) in enumerate(titles.items()):
        parent, attachment = 100 + n, 200 + n
        con.execute("INSERT INTO items VALUES (?, ?)", (attachment, key))
        con.execute("INSERT INTO itemAttachments VALUES (?, ?)", (attachment, parent))
        con.execute("INSERT INTO itemDataValues VALUES (?, ?)", (2 * n, title))
        con.execute("INSERT INTO itemDataValues VALUES (?, ?)", (2 * n + 1, date))
        con.execute("INSERT INTO itemData VALUES (?, 1, ?)", (parent, 2 * n))
        con.execute("INSERT INTO itemData VALUES (?, 2, ?)", (parent, 2 * n + 1))
    con.commit()
    con.close()


def snapshot(pipe: RAGPipeline) -> dict[str, list[dict]]:
    """Return the table's rows grouped by ``doc_id``.

    Args:
        pipe: The pipeline under test.

    Returns:
        ``{doc_id: [row, ...]}`` with ``id``, ``title``, ``year``, ``pdf_path``, ``text``.
    """
    table = pipe.db.open_table(pipe._table_name(embedder_id()))
    columns = ["id", "doc_id", "title", "year", "pdf_path", "text"]
    out: dict[str, list[dict]] = {}
    for row in table.to_lance().to_table(columns=columns).to_pylist():
        out.setdefault(row["doc_id"], []).append(row)
    return out


def main() -> None:
    """Run the scenario; raises ``AssertionError`` on the first failed check."""
    pipeline_module.embed_documents = fake_embed
    root = Path(tempfile.mkdtemp(prefix="zotero_rag_sync_test_"))
    try:
        zotero, storage = root / "Zotero", root / "Zotero" / "storage"
        titles = {key: (f"Title {key}", "2020-01-01") for key in "ABCDEF"}
        write_pdf(storage / "A" / "a.pdf", "alpha", 1)
        write_pdf(storage / "B" / "b.pdf", "bravo", 4)
        write_pdf(storage / "C" / "c1.pdf", "charlie", 1)
        write_pdf(storage / "C" / "c2.pdf", "delta", 1)
        write_pdf(storage / "D" / "d.pdf", "blank", 0)
        write_pdf(storage / "E" / "e.pdf", "echo", 1)
        write_pdf(storage / "F" / "f.pdf", "foxtrot", 1)
        write_pdf(storage / "F" / "it's.pdf", "golf", 1)
        write_zotero_db(zotero, titles)

        pipe = RAGPipeline(zotero_dir=zotero, index_dir=root / "index")
        active = embedder_id()
        pipe.ingest()
        before = snapshot(pipe)
        assert set(before) == {"A", "B", "C", "C__c2", "E", "F", "F__it's"}, set(before)
        manifest = pipe._load_manifest(active)
        assert set(manifest) == set(before) | {"D"}  # textless PDF is marked done
        assert all(fp and len(fp["sha256"]) == 64 for fp in manifest.values())
        b_chunks = len(before["B"])
        assert b_chunks > 2

        # Old-format manifest (bare id list): dry run writes nothing, a real run
        # backfills fingerprints without re-embedding or deleting anything.
        manifest_path = pipe._manifest_path(active)
        manifest_path.write_text(json.dumps(sorted(manifest)))
        legacy_bytes = manifest_path.read_bytes()
        EMBEDDED.clear()
        pipe.sync(dry_run=True)
        assert manifest_path.read_bytes() == legacy_bytes
        pipe.sync(assume_yes=True)
        assert not EMBEDDED, "backfill must not re-embed"
        assert all(pipe._load_manifest(active).values())
        assert snapshot(pipe) == before

        # Change the library. C goes back to a legacy entry so its shift is caught
        # by the stored path, not by a hash.
        shutil.rmtree(storage / "A")
        write_pdf(storage / "B" / "b.pdf", "bravonew", 1)
        (storage / "C" / "c1.pdf").unlink()
        manifest = pipe._load_manifest(active)
        manifest["C"] = None
        pipe._save_manifest(active, manifest)
        (storage / "F" / "it's.pdf").unlink()
        os.utime(storage / "F" / "f.pdf", (1, 1))  # touched, same bytes
        titles["E"] = ("Retitled E", "2021-05-05")
        write_zotero_db(zotero, titles)

        EMBEDDED.clear()
        pipe.sync(assume_yes=True)
        after = snapshot(pipe)
        assert set(after) == {"B", "C", "E", "F"}, set(after)
        assert 0 < len(after["B"]) < b_chunks, "stale tail of the replaced PDF must go"
        assert all("bravonew" in r["text"] for r in after["B"])
        assert all("delta" in r["text"] and r["pdf_path"].endswith("c2.pdf") for r in after["C"])
        assert all(r["title"] == "Retitled E" and r["year"] == "2021" for r in after["E"])
        assert after["F"] == before["F"]
        assert not any("foxtrot" in t or "echo" in t for t in EMBEDDED), "unchanged PDFs re-embedded"
        manifest = pipe._load_manifest(active)
        assert set(manifest) == {"B", "C", "D", "E", "F"} and all(manifest.values())

        # Idempotent: a second run changes nothing.
        EMBEDDED.clear()
        pipe.sync(assume_yes=True)
        assert not EMBEDDED and snapshot(pipe) == after
        assert pipe._load_manifest(active) == manifest

        # Failed metadata lookup must not overwrite titles with filenames.
        (zotero / "zotero.sqlite").unlink()
        pipe.sync(assume_yes=True)
        assert snapshot(pipe) == after

        # A replacement that cannot be read keeps its old chunks and fingerprint.
        (storage / "E" / "e.pdf").write_bytes(b"not a pdf")
        pipe.sync(assume_yes=True)
        assert snapshot(pipe)["E"] == after["E"]
        assert pipe._load_manifest(active)["E"] == manifest["E"]

        # A readable replacement while metadata is unavailable keeps the stored
        # title and year instead of taking the filename.
        write_pdf(storage / "E" / "e.pdf", "echonew", 1)
        pipe.sync(assume_yes=True)
        e_rows = snapshot(pipe)["E"]
        assert all("echonew" in r["text"] for r in e_rows)
        assert all(r["title"] == "Retitled E" and r["year"] == "2021" for r in e_rows)

        # Legacy entry for a textless first PDF: with no chunks there is no stored
        # path to compare, so when that PDF is removed the bare key must be
        # re-indexed from the next file, not adopted (its content would be lost).
        write_pdf(storage / "G" / "g1.pdf", "blank", 0)
        write_pdf(storage / "G" / "g2.pdf", "hotel", 1)
        pipe.ingest()
        assert "G" not in snapshot(pipe) and "G__g2" in snapshot(pipe)
        legacy = pipe._load_manifest(active)
        legacy["G"] = None
        pipe._save_manifest(active, legacy)
        (storage / "G" / "g1.pdf").unlink()
        pipe.sync(assume_yes=True)
        final = snapshot(pipe)
        assert "G__g2" not in final
        assert all("hotel" in r["text"] for r in final["G"]) and final["G"]

        # An empty storage folder must not be read as "everything was removed".
        for folder in storage.iterdir():
            shutil.rmtree(folder)
        pipe.sync(assume_yes=True)
        assert snapshot(pipe) == final
        print("\nAll sync checks passed.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
