"""Text chunking and the embedding-size guard chain.

Prose is packed across page breaks by :func:`chunk_document`; tables are kept
per-page and never routed through it. A chunk larger than the embedding runner's
batch crashes it (EOF), so :func:`_hard_split` and :func:`split_oversized_records`
enforce ``MAX_EMBED_CHARS`` as the final net.
"""

from __future__ import annotations

import re
import warnings

from .config import (
    CHUNK_CHARS,
    CHUNK_OVERLAP,
    EMBED_TITLE_PREFIX,
    MAX_EMBED_CHARS,
    MIN_CHUNK_CHARS,
    TITLE_PREFIX_MAX_CHARS,
)

# --- Reference-list detection -------------------------------------------------
# Thresholds calibrated on this library: 25 of 25 sampled hits were pure
# bibliography and none of the eval's gold chunks was hit. They err towards
# keeping a chunk, so some reference chunks survive.
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b")  # publication year, e.g. 2019a
_INITIAL_RE = re.compile(r"\b[A-Z]\.(?=[\s,A-Z\-])")  # author initial, e.g. "J."
_WORD_RE = re.compile(r"[A-Za-z]+")
_STOPWORDS = frozenset(
    "the of and to in is that we for are with this as by be on which can from it an at "
    "our not have these".split()
)
REF_MIN_YEARS_PER_1000 = 4.0  # publication years per 1000 characters
REF_MIN_INITIALS_PER_1000 = 10.0  # author initials per 1000 characters
REF_MAX_STOPWORD_FRAC = 0.22  # function words among all words, whole chunk
# Every window of about this many characters must itself look like references, so
# a chunk that mixes body text, equations or acknowledgements with the start or
# end of a reference list is kept.
REF_WINDOW_CHARS = 350
REF_WINDOW_MIN_YEARS = 1
REF_WINDOW_MIN_INITIALS = 2
REF_WINDOW_MAX_STOPWORD_FRAC = 0.30


def _stopword_fraction(text: str) -> float:
    """Return the share of function words among the alphabetic words of ``text``."""
    words = _WORD_RE.findall(text)
    return sum(word.lower() in _STOPWORDS for word in words) / max(len(words), 1)


def is_reference_list(text: str) -> bool:
    """Tell whether a prose chunk is nothing but bibliography entries.

    A reference list is dense in publication years and author initials and poor
    in function words. The whole chunk must pass, and so must every window of
    about ``REF_WINDOW_CHARS`` characters, so a chunk straddling the boundary
    between the paper and its reference list is not flagged.

    Args:
        text: Chunk text.

    Returns:
        True if the chunk should be treated as a reference list.
    """
    per_1000 = 1000 / max(len(text), 1)
    if (
        len(_YEAR_RE.findall(text)) * per_1000 < REF_MIN_YEARS_PER_1000
        or len(_INITIAL_RE.findall(text)) * per_1000 < REF_MIN_INITIALS_PER_1000
        or _stopword_fraction(text) >= REF_MAX_STOPWORD_FRAC
    ):
        return False
    n_windows = max(1, round(len(text) / REF_WINDOW_CHARS))
    step = len(text) / n_windows
    for k in range(n_windows):
        window = text[int(k * step) : int((k + 1) * step)]
        if (
            len(_YEAR_RE.findall(window)) < REF_WINDOW_MIN_YEARS
            or len(_INITIAL_RE.findall(window)) < REF_WINDOW_MIN_INITIALS
            or _stopword_fraction(window) >= REF_WINDOW_MAX_STOPWORD_FRAC
        ):
            return False
    return True


def embedding_text(title: str, text: str) -> str:
    """Return the string to embed for a chunk: its text, optionally title-prefixed.

    With ``EMBED_TITLE_PREFIX`` the paper title (cut to ``TITLE_PREFIX_MAX_CHARS``)
    is put in front of the chunk. The result is at most
    ``MAX_EMBED_CHARS + TITLE_PREFIX_MAX_CHARS + 2`` characters for a
    size-guarded chunk.

    Args:
        title: The paper's title; empty means no prefix.
        text: Chunk text.

    Returns:
        The embedding input.
    """
    if not EMBED_TITLE_PREFIX or not title:
        return text
    return f"{title[:TITLE_PREFIX_MAX_CHARS]}\n\n{text}"


def _hard_split(text: str, limit: int) -> list[str]:
    """Split text into pieces no longer than ``limit`` characters.

    Prefers sentence boundaries, falling back to a hard character cut for any
    single sentence that alone exceeds the limit, so no piece can blow past the
    embedding runner's batch limit.

    Args:
        text: Text to split.
        limit: Maximum characters per piece.

    Returns:
        Non-empty pieces, each at most ``limit`` characters.
    """
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []
    pieces: list[str] = []
    buffer = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        while len(sentence) > limit:  # a single over-long sentence: hard-cut it
            if buffer:
                pieces.append(buffer.strip())
                buffer = ""
            pieces.append(sentence[:limit].strip())
            sentence = sentence[limit:]
        if buffer and len(buffer) + len(sentence) + 1 > limit:
            pieces.append(buffer.strip())
            buffer = sentence
        else:
            buffer = f"{buffer} {sentence}".strip()
    if buffer.strip():
        pieces.append(buffer.strip())
    return [p for p in pieces if p]


def chunk_page(text: str) -> list[str]:
    """Split a page's text into overlapping, paragraph-aware chunks.

    .. deprecated::
        DEAD CODE -- this function is not called anywhere in the pipeline and is
        slated for removal. Ingestion chunks across page breaks via
        :func:`chunk_document`, not page-by-page; this single-page variant is
        retained only for one-off scripting and emits a ``DeprecationWarning``
        when called.

    Paragraphs longer than ``CHUNK_CHARS`` are hard-split first, so a single
    giant block -- common in dense, multi-column, equation-heavy PDFs where
    PyMuPDF finds no paragraph breaks -- can't become one oversized chunk that
    crashes the embedding runner. Pages whose paragraphs are all within the cap
    chunk identically to before.

    Args:
        text: Raw page text.

    Returns:
        Chunk strings, each at least ``MIN_CHUNK_CHARS`` long.
    """
    warnings.warn(
        "chunk_page() is deprecated and unused; it will be removed in a future "
        "version. Ingestion uses chunk_document() (cross-page packing) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]
    bounded: list[str] = []
    for para in paragraphs:
        bounded.extend(_hard_split(para, CHUNK_CHARS) if len(para) > CHUNK_CHARS else [para])
    paragraphs = bounded

    chunks: list[str] = []
    buffer = ""
    for para in paragraphs:
        if buffer and len(buffer) + len(para) + 1 > CHUNK_CHARS:
            chunks.append(buffer.strip())
            buffer = buffer[-CHUNK_OVERLAP:] + " " + para
        else:
            buffer = f"{buffer} {para}".strip()
    if buffer.strip():
        chunks.append(buffer.strip())
    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


def chunk_document(pages: list[tuple[int, str]]) -> list[tuple[int, int, str]]:
    """Chunk a whole document so one idea can straddle a page break.

    Each page's text is split on blank lines into paragraphs, each tagged with
    its source page, and the tagged paragraphs are concatenated into a single
    document-order stream. Packing then runs over that stream, so a paragraph
    continued across a page boundary lands in the same chunk as its
    continuation instead of being cut at the page edge. Oversized paragraphs are
    hard-split first via :func:`_hard_split`, exactly as in :func:`chunk_page`,
    and packing uses the same budget/overlap rules (``CHUNK_CHARS``,
    ``CHUNK_OVERLAP``, ``MIN_CHUNK_CHARS``).

    Each chunk is tagged with the ``(min_page, max_page)`` of the paragraphs it
    contains. The overlap tail carried into a new chunk is attributed to the new
    paragraph's page; this minor mis-attribution of the carried tail is
    acceptable.

    Args:
        pages: ``(page_number, page_text)`` pairs in document order.

    Returns:
        ``(start_page, end_page, text)`` chunks, each at least ``MIN_CHUNK_CHARS``
        characters long.
    """
    # Document-order paragraph stream, each paragraph tagged with its page.
    tagged: list[tuple[int, str]] = []
    for page_no, text in pages:
        for para in (p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()):
            pieces = _hard_split(para, CHUNK_CHARS) if len(para) > CHUNK_CHARS else [para]
            tagged.extend((page_no, piece) for piece in pieces)

    chunks: list[tuple[int, int, str]] = []
    buffer = ""
    buffer_pages: set[int] = set()
    for page_no, para in tagged:
        if buffer and len(buffer) + len(para) + 1 > CHUNK_CHARS:
            chunks.append((min(buffer_pages), max(buffer_pages), buffer.strip()))
            buffer = buffer[-CHUNK_OVERLAP:] + " " + para
            buffer_pages = {page_no}  # carried tail attributed to the new para's page
        else:
            buffer = f"{buffer} {para}".strip()
            buffer_pages.add(page_no)
    if buffer.strip():
        chunks.append((min(buffer_pages), max(buffer_pages), buffer.strip()))
    return [(s, e, c) for s, e, c in chunks if len(c) >= MIN_CHUNK_CHARS]


def split_oversized_records(records: list[dict]) -> list[dict]:
    """Hard-split any record whose text exceeds ``MAX_EMBED_CHARS``.

    Final safety net before embedding: after chunk_page and table handling this
    should rarely fire, but it guarantees no single input can crash the runner.
    Split sub-records get a deterministic ``#n`` id suffix so re-ingest stays
    idempotent.

    Args:
        records: Chunk record dicts (each with ``id`` and ``text``).

    Returns:
        Records with any oversized ones replaced by suffixed sub-records.
    """
    out: list[dict] = []
    for record in records:
        if len(record["text"]) <= MAX_EMBED_CHARS:
            out.append(record)
            continue
        for sidx, piece in enumerate(_hard_split(record["text"], CHUNK_CHARS)):
            sub = dict(record)
            sub["id"] = f"{record['id']}#{sidx}"
            sub["text"] = piece
            out.append(sub)
    return out
