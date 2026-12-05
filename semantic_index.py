from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from config import (
    DATA_DIR,
    EMBEDDING_API_KEY,
    EMBEDDING_BASE_URL,
    EMBEDDING_MODEL,
    VECTOR_INDEX_PATH,
)
from notes_reader import Note

logger = logging.getLogger("apple-notes-agent.semantic")

_index_lock = threading.Lock()
_emb_client: OpenAI | None = None


@dataclass
class NoteChunk:
    chunk_id: str
    note_id: str
    title: str
    folder: str
    created_date: str
    modified_date: str
    text: str
    content_hash: str
    has_highlight: bool = False
    has_bold: bool = False
    highlight_texts: tuple[str, ...] = ()
    bold_texts: tuple[str, ...] = ()


@dataclass
class RelatedMatch:
    note: Note
    chunk: NoteChunk
    score: float


# ---------------------------------------------------------------------------
# Paragraph / Semantic Chunking (built for long living notes)
# ---------------------------------------------------------------------------

def _hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _split_long_paragraph(para: str, max_chars: int = 420) -> list[str]:
    if len(para) <= max_chars:
        return [para]
    # Split on Chinese/English sentence boundaries first
    sentences = re.split(r"(?<=[。！？!?；;\n])", para)
    pieces: list[str] = []
    buf = ""
    for s in sentences:
        if not s:
            continue
        if len(buf) + len(s) <= max_chars:
            buf += s
        else:
            if buf.strip():
                pieces.append(buf.strip())
            if len(s) > max_chars:
                for i in range(0, len(s), max_chars):
                    part = s[i : i + max_chars].strip()
                    if part:
                        pieces.append(part)
                buf = ""
            else:
                buf = s
    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def chunk_note(note: Note, target_chars: int = 360, max_chars: int = 480) -> list[NoteChunk]:
    """
    Slice a note into coherent semantic chunks while preserving note title/folder/date
    and annotating which chunks contain user highlights or bold emphasis.
    """
    body = note.body.strip()
    if not body:
        return []

    raw_paras = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    if not raw_paras:
        raw_paras = [body]

    # Merge short consecutive paragraphs into ~target_chars chunks; split overly long paragraphs
    segments: list[str] = []
    buf = ""
    for para in raw_paras:
        if len(para) > max_chars:
            if buf:
                segments.append(buf.strip())
                buf = ""
            segments.extend(_split_long_paragraph(para, max_chars=max_chars))
            continue

        if not buf:
            buf = para
        elif len(buf) + len(para) + 2 <= target_chars:
            buf = f"{buf}\n\n{para}"
        else:
            segments.append(buf.strip())
            buf = para

    if buf.strip():
        segments.append(buf.strip())

    # If a very short trailing segment exists, merge it with the previous segment
    if len(segments) >= 2 and len(segments[-1]) < 40 and len(segments[-2]) + len(segments[-1]) <= max_chars + 80:
        segments[-2] = f"{segments[-2]}\n\n{segments[-1]}"
        segments.pop()

    hl_list = [h.get("text", "").strip() for h in note.highlights if h.get("text", "").strip()]
    bold_list = [b.strip() for b in note.bolds if b.strip()]

    chunks: list[NoteChunk] = []
    for idx, seg in enumerate(segments):
        matched_hl = tuple(h for h in hl_list if h in seg or seg in h)
        matched_bold = tuple(b for b in bold_list if b in seg or seg in b)
        embed_input = f"{note.title}\n{seg}"
        chunks.append(
            NoteChunk(
                chunk_id=f"{note.id}#c{idx}",
                note_id=note.id,
                title=note.title,
                folder=note.folder,
                created_date=note.created_date,
                modified_date=note.modified_date,
                text=seg,
                content_hash=_hash_text(embed_input),
                has_highlight=bool(matched_hl),
                has_bold=bool(matched_bold),
                highlight_texts=matched_hl,
                bold_texts=matched_bold,
            )
        )
    return chunks


def build_all_chunks(notes: list[Note]) -> list[NoteChunk]:
    out: list[NoteChunk] = []
    for n in notes:
        out.extend(chunk_note(n))
    return out


# ---------------------------------------------------------------------------
# Embedding API Client & Incremental Local Cache (Option A)
# ---------------------------------------------------------------------------

def embedding_enabled() -> bool:
    return bool(EMBEDDING_API_KEY and EMBEDDING_MODEL)


def _get_emb_client() -> OpenAI:
    global _emb_client
    if _emb_client is None:
        _emb_client = OpenAI(api_key=EMBEDDING_API_KEY, base_url=EMBEDDING_BASE_URL)
    return _emb_client


def _load_vector_cache(path: Path = VECTOR_INDEX_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"model": EMBEDDING_MODEL, "vectors": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("model") == EMBEDDING_MODEL:
            data.setdefault("vectors", {})
            return data
    except Exception:
        pass
    return {"model": EMBEDDING_MODEL, "vectors": {}}


def _save_vector_cache(data: dict[str, Any], path: Path = VECTOR_INDEX_PATH) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _embed_texts(texts: list[str], batch_size: int = 24) -> list[list[float]]:
    client = _get_emb_client()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = [t[:2000] for t in texts[i : i + batch_size]]
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        # Preserve input index order
        ordered = sorted(resp.data, key=lambda d: d.index)
        for item in ordered:
            vec = np.asarray(item.embedding, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            vectors.append([round(float(x), 5) for x in vec.tolist()])
    return vectors


def sync_semantic_index(
    notes: list[Note],
    index_path: Path = VECTOR_INDEX_PATH,
) -> dict[str, Any]:
    """
    Incrementally compute and cache embeddings for all note chunks.
    Only embeds brand-new or modified chunks; prunes obsolete chunk hashes.
    """
    chunks = build_all_chunks(notes)
    if not embedding_enabled():
        return {
            "engine": "bm25_fallback",
            "total_chunks": len(chunks),
            "embedded_new": 0,
            "cached": 0,
        }

    with _index_lock:
        cache = _load_vector_cache(index_path)
        vectors: dict[str, list[float]] = cache.get("vectors", {})

        needed_hashes: dict[str, str] = {}
        active_hashes: set[str] = set()
        for ch in chunks:
            active_hashes.add(ch.content_hash)
            if ch.content_hash not in vectors:
                needed_hashes[ch.content_hash] = f"{ch.title}\n{ch.text}"

        embedded_new = 0
        if needed_hashes:
            keys = list(needed_hashes.keys())
            texts = [needed_hashes[k] for k in keys]
            try:
                new_vecs = _embed_texts(texts)
                for k, v in zip(keys, new_vecs):
                    vectors[k] = v
                embedded_new = len(new_vecs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Embedding API failed, will fall back to local BM25: %s", exc)
                return {
                    "engine": "bm25_fallback",
                    "total_chunks": len(chunks),
                    "embedded_new": 0,
                    "cached": len(vectors),
                    "error": str(exc),
                }

        # Prune stale chunk vectors so index stays compact
        pruned = {k: v for k, v in vectors.items() if k in active_hashes}
        if embedded_new > 0 or len(pruned) != len(vectors):
            cache["model"] = EMBEDDING_MODEL
            cache["vectors"] = pruned
            _save_vector_cache(cache, index_path)

        return {
            "engine": "embedding",
            "model": EMBEDDING_MODEL,
            "total_chunks": len(chunks),
            "embedded_new": embedded_new,
            "cached": len(pruned),
        }


# ---------------------------------------------------------------------------
# Local BM25 / Bigram Fallback (Zero-Dependency Semantic-Lite Retrieval)
# ---------------------------------------------------------------------------

def _tokenize_for_bm25(text: str) -> list[str]:
    text = text.lower()
    tokens: list[str] = []
    for w in re.findall(r"[a-z0-9_+#.-]{2,}", text):
        tokens.append(w)
    for chunk in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(chunk) == 1:
            tokens.append(chunk)
        else:
            for i in range(len(chunk) - 1):
                tokens.append(chunk[i : i + 2])
            for i in range(len(chunk) - 2):
                tokens.append(chunk[i : i + 3])
    return tokens


def _bm25_rank(
    query_text: str,
    chunks: list[NoteChunk],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[float, NoteChunk]]:
    q_tokens = _tokenize_for_bm25(query_text)
    if not q_tokens or not chunks:
        return []

    q_counts = Counter(q_tokens)
    doc_tokens = [_tokenize_for_bm25(f"{c.title} {c.text}") for c in chunks]
    doc_lens = [len(t) for t in doc_tokens]
    avgdl = sum(doc_lens) / max(len(doc_lens), 1)
    n_docs = len(chunks)

    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for term in set(toks):
            df[term] += 1

    scored: list[tuple[float, NoteChunk]] = []
    for idx, ch in enumerate(chunks):
        toks = doc_tokens[idx]
        if not toks:
            continue
        tf_map = Counter(toks)
        dl = doc_lens[idx]
        score = 0.0
        for term, q_weight in q_counts.items():
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
            score += min(q_weight, 3) * idf * (tf * (k1 + 1.0)) / max(denom, 1e-6)
        if score > 0:
            # Slight bonus when target chunk has highlights or bolds
            if ch.has_highlight:
                score *= 1.08
            elif ch.has_bold:
                score *= 1.04
            scored.append((score, ch))

    scored.sort(key=lambda x: x[0], reverse=True)
    # Normalize BM25 scores into [0, 1] relative to top hit for cleaner display
    if scored:
        top_s = scored[0][0]
        if top_s > 0:
            scored = [(round(min(s / top_s, 1.0), 3), ch) for s, ch in scored]
    return scored


# ---------------------------------------------------------------------------
# Public Related-Notes & Semantic Search API
# ---------------------------------------------------------------------------

def _dedupe_by_note(
    scored_chunks: list[tuple[float, NoteChunk]],
    note_map: dict[str, Note],
    top_k: int,
    exclude_note_id: str | None = None,
    min_score: float = 0.0,
) -> list[RelatedMatch]:
    results: list[RelatedMatch] = []
    seen_notes: set[str] = set()
    for score, ch in scored_chunks:
        if exclude_note_id and ch.note_id == exclude_note_id:
            continue
        if ch.note_id in seen_notes or score < min_score:
            continue
        note = note_map.get(ch.note_id)
        if not note:
            continue
        seen_notes.add(ch.note_id)
        results.append(RelatedMatch(note=note, chunk=ch, score=float(score)))
        if len(results) >= top_k:
            break
    return results


def search_semantic_chunks(
    query: str,
    notes: list[Note],
    top_k: int = 5,
    exclude_note_id: str | None = None,
    index_path: Path = VECTOR_INDEX_PATH,
) -> tuple[list[RelatedMatch], str]:
    """
    Search notes semantically by chunk.
    Uses configured OpenAI-compatible Embedding API with local vector cache;
    automatically falls back to local BM25 when EMBEDDING_API_KEY is unset or unreachable.
    """
    if not query.strip() or not notes:
        return [], "empty"

    note_map = {n.id: n for n in notes}
    chunks = build_all_chunks(notes)
    if not chunks:
        return [], "empty"

    if embedding_enabled():
        sync_res = sync_semantic_index(notes, index_path=index_path)
        if sync_res.get("engine") == "embedding":
            try:
                q_vec_list = _embed_texts([query])
                q_vec = np.asarray(q_vec_list[0], dtype=np.float32)
                cache = _load_vector_cache(index_path)
                vec_map: dict[str, list[float]] = cache.get("vectors", {})

                valid_chunks: list[NoteChunk] = []
                mat_rows: list[list[float]] = []
                for ch in chunks:
                    vec = vec_map.get(ch.content_hash)
                    if vec and len(vec) == len(q_vec):
                        valid_chunks.append(ch)
                        mat_rows.append(vec)

                if mat_rows:
                    mat = np.asarray(mat_rows, dtype=np.float32)
                    sims = mat @ q_vec
                    scored = [
                        (round(float(sims[i]), 4), valid_chunks[i])
                        for i in range(len(valid_chunks))
                    ]
                    scored.sort(key=lambda x: x[0], reverse=True)
                    matches = _dedupe_by_note(
                        scored,
                        note_map,
                        top_k=top_k,
                        exclude_note_id=exclude_note_id,
                        min_score=0.25,
                    )
                    return matches, "embedding"
            except Exception as exc:  # noqa: BLE001
                logger.warning("Embedding query failed, falling back to BM25: %s", exc)

    bm25_pool = [c for c in chunks if not exclude_note_id or c.note_id != exclude_note_id]
    bm25_scored = _bm25_rank(query, bm25_pool)
    matches = _dedupe_by_note(
        bm25_scored,
        note_map,
        top_k=top_k,
        exclude_note_id=exclude_note_id,
        min_score=0.10,
    )
    return matches, "bm25_fallback"


def find_related_for_note(
    target_note: Note,
    notes: list[Note],
    focus_text: str = "",
    top_k: int = 3,
    index_path: Path = VECTOR_INDEX_PATH,
) -> tuple[list[RelatedMatch], str]:
    """Find top_k cross-time related notes for a given note (or a specific recalled chunk)."""
    if focus_text.strip():
        query = f"{target_note.title}\n{focus_text.strip()}"
    else:
        hl_part = " ".join(h.get("text", "") for h in target_note.highlights[:5])
        bold_part = " ".join(target_note.bolds[:5])
        query = f"{target_note.title}\n{hl_part}\n{bold_part}\n{target_note.body[:800]}".strip()

    return search_semantic_chunks(
        query=query,
        notes=notes,
        top_k=top_k,
        exclude_note_id=target_note.id,
        index_path=index_path,
    )
