"""
tests/test_scoped_retrieval.py

Unit tests for the scoped-retrieval feature:
  1. Metadata written by the indexer contains a valid 'chapter' field.
  2. filter_retrieved_chunks keeps only chunks from allowed chapters.
  3. With no scope restriction the function is unchanged.
  4. Partial-match fallback: fewer chunks pass the filter than top_k requested.
"""

import pathlib
import pickle
import argparse
import warnings

import pytest

# Suppress SWIG/FAISS DeprecationWarnings at import time — these come from
# faiss-cpu's C++ bindings (SwigPyPacked, SwigPyObject, swigvarlink) and
# are not actionable. Must be set before the import that loads faiss.
warnings.filterwarnings("ignore", message=".*SwigPy.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*swigvarlink.*", category=DeprecationWarning)

from src.config import RAGConfig
from src.retriever import filter_retrieved_chunks
from src.main import parse_scope_command


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_cfg(top_k: int = 3, **kwargs) -> RAGConfig:
    return RAGConfig(
        top_k=top_k,
        num_candidates=max(top_k + 10, 20),
        ensemble_method="linear",
        ranker_weights={"faiss": 1.0, "bm25": 0.0},
        rerank_mode="none",
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Test 1: index artifact has 'chapter' in every metadata entry
# ---------------------------------------------------------------------------

META_PATH = pathlib.Path("index/sections/textbook_index_meta.pkl")


@pytest.mark.skipif(
    not META_PATH.exists(),
    reason="Index artifacts not present — run 'python -m src.main index' first",
)
def test_meta_has_chapter_field(verbose_scoped_retrieval):
    """Every chunk metadata entry must carry a non-negative integer 'chapter'."""
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)

    assert len(meta) > 0, "Metadata list is empty"
    for i, entry in enumerate(meta):
        assert "chapter" in entry, f"Entry {i} missing 'chapter' key: {entry}"
        assert isinstance(entry["chapter"], int), (
            f"Entry {i} 'chapter' is not int: {entry['chapter']!r}"
        )
        assert entry["chapter"] >= 0, (
            f"Entry {i} 'chapter' is negative: {entry['chapter']}"
        )

    if verbose_scoped_retrieval:
        from collections import Counter
        chapter_counts = Counter(entry["chapter"] for entry in meta)
        print(f"\n{'Chapter':>10}  {'Chunks':>8}")
        print("-" * 22)
        for ch in sorted(chapter_counts):
            print(f"{ch:>10}  {chapter_counts[ch]:>8}")
        print("-" * 22)
        print(f"{'Total':>10}  {len(meta):>8}")

        print("\nSample metadata entry (index 0):")
        for key, val in meta[0].items():
            print(f"  {key}: {val}")


# ---------------------------------------------------------------------------
# Test 2: filter_retrieved_chunks returns only allowed chapters
# ---------------------------------------------------------------------------

def test_chapter_filter_correctness(verbose_scoped_retrieval):
    """Only chunks from allowed_chapters should be returned."""
    allowed_chapters = {2}
    # chunks 0, 2, 4 → chapter 1;  chunks 1, 3 → chapter 2
    meta = [
        {"chapter": 1},
        {"chapter": 2},
        {"chapter": 1},
        {"chapter": 2},
        {"chapter": 1},
    ]
    chunks = ["c0", "c1", "c2", "c3", "c4"]
    ordered = [0, 1, 2, 3, 4]  # ranked in this order

    cfg = _make_cfg(top_k=2)
    result = filter_retrieved_chunks(
        cfg, chunks, ordered, meta=meta, allowed_chapters=allowed_chapters
    )

    assert result == [1, 3], f"Expected [1, 3], got {result}"
    assert all(meta[i]["chapter"] == 2 for i in result)

    if verbose_scoped_retrieval:
        kept = set(result)
        print(f"\nAllowed chapters: {allowed_chapters}")
        print(f"\n{'':>4}  {'idx':>5}  {'chunk':>6}  {'chapter':>8}  {'status'}")
        print("-" * 38)
        for i in ordered:
            status = "kept" if i in kept else "dropped"
            print(f"{'':>4}  {i:>5}  {chunks[i]:>6}  {meta[i]['chapter']:>8}  {status}")


# ---------------------------------------------------------------------------
# Test 3: no scope restriction → identical to original slice behaviour
# ---------------------------------------------------------------------------

def test_no_scope_unchanged():
    """allowed_chapters=None must reproduce the original ordered[:top_k] slice."""
    meta = [{"chapter": i % 3 + 1} for i in range(10)]
    chunks = [f"chunk{i}" for i in range(10)]
    ordered = list(range(10))

    cfg = _make_cfg(top_k=4)

    scoped = filter_retrieved_chunks(
        cfg, chunks, ordered, meta=meta, allowed_chapters=None
    )
    unscoped = ordered[: cfg.top_k]

    assert scoped == unscoped, f"Expected {unscoped}, got {scoped}"


# ---------------------------------------------------------------------------
# Test 4: fewer matches than top_k → return what we have, no error
# ---------------------------------------------------------------------------

def test_partial_match_fallback():
    """
    When fewer chunks match the scope than top_k, return the subset
    without raising an error or returning an empty list.
    """
    # Only chunks 1 and 3 belong to chapter 99 (which doesn't really exist)
    meta = [
        {"chapter": 1},
        {"chapter": 99},
        {"chapter": 1},
        {"chapter": 99},
        {"chapter": 1},
    ]
    chunks = [f"c{i}" for i in range(5)]
    ordered = [0, 1, 2, 3, 4]

    cfg = _make_cfg(top_k=5)  # ask for 5 but only 2 match
    result = filter_retrieved_chunks(
        cfg, chunks, ordered, meta=meta, allowed_chapters={99}
    )

    assert result == [1, 3], f"Expected [1, 3], got {result}"
    assert len(result) == 2  # fewer than top_k — no crash


# ---------------------------------------------------------------------------
# Tests 5-9: parse_scope_command mid-session scope changes
# ---------------------------------------------------------------------------

def test_scope_command_sets_chapters():
    """'scope 1,3,5' sets allowed_chapters and returns True."""
    cfg = _make_cfg()
    assert parse_scope_command("scope 1,3,5", cfg) is True
    assert cfg.allowed_chapters == {1, 3, 5}


def test_scope_command_off_clears_chapters():
    """'scope off' sets allowed_chapters to None and returns True."""
    cfg = _make_cfg()
    cfg.allowed_chapters = {18}
    assert parse_scope_command("scope off", cfg) is True
    assert cfg.allowed_chapters is None


def test_scope_command_query_returns_current(capsys):
    """'scope?' prints current scope and returns True without changing it."""
    cfg = _make_cfg()
    cfg.allowed_chapters = {7}
    assert parse_scope_command("scope?", cfg) is True
    assert cfg.allowed_chapters == {7}  # unchanged
    out = capsys.readouterr().out
    assert "7" in out


def test_scope_command_slash_prefix():
    """Leading '/' is accepted: '/scope 18' works like 'scope 18'."""
    cfg = _make_cfg()
    assert parse_scope_command("/scope 18", cfg) is True
    assert cfg.allowed_chapters == {18}


def test_scope_command_normal_query_ignored():
    """A normal question is not treated as a scope command."""
    cfg = _make_cfg()
    cfg.allowed_chapters = {5}
    assert parse_scope_command("What is two-phase locking?", cfg) is False
    assert cfg.allowed_chapters == {5}  # unchanged
