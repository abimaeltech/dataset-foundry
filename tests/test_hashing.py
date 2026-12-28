"""Unit tests for hashing, MinHash, LSH, and SimHash primitives."""

from __future__ import annotations

import numpy as np
import pytest

from dataset_foundry.hashing import (
    LSHIndex,
    MinHasher,
    SimHashIndex,
    exact_content_hash,
    hamming_distance,
    minhash_jaccard,
    simhash,
)
from dataset_foundry.textutil import jaccard, shingles


def test_exact_hash_normalizes_whitespace_and_case() -> None:
    left = exact_content_hash("Hello   WORLD")
    right = exact_content_hash("hello world")
    assert left == right
    assert left != exact_content_hash("hello worlds")


def test_minhash_estimates_jaccard_on_overlapping_texts() -> None:
    text_a = (
        "the quick brown fox jumps over the lazy dog and then runs across "
        "the green field toward the river bank"
    )
    text_b = (
        "the quick brown fox jumps over the lazy dog and then runs across "
        "the green field toward the river bank today"
    )
    text_c = (
        "quantum chromodynamics describes the strong interaction between "
        "quarks and gluons in modern particle physics experiments"
    )
    hasher = MinHasher(num_perm=128, seed=1)
    sig_a = hasher.signature(text_a, shingle_size=3)
    sig_b = hasher.signature(text_b, shingle_size=3)
    sig_c = hasher.signature(text_c, shingle_size=3)

    true_ab = jaccard(shingles(text_a, 3), shingles(text_b, 3))
    true_ac = jaccard(shingles(text_a, 3), shingles(text_c, 3))
    est_ab = minhash_jaccard(sig_a, sig_b)
    est_ac = minhash_jaccard(sig_a, sig_c)

    assert true_ab > 0.7
    assert true_ac < 0.1
    assert abs(est_ab - true_ab) < 0.15
    assert est_ab > est_ac
    assert est_ac < 0.2


def test_minhash_identical_signatures_for_identical_text() -> None:
    hasher = MinHasher(num_perm=64, seed=3)
    text = "reproducible signatures matter for deterministic curation pipelines"
    assert np.array_equal(hasher.signature(text), hasher.signature(text))


def test_lsh_retrieves_near_duplicate_candidates() -> None:
    hasher = MinHasher(num_perm=128, seed=1)
    index = LSHIndex(num_perm=128, bands=16)
    base = hasher.signature(
        "mission planners adjusted the orbital insertion burn after reviewing telemetry"
    )
    near = hasher.signature(
        "mission planners adjusted the orbital insertion burn after reviewing telemetry data"
    )
    far = hasher.signature(
        "farmers stored the harvest in shaded warehouses and measured moisture every morning"
    )
    index.insert(0, base)
    assert 0 in index.query(near)
    # Far documents may or may not collide; Jaccard verification happens later.
    _ = index.query(far)


def test_lsh_rejects_indivisible_band_config() -> None:
    with pytest.raises(ValueError):
        LSHIndex(num_perm=128, bands=15)


def test_simhash_near_texts_have_smaller_hamming_distance() -> None:
    base = (
        "the municipal library digitized handwritten letters and published a "
        "searchable catalog for local historians in the archive"
    )
    near = (
        "the municipal library digitized handwritten letters and published a "
        "searchable catalog for local historians in the archive today"
    )
    far = (
        "mission planners adjusted the orbital insertion burn after reviewing "
        "telemetry from the probe during the night shift"
    )
    fp_base = simhash(base)
    fp_near = simhash(near)
    fp_far = simhash(far)
    assert hamming_distance(fp_base, fp_base) == 0
    assert hamming_distance(fp_base, fp_near) < hamming_distance(fp_base, fp_far)


def test_simhash_index_finds_close_fingerprints() -> None:
    index = SimHashIndex(bits=64, threshold=3)
    base = simhash(
        "rangers mapped the forest canopy and marked trails that remained closed after the storm"
    )
    index.insert(0, base)
    close = base ^ 0b111  # flip 3 bits
    far = base ^ ((1 << 20) - 1)  # flip 20 bits
    close_hits = index.query(close)
    far_hits = index.query(far)
    assert any(idx == 0 and dist <= 3 for idx, dist in close_hits)
    assert far_hits == []


def test_empty_text_simhash_is_zero() -> None:
    assert simhash("") == 0
    assert simhash("   ") == 0
