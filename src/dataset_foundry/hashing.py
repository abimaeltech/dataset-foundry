"""Deterministic hashing primitives: exact hashes, MinHash, LSH, and SimHash."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import numpy as np

from dataset_foundry.textutil import char_ngrams, shingles, tokenize_words, word_ngrams

# Mersenne prime 2^61 - 1, used by classic MinHash implementations.
_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1
_SIMHASH_BITS = 64


def stable_hash64(data: bytes | str) -> int:
    """Return a stable 64-bit BLAKE2b digest as an integer."""
    payload = data.encode("utf-8") if isinstance(data, str) else data
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def stable_hash32(data: bytes | str) -> int:
    """Return a stable 32-bit hash used as MinHash input."""
    return stable_hash64(data) & _MAX_HASH


def exact_content_hash(text: str) -> str:
    """SHA-256 hex digest of casefolded, whitespace-collapsed text."""
    from dataset_foundry.textutil import normalize_text

    normalized = normalize_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class UnionFind:
    """Disjoint-set structure for clustering near-duplicate documents."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


class MinHasher:
    """MinHash signature generator with universal hash permutations.

    Each permutation is h_i(x) = (a_i * x + b_i) mod (2^61 - 1), truncated to 32 bits.
    Coefficients are drawn from a seeded NumPy Generator so signatures are reproducible.
    """

    def __init__(self, num_perm: int = 128, seed: int = 1) -> None:
        if num_perm <= 0:
            raise ValueError("num_perm must be positive")
        self.num_perm = num_perm
        self.seed = seed
        rng = np.random.Generator(np.random.PCG64(seed))
        # a in [1, prime), b in [0, prime)
        self.a = rng.integers(1, _MERSENNE_PRIME, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _MERSENNE_PRIME, size=num_perm, dtype=np.uint64)

    def signature_from_hashes(self, hashes: Sequence[int]) -> np.ndarray:
        """Compute a MinHash signature from 32-bit shingle hashes."""
        signature = np.full(self.num_perm, _MAX_HASH, dtype=np.uint64)
        if not hashes:
            return signature
        prime = _MERSENNE_PRIME
        max_hash = _MAX_HASH
        a_list = [int(x) for x in self.a]
        b_list = [int(x) for x in self.b]
        hash_list = [int(h) & max_hash for h in hashes]
        for i in range(self.num_perm):
            ai = a_list[i]
            bi = b_list[i]
            minimum = max_hash
            for hv in hash_list:
                permuted = ((ai * hv + bi) % prime) & max_hash
                if permuted < minimum:
                    minimum = permuted
            signature[i] = minimum
        return signature

    def signature(
        self,
        text: str,
        *,
        shingle_size: int = 3,
        shingle_mode: str = "word",
    ) -> np.ndarray:
        grams = shingles(text, shingle_size, mode=shingle_mode)
        hashes = [stable_hash32(gram) for gram in grams]
        return self.signature_from_hashes(hashes)


def minhash_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Estimate Jaccard similarity as the fraction of matching MinHash slots."""
    if sig_a.shape != sig_b.shape:
        raise ValueError("MinHash signatures must have the same length")
    if sig_a.size == 0:
        return 0.0
    return float(np.mean(sig_a == sig_b))


class LSHIndex:
    """Banded LSH index over MinHash signatures.

    A candidate pair shares at least one identical band of `rows` consecutive
    signature values. `num_perm` must equal `bands * rows`.
    """

    def __init__(self, num_perm: int, bands: int) -> None:
        if bands <= 0:
            raise ValueError("bands must be positive")
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self._buckets: list[dict[bytes, list[int]]] = [{} for _ in range(bands)]

    def _band_keys(self, signature: np.ndarray) -> list[bytes]:
        if signature.size != self.num_perm:
            raise ValueError("signature length does not match LSH configuration")
        keys: list[bytes] = []
        view = signature.astype(np.uint32, copy=False)
        for band in range(self.bands):
            start = band * self.rows
            chunk = view[start : start + self.rows]
            keys.append(chunk.tobytes())
        return keys

    def insert(self, doc_index: int, signature: np.ndarray) -> None:
        for band, key in enumerate(self._band_keys(signature)):
            self._buckets[band].setdefault(key, []).append(doc_index)

    def query(self, signature: np.ndarray) -> set[int]:
        candidates: set[int] = set()
        for band, key in enumerate(self._band_keys(signature)):
            hits = self._buckets[band].get(key)
            if hits:
                candidates.update(hits)
        return candidates


def _feature_hashes_for_simhash(
    text: str,
    *,
    ngram_size: int,
    mode: str,
) -> list[tuple[int, int]]:
    """Return (hash, weight) features for SimHash."""
    if mode == "word":
        tokens = tokenize_words(text)
        grams = word_ngrams(tokens, ngram_size)
        features: Iterable[str]
        if grams:
            features = (" ".join(gram) for gram in grams)
        elif tokens:
            features = tokens
        else:
            features = []
    elif mode == "char":
        features = char_ngrams(text, ngram_size, pad=False)
    else:
        raise ValueError(f"unknown SimHash feature mode: {mode}")

    weighted: dict[str, int] = {}
    for feature in features:
        weighted[feature] = weighted.get(feature, 0) + 1
    return [(stable_hash64(feature), weight) for feature, weight in weighted.items()]


def simhash(
    text: str,
    *,
    bits: int = _SIMHASH_BITS,
    ngram_size: int = 3,
    mode: str = "word",
) -> int:
    """Compute a SimHash fingerprint using signed bit voting.

    For each feature hash, bit i contributes +weight if set and -weight otherwise.
    The fingerprint bit is 1 when the accumulated vote is positive.
    """
    if bits <= 0 or bits > 64:
        raise ValueError("SimHash currently supports 1..64 bits")
    votes = [0] * bits
    features = _feature_hashes_for_simhash(text, ngram_size=ngram_size, mode=mode)
    if not features:
        return 0
    mask = (1 << bits) - 1
    for feature_hash, weight in features:
        value = feature_hash & mask
        for bit in range(bits):
            if (value >> bit) & 1:
                votes[bit] += weight
            else:
                votes[bit] -= weight
    fingerprint = 0
    for bit, vote in enumerate(votes):
        if vote > 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    """Hamming distance between two integer fingerprints."""
    return (a ^ b).bit_count()


class SimHashIndex:
    """Pigeonhole index for SimHash near-duplicate lookup.

    If two `bits`-bit fingerprints differ by at most `threshold` bits, they must
    agree exactly on at least one of `threshold + 1` bands.
    """

    def __init__(self, *, bits: int = 64, threshold: int = 3) -> None:
        if threshold < 0:
            raise ValueError("threshold must be non-negative")
        if bits <= 0 or bits > 64:
            raise ValueError("bits must be in 1..64")
        self.bits = bits
        self.threshold = threshold
        self.bands = threshold + 1
        self._band_widths = self._split_widths(bits, self.bands)
        self._buckets: list[dict[int, list[int]]] = [{} for _ in range(self.bands)]
        self.fingerprints: list[int] = []

    @staticmethod
    def _split_widths(bits: int, bands: int) -> list[int]:
        base = bits // bands
        remainder = bits % bands
        widths = [base + (1 if i < remainder else 0) for i in range(bands)]
        if any(width <= 0 for width in widths):
            raise ValueError("too many SimHash bands for the fingerprint width")
        return widths

    def _band_values(self, fingerprint: int) -> list[int]:
        values: list[int] = []
        shift = 0
        mask_fp = fingerprint & ((1 << self.bits) - 1)
        for width in self._band_widths:
            mask = (1 << width) - 1
            values.append((mask_fp >> shift) & mask)
            shift += width
        return values

    def insert(self, doc_index: int, fingerprint: int) -> None:
        while len(self.fingerprints) <= doc_index:
            self.fingerprints.append(0)
        self.fingerprints[doc_index] = fingerprint
        for band, value in enumerate(self._band_values(fingerprint)):
            self._buckets[band].setdefault(value, []).append(doc_index)

    def query(self, fingerprint: int) -> list[tuple[int, int]]:
        """Return (doc_index, hamming_distance) pairs within the threshold."""
        candidates: set[int] = set()
        for band, value in enumerate(self._band_values(fingerprint)):
            hits = self._buckets[band].get(value)
            if hits:
                candidates.update(hits)
        matches: list[tuple[int, int]] = []
        for index in candidates:
            distance = hamming_distance(fingerprint, self.fingerprints[index])
            if distance <= self.threshold:
                matches.append((index, distance))
        matches.sort(key=lambda item: (item[1], item[0]))
        return matches
