"""Core of the shuffle experiments.

A playlist is reduced to its artist labels. Every algorithm returns an artist word: the sequence of
artist labels in play order. Songs by the same artist are exchangeable for every method here, so
uniformity over song orders is the same as uniformity over artist words plus a uniform order within
each artist.
"""
import random
from fractions import Fraction
from math import comb, factorial, exp
from functools import lru_cache


# ---------- exact counting ----------

@lru_cache(maxsize=2048)
def _poly_for_counts(counts):
    """counts: sorted tuple of artist multiplicities >= 2.
    Returns {K: coefficient} for prod_a sum_k (-1)^(n_a-k) C(n_a-1,k-1) x^k / k!."""
    poly = {0: Fraction(1)}
    for n in counts:
        term = {k: Fraction((-1) ** (n - k) * comb(n - 1, k - 1), factorial(k)) for k in range(1, n + 1)}
        new = {}
        for K, c in poly.items():
            for k, t in term.items():
                new[K + k] = new.get(K + k, 0) + c * t
        poly = new
    return poly


def no_repeat_words(counts):
    """Number of words with letter multiplicities `counts` and no two equal adjacent letters.
    Inclusion-exclusion over runs: glue each artist's songs into k_a blocks, alternate signs."""
    big = tuple(sorted(n for n in counts if n >= 2))
    s = sum(1 for n in counts if n == 1)
    total = Fraction(0)
    for K, c in _poly_for_counts(big).items():
        total += c * factorial(K + s)
    assert total.denominator == 1
    return int(total)


def p_no_repeat(counts):
    """Exact probability that a uniformly random order has no two adjacent songs by one artist."""
    N = sum(counts)
    words = no_repeat_words(counts)
    multinom = factorial(N)
    for n in counts:
        multinom //= factorial(n)
    return Fraction(words, multinom)


def poisson_lambda(counts):
    """Expected number of adjacent same-artist pairs under a uniform shuffle."""
    N = sum(counts)
    return sum(n * (n - 1) for n in counts) / N


def feasible(counts):
    N = sum(counts)
    return max(counts) <= (N + 1) // 2


# ---------- helpers ----------

def labels_from_counts(counts):
    lab = []
    for a, n in enumerate(counts):
        lab += [a] * n
    return lab


def bad_pairs(w):
    return [i for i in range(len(w) - 1) if w[i] == w[i + 1]]


def has_repeat(w):
    for i in range(len(w) - 1):
        if w[i] == w[i + 1]:
            return True
    return False


# ---------- algorithms ----------

def fisher_yates(lab, rng=random):
    w = list(lab)
    rng.shuffle(w)
    return w


def rejection(lab, rng=random, cap=10 ** 6):
    """Reshuffle until no repeat. Exactly uniform over repeat-free words. Returns (word, tries)."""
    w = list(lab)
    for t in range(1, cap + 1):
        rng.shuffle(w)
        if not has_repeat(w):
            return w, t
    return None, cap


def spotify_2014(lab, rng=random, jitter=0.1):
    """Spread each artist's songs at even gaps 1/n with a random offset in [0, 1/n) and a random
    jitter of up to +-jitter of the gap, then sort by position (Polacek 2014, as described in the
    pilot; check the constants against the original post)."""
    by_artist = {}
    for a in lab:
        by_artist[a] = by_artist.get(a, 0) + 1
    keyed = []
    for a, n in by_artist.items():
        gap = 1.0 / n
        off = rng.random() * gap
        for i in range(n):
            keyed.append((off + i * gap + rng.uniform(-jitter * gap, jitter * gap), a))
    keyed.sort()
    return [a for _, a in keyed]


def local_fix(lab, rng=random, cap=10 ** 6):
    """Simple repair: pick a random bad pair, pick one of its two songs, swap it with a uniformly
    random position (possibly itself). Returns (word, swaps)."""
    w = fisher_yates(lab, rng)
    N = len(w)
    for step in range(cap):
        bp = bad_pairs(w)
        if not bp:
            return w, step
        i = rng.choice(bp) + rng.randrange(2)
        j = rng.randrange(N)
        w[i], w[j] = w[j], w[i]
    return None, cap


def hs_swap(lab, rng=random, choose="random", cap=10 ** 6):
    """Harris-Srinivasan Swapping Algorithm (Theory of Computing 13(17), 2017, Section 2).
    Bad event B_i: positions i and i+1 hold songs by the same artist. Resampling B_i runs
    Swap(pi; i, i+1): swap position i with a uniform position of [N], then position i+1 with a
    uniform position of [N] minus {i}. `choose` picks which true bad event to resample."""
    w = fisher_yates(lab, rng)
    N = len(w)
    for step in range(cap):
        bp = bad_pairs(w)
        if not bp:
            return w, step
        i = rng.choice(bp) if choose == "random" else bp[0]
        j = rng.randrange(N)
        w[i], w[j] = w[j], w[i]
        k = rng.randrange(N - 1)
        if k >= i:
            k += 1          # uniform over [N] minus {i}
        w[i + 1], w[k] = w[k], w[i + 1]
    return None, cap


def metropolis(lab, steps, rng=random, start=None):
    """Swap chain on repeat-free words: propose swapping two uniformly random positions, accept if
    the result has no repeat. The proposal is symmetric, so the uniform distribution on repeat-free
    words is stationary."""
    w = list(start) if start is not None else hs_swap(lab, rng)[0]
    N = len(w)
    for _ in range(steps):
        i = rng.randrange(N)
        j = rng.randrange(N - 1)
        if j >= i:
            j += 1
        if w[i] == w[j]:
            continue
        w[i], w[j] = w[j], w[i]
        ok = True
        for p in (i - 1, i, j - 1, j):
            if 0 <= p < N - 1 and w[p] == w[p + 1]:
                ok = False
                break
        if not ok:
            w[i], w[j] = w[j], w[i]
    return w
