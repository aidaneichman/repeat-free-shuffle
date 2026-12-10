"""Checks for the insertion sampler: counts, uniformity, p_first, speed."""
import os, sys, random, time, itertools
from collections import Counter
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact import count, sample_word, tables, p_first, exact_shuffle
from shuf import no_repeat_words, has_repeat, labels_from_counts


def brute(c):
    return [w for w in set(itertools.permutations(labels_from_counts(c))) if not has_repeat(w)]


# 1. counts equal inclusion-exclusion on every partition with N <= 14
def partitions(n, m=None):
    m = n if m is None else m
    if n == 0:
        yield ()
        return
    for k in range(min(n, m), 0, -1):
        for p in partitions(n - k, k):
            yield (k,) + p

npat = 0
for N in range(1, 15):
    for c in partitions(N):
        assert count(c) == no_repeat_words(c), c
        npat += 1
print(f"insertion count = inclusion-exclusion on all {npat} partitions with N <= 14")

# 2. p_first against brute force
for c in [(3, 2, 1), (2, 2, 2), (4, 3, 1), (3, 3, 2, 1), (5, 3, 2)]:
    W = brute(c)
    for a in range(len(c)):
        assert p_first(c, a) == Fraction(sum(w[0] == a for w in W), len(W)), (c, a)
print("p_first matches brute force on 5 patterns, every artist")

# 3. uniformity: chi-square over all words
rng = random.Random(1)
for c, R in [((3, 2, 2, 1), 80000), ((4, 3, 2), 40000), ((3, 3, 1), 20000)]:
    D = tables(c)
    C = Counter(tuple(sample_word(c, rng, D)) for _ in range(R))
    W = brute(c)
    assert set(C) <= set(W)
    e = R / len(W)
    chi = sum((C.get(w, 0) - e) ** 2 / e for w in W)
    print(f"{c}: {len(W)} words, all hit={len(C)==len(W)}, chi2={chi:.0f} on {len(W)-1} df")

# 4. interface + speed
lab = labels_from_counts([40, 20, 15, 10, 8, 6, 5, 4, 3, 3, 2, 2] + [1] * 40)
t = time.time(); w = exact_shuffle(lab, rng); dt = time.time() - t
assert not has_repeat(w) and Counter(w) == Counter(lab)
print(f"N={len(lab)}: one exact shuffle in {dt*1000:.0f} ms (tables included)")
