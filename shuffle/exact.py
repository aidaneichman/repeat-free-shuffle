"""Exact uniform sampling of repeat-free playlists by insertion.

Idea: build the word one artist at a time. Track j, the number of adjacent same-artist pairs so far.
To add an artist with n songs, cut its songs into k nonempty blocks and drop the blocks into k distinct
gaps of the current word. A block dropped into the gap between two equal songs breaks that pair; say i
of the k blocks do that. Inside each block the n - k pairs are new repeats. The new count is
j - i + n - k. Counting the ways gives a table D[t][j]; the repeat-free words are D[A][0]. Sampling
walks the table backward to pick (k, i) for each artist, then builds the word forward.
All weights are nonnegative integers, so there is no cancellation (unlike inclusion-exclusion).
The count itself is classical."""
import random
from fractions import Fraction
from math import comb


def tables(counts):
    """D[t][j] = number of artist words on the first t artists with exactly j adjacent equal pairs."""
    D = [{0: 1}]
    L = 0
    for n in counts:
        cur, new, g = D[-1], {}, L + 1          # g gaps in a word of length L
        for j, v in cur.items():
            for k in range(1, n + 1):
                ck = comb(n - 1, k - 1)          # compositions of n into k blocks
                for i in range(0, min(j, k) + 1):
                    if k - i > g - j:
                        continue
                    jn = j - i + (n - k)
                    new[jn] = new.get(jn, 0) + v * ck * comb(j, i) * comb(g - j, k - i)
        D.append(new)
        L += n
    return D


def count(counts):
    return tables(counts)[-1].get(0, 0)


def _last_step_options(counts, D, t, jn):
    n, L = counts[t], sum(counts[:t])
    g, opts = L + 1, []
    for j, v in D[t].items():
        for k in range(1, n + 1):
            i = j - jn + (n - k)
            if i < 0 or i > min(j, k) or k - i > g - j:
                continue
            opts.append((v * comb(n - 1, k - 1) * comb(j, i) * comb(g - j, k - i), j, k, i, g))
    return opts


def sample_word(counts, rng=random, D=None):
    """Uniform repeat-free artist word with the given counts (artist a appears counts[a] times)."""
    if D is None:
        D = tables(counts)
    if D[-1].get(0, 0) == 0:
        raise ValueError("no repeat-free order exists for these counts")
    plan, jn = [], 0
    for t in range(len(counts) - 1, -1, -1):
        opts = _last_step_options(counts, D, t, jn)
        r = rng.randrange(sum(o[0] for o in opts))
        for w, j, k, i, g in opts:
            if r < w:
                break
            r -= w
        plan.append((k, i))
        jn = j
    plan.reverse()
    word = []
    for a, (n, (k, i)) in enumerate(zip(counts, plan)):
        g = len(word) + 1
        bad = [p for p in range(1, len(word)) if word[p - 1] == word[p]]
        badset = set(bad)
        good = [p for p in range(g) if p not in badset]
        gaps = sorted(rng.sample(bad, i) + rng.sample(good, k - i))
        cuts = sorted(rng.sample(range(1, n), k - 1))
        sizes = [b - a_ for a_, b in zip([0] + cuts, cuts + [n])]   # uniform composition of n into k
        ins = dict(zip(gaps, sizes))
        new = []
        for p in range(g):
            if p in ins:
                new += [a] * ins[p]
            if p < len(word):
                new.append(word[p])
        word = new
    return word


def exact_shuffle(lab, rng=random, D=None):
    """Uniform over repeat-free orders of the labels `lab` (same interface as the other methods).
    Artists are relabelled by decreasing count; songs of one artist are interchangeable here."""
    from collections import Counter
    cnt = Counter(lab)
    arts = sorted(cnt, key=lambda a: -cnt[a])
    counts = [cnt[a] for a in arts]
    return [arts[x] for x in sample_word(counts, rng, D)]


def p_first(counts, a=None, D=None):
    """Exact P(the first song is by artist a) under the uniform repeat-free distribution.
    Put artist a last in the insertion order. Its blocks land in k - i 'good' gaps chosen uniformly
    among the g - j good gaps, and gap 0 (the front) is always good, so P(front used) = (k-i)/(g-j)."""
    counts = list(counts)
    if a is None:
        a = 0
    order = [x for x in range(len(counts)) if x != a] + [a]
    c2 = [counts[x] for x in order]
    if D is None or order != list(range(len(counts))):
        D = tables(c2)   # a passed table is only valid if artist a is already last
    t = len(c2) - 1
    tot, hit = 0, Fraction(0)
    for w, j, k, i, g in _last_step_options(c2, D, t, 0):
        tot += w
        hit += Fraction(w * (k - i), g - j)
    return hit / tot
