"""Faster exact methods for repeat-free shuffling (same outputs as exact.py where stated).

1. top_first_try / top_first_rejection: rejection that places the top artist last.
   Shuffle the N-m songs of the other artists, pick m distinct gaps of the N-m+1 uniformly for the
   top artist (m songs), insert one top song per gap, reject if a repeat remains. Exactly uniform.
   A repeat can only survive among the other artists, so a try is rejected at once when the shuffled
   others have more than m repeats (no gap set can split them all).

2. tables_pruned: the count table of exact.tables restricted to states that can still reach zero
   repeats. With R songs still to insert, at most R repeats can be split (artist s lowers the count by
   at most n_s), so states with j > R are dropped. The (k, i) loops skip ranges whose terms are zero or
   lead to a dropped state. Retained entries equal exact.tables entries and keep their dict order.

3. FastSampler: the insertion sampler with cached cumulative weights. The backward step for
   (artist t, target jn) is computed once; a draw is then one randrange and one bisection per artist.
   The forward pass makes the same rng calls as exact.sample_word, so with the same seed and the same
   counts the output word is identical.

4. hybrid_draw: up to `tries` top-first rejection tries, then the exact sampler.
"""
import random
from bisect import bisect_right
from math import comb, factorial


# ---------- counting ----------

def tables_pruned(counts):
    """Pruned count table. D[t][j] for j <= songs still to insert after artist t; same values as
    exact.tables on every retained key, and retained keys appear in the same order."""
    N = sum(counts)
    D = [{0: 1}]
    L, R = 0, N
    for n in counts:
        R -= n                                   # songs left to insert after this artist
        cur, new, g = D[-1], {}, L + 1
        cks = [0] + [comb(n - 1, k - 1) for k in range(1, n + 1)]
        get = new.get
        for j, v in cur.items():
            G = g - j                            # good gaps
            # need i <= min(j,k), i >= k-G (enough good gaps), i >= j+n-k-R (new count <= R)
            k_lo = max(1, n - R, -(-(j + n - R) // 2))
            k_hi = min(n, g)
            for k in range(k_lo, k_hi + 1):
                i_lo = max(0, k - G, j + n - k - R)
                i_hi = j if j < k else k
                if i_lo > i_hi:
                    continue
                ck = cks[k]
                base = j + n - k
                for i in range(i_lo, i_hi + 1):
                    jn = base - i
                    new[jn] = get(jn, 0) + v * (ck * comb(j, i) * comb(G, k - i))
        D.append(new)
        L += n
    return D


def table_states(D):
    return sum(len(d) for d in D)


def table_bytes(D):
    """Same measure as exp18.size_of_table."""
    import sys
    return sum(sys.getsizeof(d) + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in d.items()) for d in D)


def multinomial(counts):
    r = factorial(sum(counts))
    for n in counts:
        r //= factorial(n)
    return r


# ---------- exact sampler with cached draws ----------

class FastSampler:
    """Insertion sampler over a (pruned or full) count table, with a lazy cache of the backward step."""

    def __init__(self, counts, D=None):
        self.counts = list(counts)
        self.D = tables_pruned(self.counts) if D is None else D
        if self.D[-1].get(0, 0) == 0:
            raise ValueError("no repeat-free order exists for these counts")
        self.prefix = [0]
        for n in self.counts:
            self.prefix.append(self.prefix[-1] + n)
        self.cache = {}

    def _step(self, t, jn):
        """Cumulative weights and (j, k, i) for artist t ending at jn, in exact._last_step_options order."""
        n, g = self.counts[t], self.prefix[t] + 1
        cum, trip, s = [], [], 0
        for j, v in self.D[t].items():
            G = g - j
            for k in range(1, n + 1):
                i = j - jn + (n - k)
                if i < 0 or i > j or i > k or k - i > G:
                    continue
                s += v * comb(n - 1, k - 1) * comb(j, i) * comb(G, k - i)
                cum.append(s)
                trip.append((j, k, i))
        e = (cum, trip)
        self.cache[(t, jn)] = e
        return e

    def cache_entries(self):
        return sum(len(c) for c, _ in self.cache.values())

    def plan(self, rng):
        plan, jn = [], 0
        cache = self.cache
        for t in range(len(self.counts) - 1, -1, -1):
            e = cache.get((t, jn))
            if e is None:
                e = self._step(t, jn)
            cum, trip = e
            j, k, i = trip[bisect_right(cum, rng.randrange(cum[-1]))]
            plan.append((k, i))
            jn = j
        plan.reverse()
        return plan

    def draw(self, rng=random):
        plan = self.plan(rng)
        word = []
        sample = rng.sample
        for a, (n, (k, i)) in enumerate(zip(self.counts, plan)):
            Lw = len(word)
            g = Lw + 1
            bad = [p for p in range(1, Lw) if word[p - 1] == word[p]]
            if bad:
                bs = set(bad)
                good = [p for p in range(g) if p not in bs]
            else:
                good = list(range(g))
            gaps = sorted(sample(bad, i) + sample(good, k - i))
            cuts = sorted(sample(range(1, n), k - 1))
            new, prev, c0 = [], 0, 0
            for gp, c1 in zip(gaps, cuts + [n]):
                new.extend(word[prev:gp])
                new.extend([a] * (c1 - c0))
                prev, c0 = gp, c1
            new.extend(word[prev:])
            word = new
        return word


# ---------- top-artist-first rejection ----------

class TopFirst:
    """Rejection with the top artist inserted into distinct gaps of a uniform order of the others."""

    def __init__(self, counts):
        self.counts = list(counts)
        self.top = max(range(len(counts)), key=lambda a: counts[a])
        self.m = counts[self.top]
        self.others = [a for a, n in enumerate(counts) if a != self.top for _ in range(n)]
        self.ngaps = len(self.others) + 1

    def expected_tries(self, D0):
        """Exact 1/P(success) as a (numerator, denominator) pair of integers."""
        oc = [n for a, n in enumerate(self.counts) if a != self.top]
        return multinomial(oc) * comb(self.ngaps, self.m), D0

    def try_once(self, rng):
        o = self.others
        rng.shuffle(o)
        m = self.m
        bad = [p for p in range(1, len(o)) if o[p - 1] == o[p]]
        if len(bad) > m:
            return None
        gaps = rng.sample(range(self.ngaps), m)
        if bad:
            gs = set(gaps)
            for p in bad:
                if p not in gs:
                    return None
        gaps.sort()
        top, word, prev = self.top, [], 0
        for gp in gaps:
            word.extend(o[prev:gp])
            word.append(top)
            prev = gp
        word.extend(o[prev:])
        return word

    def sample(self, rng, cap=10 ** 9):
        for t in range(1, cap + 1):
            w = self.try_once(rng)
            if w is not None:
                return w, t
        return None, cap


def has_repeat(w):
    for i in range(len(w) - 1):
        if w[i] == w[i + 1]:
            return True
    return False


def plain_try(lab, rng):
    rng.shuffle(lab)
    return None if has_repeat(lab) else list(lab)


# ---------- hybrid ----------

def hybrid_draw(counts, rng, tf=None, sampler=None, tries=10):
    """Up to `tries` top-first rejection tries, then an exact draw (building the table if needed).
    Returns (word, sampler, used_table). Exactly uniform: both branches output a uniform word."""
    tf = TopFirst(counts) if tf is None else tf
    for _ in range(tries):
        w = tf.try_once(rng)
        if w is not None:
            return w, sampler, False
    if sampler is None:
        sampler = FastSampler(counts)
    return sampler.draw(rng), sampler, True
