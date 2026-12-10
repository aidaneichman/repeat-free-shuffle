"""Post-repair fixes for the bias of HS swap and local fix (E38 helpers).

A fix takes the repeat-free word a repair method returns and moves it with a kernel that has the
uniform distribution pi on repeat-free words as a stationary distribution. Such a kernel never moves a
distribution farther from pi in variation distance, so a fix can only help.

  redraw(w, a, rng)    Conditional redraw of artist a: delete a's songs, put one a in every gap between
                       two equal neighbours of what is left, and the other a's in a uniform set of the
                       remaining gaps, at most one per gap. This is pi conditioned on the order of the
                       other songs (a Gibbs move on artist a).
  sweep                Redraw the top artist, then every other artist once, in decreasing count order
                       (a systematic-scan Gibbs sampler on artists).
  mixed chain          T steps: fair coin between a transposition proposal (uniform ordered pair i != j,
                       swap) and an insert proposal (uniform ordered pair i != j, move the song at i so it
                       ends at index j); rejected if the result has a repeat.
  end moves            16 proposals: pick an end uniformly, swap it with a uniform other position, keep
                       only if repeat-free.
  transpositions       16 ordinary transposition proposals.

fast_hs and fast_lf are the repair methods of shuf.py with the list of repeats kept up to date instead of
recomputed each step. They consume the random stream in the same order, so with equal seeds they return
the same words and step counts as shuf.hs_swap and shuf.local_fix (checked in exp38).
"""
import os, sys, itertools
from bisect import bisect_left, insort
from fractions import Fraction
from math import comb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shuf import labels_from_counts, has_repeat


# ---------------------------------------------------------------- repairs, incremental bookkeeping

def _refresh(w, bp, ps, N):
    """Recompute whether each adjacent pair p in ps is a repeat and update the sorted list bp."""
    for p in ps:
        if 0 <= p < N - 1:
            k = bisect_left(bp, p)
            here = k < len(bp) and bp[k] == p
            rep = w[p] == w[p + 1]
            if rep and not here:
                bp.insert(k, p)
            elif here and not rep:
                del bp[k]


def fast_hs(lab, rng, choose="random", cap=20000):
    w = list(lab)
    rng.shuffle(w)
    N = len(w)
    bp = [i for i in range(N - 1) if w[i] == w[i + 1]]
    for step in range(cap):
        if not bp:
            return w, step
        i = rng.choice(bp) if choose == "random" else bp[0]
        j = rng.randrange(N)
        w[i], w[j] = w[j], w[i]
        _refresh(w, bp, {i - 1, i, j - 1, j}, N)
        k = rng.randrange(N - 1)
        if k >= i:
            k += 1
        w[i + 1], w[k] = w[k], w[i + 1]
        _refresh(w, bp, {i, i + 1, k - 1, k}, N)
    return None, cap


def fast_lf(lab, rng, cap=20000):
    w = list(lab)
    rng.shuffle(w)
    N = len(w)
    bp = [i for i in range(N - 1) if w[i] == w[i + 1]]
    for step in range(cap):
        if not bp:
            return w, step
        i = rng.choice(bp) + rng.randrange(2)
        j = rng.randrange(N)
        w[i], w[j] = w[j], w[i]
        _refresh(w, bp, {i - 1, i, j - 1, j}, N)
    return None, cap


# ---------------------------------------------------------------- conditional redraw of one artist

def gaps_of(w, a):
    """Delete a's letters. Returns (other letters o, m = number of a's, bad gaps, good gaps).
    Gap g of o sits before o[g]; gap len(o) is the end. A gap is bad if both neighbours are equal."""
    o = [x for x in w if x != a]
    m = len(w) - len(o)
    L = len(o)
    bad = [g for g in range(1, L) if o[g - 1] == o[g]]
    bs = set(bad)
    good = [g for g in range(L + 1) if g not in bs]
    return o, m, bad, good


def place(o, a, chosen):
    """Word with one a in each gap of `chosen` (a set of gap indices of o)."""
    out = []
    for g, x in enumerate(o):
        if g in chosen:
            out.append(a)
        out.append(x)
    if len(o) in chosen:
        out.append(a)
    return out


def redraw(w, a, rng):
    o, m, bad, good = gaps_of(w, a)
    if m == 0:
        return list(w)
    chosen = set(bad)
    chosen.update(rng.sample(good, m - len(bad)))
    return place(o, a, chosen)


def redraw_rows(w, a):
    """Every outcome of redraw(w, a, .) with its exact probability (enumerates the subsets)."""
    o, m, bad, good = gaps_of(w, a)
    need = m - len(bad)
    tot = comb(len(good), need)
    out = {}
    for S in itertools.combinations(good, need):
        u = tuple(place(o, a, set(bad) | set(S)))
        out[u] = out.get(u, 0) + Fraction(1, tot)
    return out


def sweep_order(counts):
    """Top artist (label 0) first, then the others in decreasing count order (labels are sorted so)."""
    return list(range(len(counts)))


def redraw_single(w, a, rng):
    """redraw(w, a, rng) for an artist with one song, done in place with list operations. Removing the
    song leaves at most one bad gap (where it stood); if there is one the song must go back there,
    otherwise it goes to a uniform gap among all len(w) gaps. Same distribution as redraw."""
    p = w.index(a)
    del w[p]
    if 0 < p < len(w) and w[p - 1] == w[p]:
        w.insert(p, a)
    else:
        w.insert(rng._randbelow(len(w) + 1), a)
    return w


def sweep_rest(w, order, rng, counts):
    """Redraw the artists order[1:], given that the top artist order[0] was just redrawn."""
    w = list(w)
    for a in order[1:]:
        if counts[a] == 1:
            redraw_single(w, a, rng)
        else:
            w = redraw(w, a, rng)
    return w


# ---------------------------------------------------------------- single proposals (deterministic given draws)

def trans_ok(w, i, j):
    """Would swapping positions i != j keep w repeat-free? (w repeat-free.)"""
    if i > j:
        i, j = j, i
    x, y = w[i], w[j]
    if x == y:
        return False          # the swap changes nothing; treat as a rejected (null) move
    N = len(w)
    if j == i + 1:
        return (i == 0 or w[i - 1] != y) and (j == N - 1 or w[j + 1] != x)
    return (i == 0 or w[i - 1] != y) and w[i + 1] != y and w[j - 1] != x and (j == N - 1 or w[j + 1] != x)


def trans_step(w, i, j):
    if trans_ok(w, i, j):
        w[i], w[j] = w[j], w[i]


def insert_ok(w, i, j):
    """Would moving the song at i so that it ends at index j (j != i) keep w repeat-free?"""
    N = len(w)
    if 0 < i < N - 1 and w[i - 1] == w[i + 1]:
        return False          # closing the hole at i makes a repeat that no later step removes
    x = w[i]
    # rest = w without position i; rest[k] = w[k] if k < i else w[k+1]
    if j > 0:
        left = w[j - 1] if j - 1 < i else w[j]
        if left == x:
            return False
    if j < N - 1:
        right = w[j] if j < i else w[j + 1]
        if right == x:
            return False
    return True


def insert_step(w, i, j):
    if insert_ok(w, i, j):
        x = w.pop(i)
        w.insert(j, x)


def mixed_run(w, rng, checkpoints, record):
    """Run the mixed chain on w in place; call record(t, w) at each step count in checkpoints."""
    N = len(w)
    rb = rng._randbelow
    rnd = rng.random
    T = max(checkpoints)
    cps = set(checkpoints)
    for t in range(1, T + 1):
        i = rb(N)
        j = rb(N - 1)
        if j >= i:
            j += 1
        if rnd() < 0.5:
            if w[i] != w[j] and trans_ok(w, i, j):
                w[i], w[j] = w[j], w[i]
        else:
            if insert_ok(w, i, j):
                x = w.pop(i)
                w.insert(j, x)
        if t in cps:
            record(t, w)
    return w


def trans_run(w, rng, T):
    N = len(w)
    rb = rng._randbelow
    for _ in range(T):
        i = rb(N)
        j = rb(N - 1)
        if j >= i:
            j += 1
        if w[i] != w[j] and trans_ok(w, i, j):
            w[i], w[j] = w[j], w[i]
    return w


def end_run(w, rng, T):
    N = len(w)
    rb = rng._randbelow
    for _ in range(T):
        e = 0 if rb(2) == 0 else N - 1
        p = rb(N - 1)
        if p >= e:
            p += 1            # uniform over positions other than e
        if w[e] != w[p] and trans_ok(w, e, p):
            w[e], w[p] = w[p], w[e]
    return w


def mixed_T(N):
    return [(N + 1) // 2, N, 2 * N, 5 * N]


# ---------------------------------------------------------------- exact kernels on small patterns

def all_words(c):
    return sorted(set(itertools.permutations(labels_from_counts(c))))


def exact_repair_dist(c, method):
    """Output distribution of a repair from a uniform start (the absorbing-chain solve of exp2b.py)."""
    W = all_words(c); idx = {w: i for i, w in enumerate(W)}; n = len(W); N = len(W[0])
    T = np.zeros((n, n))
    for w in W:
        a = idx[w]
        bp = [i for i in range(N - 1) if w[i] == w[i + 1]]
        if not bp:
            T[a, a] = 1; continue
        choices = [bp[0]] if method == "hs_leftmost" else bp
        pc = 1 / len(choices)
        for i in choices:
            if method in ("hs_random", "hs_leftmost"):
                for j in range(N):
                    for k in range(N):
                        if k == i:
                            continue
                        x = list(w); x[i], x[j] = x[j], x[i]; x[i + 1], x[k] = x[k], x[i + 1]
                        T[a, idx[tuple(x)]] += pc / (N * (N - 1))
            else:
                for e in (0, 1):
                    for j in range(N):
                        x = list(w); x[i + e], x[j] = x[j], x[i + e]
                        T[a, idx[tuple(x)]] += pc / (2 * N)
    good = [i for i, w in enumerate(W) if not has_repeat(w)]
    bad = [i for i, w in enumerate(W) if has_repeat(w)]
    start = np.ones(n) / n
    B = np.linalg.solve(np.eye(len(bad)) - T[np.ix_(bad, bad)], T[np.ix_(bad, good)])
    q = start[good] + start[bad] @ B
    return q, [W[g] for g in good]


def K_redraw_enum(G, a):
    """Kernel of redraw(., a) by enumerating its gap choices (exact Fractions)."""
    idx = {w: i for i, w in enumerate(G)}
    K = [dict() for _ in G]
    for w in G:
        for u, p in redraw_rows(w, a).items():
            K[idx[w]][idx[u]] = p          # KeyError if an outcome is not repeat-free
    return K


def K_conditional_brute(G, a):
    """pi conditioned on the order of the non-a letters, by grouping all repeat-free words."""
    idx = {w: i for i, w in enumerate(G)}
    groups = {}
    for w in G:
        groups.setdefault(tuple(x for x in w if x != a), []).append(idx[w])
    K = [dict() for _ in G]
    for w in G:
        grp = groups[tuple(x for x in w if x != a)]
        for u in grp:
            K[idx[w]][u] = Fraction(1, len(grp))
    return K


def to_dense(K, n):
    M = np.zeros((n, n))
    for r, row in enumerate(K):
        for c_, p in row.items():
            M[r, c_] = float(p)
    return M


def kernel_from_steps(G, step, proposals):
    """Kernel of one proposal drawn from `proposals` (list of (prob, args)), applied by step(w, *args)."""
    idx = {w: i for i, w in enumerate(G)}
    n = len(G)
    M = np.zeros((n, n))
    for w in G:
        for p, args in proposals:
            x = list(w)
            step(x, *args)
            M[idx[w], idx[tuple(x)]] += p
    return M


def mixed_kernel(G):
    N = len(G[0])
    pr = [(0.5 / (N * (N - 1)), (i, j)) for i in range(N) for j in range(N) if i != j]
    return kernel_from_steps(G, trans_step, pr) + kernel_from_steps(G, insert_step, pr)


def trans_kernel(G):
    N = len(G[0])
    pr = [(1.0 / (N * (N - 1)), (i, j)) for i in range(N) for j in range(N) if i != j]
    return kernel_from_steps(G, trans_step, pr)


def end_kernel(G):
    N = len(G[0])
    pr = [(0.5 / (N - 1), (e, p)) for e in (0, N - 1) for p in range(N) if p != e]
    return kernel_from_steps(G, trans_step, pr)


def tv(q, n=None):
    n = len(q) if n is None else n
    return 0.5 * float(np.abs(np.asarray(q) - 1.0 / n).sum())
