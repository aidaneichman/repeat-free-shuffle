"""Check that the HS step has the same transition probabilities as the Harris-Iliopoulos-Kolmogorov composite oracle (their Section 6) for an event fixing positions i, i+1, for N = 3..6. Exact arithmetic."""
from fractions import Fraction as F
from itertools import permutations
def swap(w, a, b):
    w = list(w); w[a], w[b] = w[b], w[a]; return tuple(w)
def hs_trans(w, i):
    N = len(w); out = {}
    for j in range(N):
        w1 = swap(w, i, j)
        for jp in range(N):
            if jp == i: continue
            u = swap(w1, i+1, jp); out[u] = out.get(u, 0) + F(1, N*(N-1))
    return out
def hik_trans(w, i):
    N = len(w); out = {}; tot = 0; acc = []
    for j in range(N):
        w1 = swap(w, i, j)
        if w1[i+1] != w[i+1]: continue
        for jp in range(N):
            u = swap(w1, i+1, jp); acc.append(u)
    for u in acc: out[u] = out.get(u, 0) + F(1, len(acc))
    return out
for N in range(3, 7):
    for w in permutations(range(N)):
        for i in range(N-1):
            assert hs_trans(w, i) == hik_trans(w, i)
print("HS step transition = HIK composite-oracle transition (A_f1 A_f2 normalized), N=3..6")


# Matrix-commutativity (HIK, Section 2): for bad events f, g that do not clash, A_f A_g = A_g A_f,
# where A_f is the HS step for f, applied only to orders in which f holds. Exhaustive for N = 4, 5,
# treating every ordered pair of songs at adjacent positions as a possible bad event.
def holds(w, f):
    i, s, t = f
    return w[i] == s and w[i + 1] == t
def clash(f, g):
    (i, s, t), (k, u, v) = f, g
    pos_f, pos_g = {i: s, i + 1: t}, {k: u, k + 1: v}
    for p in set(pos_f) & set(pos_g):
        if pos_f[p] != pos_g[p]:
            return True                                   # two songs in one position
    loc_f, loc_g = {s: i, t: i + 1}, {u: k, v: k + 1}
    for x in set(loc_f) & set(loc_g):
        if loc_f[x] != loc_g[x]:
            return True                                   # one song in two positions
    return False
def step(dist, f):
    out = {}
    for w, pw in dist.items():
        if not holds(w, f):
            return None
        for u, q in hs_trans(w, f[0]).items():
            out[u] = out.get(u, 0) + pw * q
    return out
def compose(w, f, g):
    """Distribution of A_f then A_g from w, as a matrix product (rows of A_g only where g holds)."""
    d1 = hs_trans(w, f[0]); out = {}
    for u, p in d1.items():
        if not holds(u, g):
            continue
        for v, q in hs_trans(u, g[0]).items():
            out[v] = out.get(v, 0) + p * q
    return out
for N in (4, 5):
    evs = [(i, s, t) for i in range(N - 1) for s in range(N) for t in range(N) if s != t]
    for w in permutations(range(N)):
        on = [f for f in evs if holds(w, f)]
        for f in on:
            for g in on:
                if f < g and not clash(f, g):
                    assert compose(w, f, g) == compose(w, g, f), (w, f, g)
print("HS repairs of non-clashing bad events commute (A_f A_g = A_g A_f), N = 4, 5")
