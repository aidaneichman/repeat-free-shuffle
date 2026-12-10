"""Exact tools for chains on repeat-free words (adapted from the chain-theorem work in this project)."""
import numpy as np
from collections import deque


def words(counts):
    """All repeat-free words, letters 0..m-1 with given counts (DFS)."""
    counts = list(counts); N = sum(counts); out = []; w = []

    def rec(last):
        if len(w) == N:
            out.append(tuple(w)); return
        rem = N - len(w)
        for a in range(len(counts)):
            if a != last and counts[a] > 0:
                counts[a] -= 1
                r = rem - 1
                if all(counts[b] <= (r // 2 if b == a else (r + 1) // 2) for b in range(len(counts))):
                    w.append(a); rec(a); w.pop()
                counts[a] += 1
    rec(-1)
    return out


def ok(w):
    return all(w[i] != w[i + 1] for i in range(len(w) - 1))


def swap_nbrs(w):
    """Valid transposition targets (as list with multiplicity over unordered pairs)."""
    N = len(w); res = []
    for i in range(N):
        for j in range(i + 1, N):
            if w[i] == w[j]:
                continue
            v = list(w); v[i], v[j] = v[j], v[i]; v = tuple(v)
            if ok(v):
                res.append(v)
    return res


def insert_nbrs(w):
    """Move song at position i to position j (remove then insert so it ends at index j), j != i."""
    N = len(w); res = []
    for i in range(N):
        rest = w[:i] + w[i + 1:]
        for j in range(N):
            if j == i:
                continue
            v = rest[:j] + (w[i],) + rest[j:]
            if ok(v):
                res.append(v)
    return res


def matrix(S, nbrs, nprop, lazy=0.0):
    """nprop = number of equally likely proposals; each listed neighbour is one proposal."""
    idx = {s: i for i, s in enumerate(S)}; n = len(S)
    P = np.zeros((n, n))
    for s in S:
        i = idx[s]
        for v in nbrs(s):
            P[i, idx[v]] += 1.0 / nprop
        P[i, i] += 1.0 - P[i].sum()
    if lazy:
        P = lazy * np.eye(n) + (1 - lazy) * P
    return P


def components(S, nbrs):
    idx = {s: i for i, s in enumerate(S)}; seen = [-1] * len(S); c = 0
    for s0 in range(len(S)):
        if seen[s0] >= 0:
            continue
        q = deque([s0]); seen[s0] = c
        while q:
            u = q.popleft()
            for v in nbrs(S[u]):
                j = idx[v]
                if seen[j] < 0:
                    seen[j] = c; q.append(j)
        c += 1
    return c, seen


def tmix(P, eps=0.25, tmax=200000):
    """Exact worst-start t_mix by repeated squaring then bisection on d(t)."""
    n = len(P); u = 1.0 / n

    def d(M):
        return 0.5 * np.abs(M - u).sum(1).max()
    # doubling
    pw = {1: P.copy()}; t = 1; M = P.copy()
    if d(M) <= eps:
        return 1
    while d(M) > eps:
        if t > tmax:
            return None
        pw[2 * t] = M @ M; M = pw[2 * t]; t *= 2
    # bisection between t/2 and t using binary decomposition
    lo, hi = t // 2, t; Mlo = pw[lo]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        Mm = Mlo @ np.linalg.matrix_power(P, mid - lo)
        if d(Mm) <= eps:
            hi = mid
        else:
            lo, Mlo = mid, Mm
    return hi


def gap(P):
    ev = np.sort(np.linalg.eigvalsh((P + P.T) / 2))[::-1]
    return 1 - ev[1], 1 - max(abs(ev[1]), abs(ev[-1]))


def dist_at(P, t):
    n = len(P)
    return 0.5 * np.abs(np.linalg.matrix_power(P, t) - 1.0 / n).sum(1).max()


def valid_swap(w,i,j):
    # i<j, w[i]!=w[j]; check only affected adjacencies
    x,y=w[i],w[j]; N=len(w)
    if j==i+1:
        return (i==0 or w[i-1]!=y) and (j==N-1 or w[j+1]!=x)
    return (i==0 or w[i-1]!=y) and w[i+1]!=y and w[j-1]!=x and (j==N-1 or w[j+1]!=x)
def nb(w):
    N=len(w); r=[]
    for i in range(N):
        for j in range(i+1,N):
            if w[i]!=w[j] and valid_swap(w,i,j):
                v=list(w); v[i],v[j]=v[j],v[i]; r.append(tuple(v))
    return r
