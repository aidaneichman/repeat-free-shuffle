"""Connectivity of the transposition, insert-only and mixed chains on repeat-free words,
for every feasible pattern with 2 <= N <= 10. Singleton artists are merged into one label '*'
that may sit next to itself (distinct singletons never clash). Any permutation of the singleton
labels is reachable by swapping singletons, so connectivity of the merged graph equals connectivity
of the full graph for the swap and mixed chains. The insert column is NOT exact under this merging
(an insert move reorders distinct singletons), so use e10 for the insert-only chain."""
import itertools, json, sys
from functools import lru_cache

def partitions(n, m=None):
    if m is None: m = n
    if n == 0: yield (); return
    for k in range(min(n, m), 0, -1):
        for r in partitions(n - k, k): yield (k,) + r

def words(counts, S):
    # counts: dict label->count; '*' may repeat
    N = sum(counts.values()); out = []
    def rec(w, c):
        if len(w) == N: out.append(tuple(w)); return
        for a in c:
            if c[a] and (not w or w[-1] != a or a == '*'):
                c[a] -= 1; w.append(a); rec(w, c); w.pop(); c[a] += 1
    rec([], dict(counts)); return out

def ok(w):
    return all(w[i] != w[i+1] or w[i] == '*' for i in range(len(w)-1))

def nbrs(w, kind):
    N = len(w); res = set()
    if kind in ('swap', 'mix'):
        for i in range(N):
            for j in range(i+1, N):
                if w[i] != w[j]:
                    v = list(w); v[i], v[j] = v[j], v[i]; v = tuple(v)
                    if ok(v): res.add(v)
    if kind in ('insert', 'mix'):
        for i in range(N):
            rest = w[:i] + w[i+1:]
            for j in range(N):
                if j == i: continue
                v = rest[:j] + (w[i],) + rest[j:]
                if v != w and ok(v): res.add(v)
    return res

def components(W, kind):
    W = set(W); seen = set(); comps = 0
    for s in W:
        if s in seen: continue
        comps += 1; stack = [s]; seen.add(s)
        while stack:
            x = stack.pop()
            for y in nbrs(x, kind):
                if y not in seen: seen.add(y); stack.append(y)
    return comps

res = {}
for N in range(2, 11):
    for p in partitions(N):
        if p[0] > (N + 1) // 2: continue
        if all(x == 1 for x in p): continue   # nothing to forbid
        labels = {}
        for idx, c in enumerate(p):
            if c >= 2: labels[chr(65 + idx)] = c
        s = sum(1 for c in p if c == 1)
        if s: labels['*'] = s
        W = words(labels, s)
        res[str(p)] = {k: components(W, k) for k in ('swap', 'insert', 'mix')}
bad = {k: [p for p, v in res.items() if v[k] > 1] for k in ('swap', 'insert', 'mix')}
out = {"patterns_checked": len(res), "disconnected": bad}
json.dump({"summary": out, "per_pattern": res}, open(sys.argv[1], 'w'), indent=1)
print(json.dumps(out, indent=1))
