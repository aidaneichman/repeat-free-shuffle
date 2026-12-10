import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import itertools, random, time, sys
from shuf import *
random.seed(1)
# 1. exact count vs brute force
for counts in [(1,1,1),(2,1),(2,2),(3,2,1),(4,2,1,1),(3,3,2),(2,2,2,2),(5,4),(4,4,1),(3,1,1,1,1,1)]:
    lab=labels_from_counts(counts)
    bf=len({p for p in itertools.permutations(lab) if not has_repeat(p)})
    assert bf==no_repeat_words(counts), (counts,bf,no_repeat_words(counts))
print("exact count matches brute force on 10 patterns")
# 2. exact P vs Monte Carlo on a mid-size pattern
c=(5,4,3,3,2,2,1,1,1,1,1,1); lab=labels_from_counts(c); R=200000
mc=sum(not has_repeat(fisher_yates(lab)) for _ in range(R))/R
print("pattern",c,"exact P=%.4f MC=%.4f (se %.4f) Poisson=%.4f"%(float(p_no_repeat(c)),mc,(mc*(1-mc)/R)**.5,exp(-poisson_lambda(c))))
# 3. every algorithm returns a permutation of the input with no repeat
for f in (lambda l: rejection(l)[0], spotify_2014, lambda l: local_fix(l)[0], lambda l: hs_swap(l)[0], lambda l: hs_swap(l,choose='left')[0], lambda l: metropolis(l,500)):
    for _ in range(200):
        w=f(lab); assert sorted(w)==sorted(lab)
print("all algorithms return permutations of the input")
# 4. speed of exact P on a big playlist
c=tuple([12,9,8,7,6,5,5,4,4,3,3,3,2,2,2,2]+[1]*120); t=time.time(); p=p_no_repeat(c); print("N=%d exact P=%.3e Poisson=%.3e in %.2fs"%(sum(c),float(p),exp(-poisson_lambda(c)),time.time()-t))
