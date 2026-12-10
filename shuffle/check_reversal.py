"""Check that reversing the word maps an HS step at a repeat to an HS step at the mirrored repeat with
the same probabilities, exhaustively over all orders of N = 5 distinct songs."""
import itertools
from fractions import Fraction as F
N=5
def hs(w,i):  # positions 0-based, repeat at (i,i+1)
    out={}
    for j in range(N):
        for jp in range(N):
            if jp==i: continue
            v=list(w); v[i],v[j]=v[j],v[i]; v[i+1],v[jp]=v[jp],v[i+1]
            out[tuple(v)]=out.get(tuple(v),0)+F(1,N*(N-1))
    return out
ok=True
for w in itertools.permutations(range(N)):
    for i in range(N-1):
        a=hs(w,i)
        rw=tuple(reversed(w)); b=hs(rw,N-2-i)
        b2={tuple(reversed(k)):v for k,v in b.items()}
        if a!=b2: ok=False
print('HS step reversal-symmetric:',ok)
