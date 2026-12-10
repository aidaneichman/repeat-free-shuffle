"""E11: check the two-sided bounds for one repeated artist and the sandwich on G.

Pattern: one artist with m songs, every other artist with one, N songs in all. For every N <= NMAX and
every 2 <= m <= (N+1)/2 this checks, in 60-digit decimal arithmetic with P computed exactly as a fraction,
    exp(-m(m-1)/(N-2m+2)) <= P(X=0) <= exp(-m(m-1)/(N-m+1)) < exp(-lambda),     lambda = m(m-1)/N,
and, with G = ln(exp(-lambda)/P(X=0)),
    m(m-1)^2 / (N(N-m+1)) <= G <= 2m(m-1)^2 / (N(N-2m+2)).
P(X=0) is the product formula of Theorem 1, cross-checked against C(N-m+1, m)/C(N, m).
Writes results/e11_gbounds_check.json.
"""
import json
import os
from decimal import Decimal, getcontext
from fractions import Fraction
from math import comb

getcontext().prec = 60
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NMAX = 120


def dec(fr):
    return Decimal(fr.numerator) / Decimal(fr.denominator)


cases = 0
worst = {"lower_P": None, "upper_P": None, "G_lower": None, "G_upper": None}
fails = []
for N in range(3, NMAX + 1):
    for m in range(2, (N + 1) // 2 + 1):
        P = Fraction(1)
        for j in range(m):
            P *= Fraction(N - j - (m - 1), N - j)
        assert P == Fraction(comb(N - m + 1, m), comb(N, m)) and P > 0
        Pd = dec(P)
        lam = Fraction(m * (m - 1), N)
        lo = (-dec(Fraction(m * (m - 1), N - 2 * m + 2))).exp()
        hi = (-dec(Fraction(m * (m - 1), N - m + 1))).exp()
        el = (-dec(lam)).exp()
        G = -dec(lam) - Pd.ln()
        glo = dec(Fraction(m * (m - 1) ** 2, N * (N - m + 1)))
        ghi = dec(Fraction(2 * m * (m - 1) ** 2, N * (N - 2 * m + 2)))
        ok = lo <= Pd <= hi < el and glo <= G <= ghi
        if not ok:
            fails.append([N, m])
        # smallest relative slack of each inequality
        for key, a, b in [("lower_P", lo, Pd), ("upper_P", Pd, hi), ("G_lower", glo, G), ("G_upper", G, ghi)]:
            s = float((b - a) / b)
            if worst[key] is None or s < worst[key][0]:
                worst[key] = [s, N, m]
        cases += 1

out = {"NMAX": NMAX, "Nmin": 3, "cases": cases, "failures": fails, "all_hold": not fails,
       "smallest_relative_slack": worst, "precision_digits": 60}
json.dump(out, open(os.path.join(ROOT, "results", "e11_gbounds_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
