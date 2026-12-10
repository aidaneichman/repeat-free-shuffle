"""E15. Check Pr(X = 0) <= exp(-lambda) exactly for every feasible pattern with N <= NMAX.

Pr(X = 0) for a uniform shuffle is the number of repeat-free artist words (exact.tables) over the
multinomial number of artist words. lambda = sum_a n_a (n_a - 1) / N. The comparison is done with
Python's decimal module at 60 digits; the probability itself is an exact fraction. Equality is expected only when
lambda = 0 (all artists have one song). Writes results/e15_norepeat_bound_check.json.
Env: NMAX (default 80), TLIMIT seconds (default 540): stop after the last N completed in time."""
import json, os, sys, time
from fractions import Fraction
from math import factorial
from decimal import Decimal, getcontext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact import tables  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
getcontext().prec = 60


def partitions(n, m=None):
    m = n if m is None else m
    if n == 0:
        yield ()
        return
    for k in range(min(n, m), 0, -1):
        for p in partitions(n - k, k):
            yield (k,) + p


def main():
    NMAX = int(os.environ.get("NMAX", 80))
    TLIM = float(os.environ.get("TLIMIT", 540))
    t0 = time.time()
    cases = feasible = ties = 0
    fails, worst = [], None
    done = 0
    for N in range(1, NMAX + 1):
        for c in partitions(N):
            cases += 1
            if max(c) > (N + 1) // 2:
                continue
            feasible += 1
            tot = factorial(N)
            for n in c:
                tot //= factorial(n)
            p = Fraction(tables(c)[-1].get(0, 0), tot)
            lam = Fraction(sum(n * (n - 1) for n in c), N)
            lhs = Decimal(p.numerator) / Decimal(p.denominator)
            rhs = (-(Decimal(lam.numerator) / Decimal(lam.denominator))).exp()
            if lam == 0:
                assert p == 1
                ties += 1
                continue
            if not lhs < rhs:
                fails.append(list(c))
            r = float(rhs / lhs)
            if worst is None or r < worst[0]:
                worst = (r, list(c))
        done = N
        if time.time() - t0 > TLIM:
            break
    out = {"NMAX_completed": done, "patterns": cases, "feasible": feasible, "ties_lambda_zero": ties,
           "failures": fails, "all_hold_strictly_when_lambda_positive": not fails,
           "smallest_ratio_e_minus_lambda_over_p": worst[0], "pattern_of_smallest_ratio": worst[1],
           "seconds": time.time() - t0}
    json.dump(out, open(os.path.join(ROOT, "results", "e15_norepeat_bound_check.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
