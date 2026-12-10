# repeat-free-shuffle

Code for the CS 2242 (Harvard, Fall 2026) project paper *Shuffling a Playlist Without Repeats: Exact
Sampling Against Fast Repair*.

A playlist is reduced to its pattern of artist counts. The goal is a uniformly random order of the
songs with no two songs by the same artist next to each other. The code contains:

- `shuffle/exact.py`: the insertion sampler. It builds the count table `D[t][j]` (words on the first
  `t` artists with `j` same-artist neighbours), draws a uniform repeat-free word from it, and gives
  exact probabilities such as the chance that a fair shuffle starts with a given artist.
- `shuffle/shuf.py`: rejection, local fix, the swapping algorithm of Harris and Srinivasan (random and
  leftmost rule), and our reconstruction of Spotify's 2014 shuffle.
- `shuffle/chains.py`: the transposition, insert-only and mixed Markov chains on repeat-free words,
  with exact mixing times on small patterns.
- `shuffle/exp*.py`: one script per experiment in the paper. Each writes to `results/`.
- `figures/`: the scripts for the three figures.

## Running

Python 3.11 or later with `numpy` and `matplotlib` (`pip install -r requirements.txt`).

```
python3 shuffle/test_exact.py      # sampler against brute force, chi-square uniformity checks
python3 shuffle/test_shuf.py
sh shuffle/fetch_all.sh            # downloads and reduces the 100 dataset slices (see below)
python3 shuffle/exp18_matched_benchmark.py
```

Most experiments take an environment variable for the number of runs and worker processes; see the
docstring at the top of each script.

## Data

The real playlists come from the Spotify Million Playlist Dataset. Official downloads are closed, so
`fetch_all.sh` reads the 100 slice files listed in `data/slices.txt` from a public mirror and keeps only
per-playlist artist counts. The dataset is not redistributed here. For the same reason, result files
with one row per dataset playlist are not included; the experiment scripts regenerate them. The
summary files in `results/` are the ones the paper's numbers come from.

## Where the paper's numbers come from

| Paper | Script |
|---|---|
| Table 1 (time per shuffle), cap counts | `exp18_matched_benchmark.py` |
| Rejection tries before the table | `exp34_rejection_tries.py` |
| Artist order, 1,000 and 2,000 songs | `exp24_sampler_scaling.py` |
| Repeats in a uniform shuffle, the conjecture check | `exp1_real_stats.py`, `exp15_norepeat_bound_check.py` |
| Small patterns, Figure 1, (2,2,1) exactly | `exp2b_exact_bias.py`, `exact_221.py`, `exp32_solve_accuracy.py` |
| Table 2, Figure 2 (the ends) | `exp6_end_bias.py`, `exp35_cap_bounds.py`, `exp31_spotify_jitter.py` |
| Table 3 (where the end songs come from) | `exp28_end_mechanism_full.py` |
| Reversal symmetry of the HS step | `check_reversal.py` |
| Table 4 (the HIK bound) | `exp8_lll_bound.py`, `exp33_hik_product.py`, `exp19c_strict_certificate.py` |
| Section 4 (Poisson distance bound) | `exp36_tv_bound.py` |
| Section 6.3 (matched sweeps) | `exp37_matched_sweep.py` |
| Section 9.1, Table 5 (gap rejection, pruning, cached totals) | `exact_fast.py`, `exp39_exact_speed.py` |
| Section 9.2, Table 6 (redraw, sweep, mixed-chain and end cleanups) | `postfix.py`, `exp38_postfix.py` (exact, small patterns), `exp38b_postfix_sim.py` (real and synthetic playlists) |
| Theorem 10 (mixed chain on (k,k-1,1)) | `exp40_mixed_theory.py` |
| Uncertified playlists | `exp14_hs_above_cutoff.py` |
| Figure 3, irreducibility checks | `exp3b_chains.py`, `check_connectivity.py`, `exp10_insert_reducible.py` |

## License

MIT

## Lean proofs

`lean/` has machine-checked proofs of the counting recursion, Lemma 4, Lemma 9, Proposition 3, Proposition 7, and the last step of Theorem 3. See `lean/README.md`.
