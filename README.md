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
- `shuffle/chains.py`: Markov chains on repeat-free words, used for one of the cleanups compared in
  Section 6.2.
- `shuffle/exp*.py`: one script per experiment in the paper. Each writes to `results/`.
- `figures/`: the scripts for the two plots, Figures 3 and 4. Figures 1 and 2 are drawn in the paper's
  LaTeX source.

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
| Artist order on playlists scaled to about 1,000 songs | `exp24_sampler_scaling.py` |
| Section 4.5 and Appendix D.2 (the Poisson bound checks) | `exp1_real_stats.py`, `exp15_norepeat_bound_check.py`, `exp36_tv_bound.py` |
| Section 5.2, Figure 3, (2,2,1) exactly | `exp2b_exact_bias.py`, `exact_221.py`, `exp32_solve_accuracy.py` |
| Section 5.3, Table 2, Figure 4 (the ends) | `exp6_end_bias.py`, `exp35_cap_bounds.py`, `exp31_spotify_jitter.py` |
| Appendix D.4 (where the end songs come from) | `exp28_end_mechanism_full.py` |
| Reversal symmetry of the HS step | `check_reversal.py` |
| Section 5.4, Table 3 (matched sweeps) | `exp37_matched_sweep.py` |
| Section 5.5, Appendices B and C (the HIK bound) | `exp8_lll_bound.py`, `exp33_hik_product.py`, `exp19c_strict_certificate.py`, `exp14_hs_above_cutoff.py` |
| Section 6.1, Table 4 (gap rejection, pruning, cached totals) | `exact_fast.py`, `exp39_exact_speed.py` |
| Section 6.2, Table 7 (redraw and other cleanups) | `postfix.py`, `exp38_postfix.py` (exact small patterns and the table's excess values), `exp38b_postfix_sim.py` (timing) |

## License

MIT

## Lean proofs

`lean/` has machine-checked proofs of the counting recursion, Lemma 4, Lemma 9, Proposition 3, Proposition 7, and the last step of Theorem 3. See `lean/README.md`.
