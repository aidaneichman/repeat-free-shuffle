# Lean proofs

Lean 4 proofs of results in the paper, against Mathlib. Every file compiles with no `sorry`, no new axioms and no `native_decide`; each main theorem depends only on Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

| File | Paper result | Scope |
|---|---|---|
| `Recursion.lean` | Lemma 1 and the counting recursion of Section 3.2 (`D_eq_card`: the recursion counts words with each repeat count) | all patterns |
| `Lemma4.lean` | Lemma 4: an HS step turns the conditioned order into a uniform one (`hs_step_uniform`) | all N and positions |
| `Lemma9.lean` | Lemma 9: the HIK repair and the HS step have the same transition probabilities (`lemma9`) | all N and positions |
| `Prop3.lean` | Proposition 3: local fix on (2,1,1), output law and variation distance 1/21 (`prop3`) | the pattern (2,1,1), as stated |
| `Prop7.lean` | Proposition 7: the transposition chain never leaves its start on (k,k) (`prop7`) | all k >= 2 |
| `SizeBias.lean` | The last step of Theorem 3: if the size-biased count minus one is stochastically at most the count, its generating function is at most the Poisson one (`pgf_le_exp_of_sizeBias_le`) | any law on {0,...,n} |

For Theorem 3, only the last step is formalized. The coupling that gives the stochastic order is checked by exact computation, not in Lean. The bounds of Sections 7 and 8 are not formalized.

Build (needs about 8 GB for the Mathlib cache):

```
cd lean
lake exe cache get
lake build
```
