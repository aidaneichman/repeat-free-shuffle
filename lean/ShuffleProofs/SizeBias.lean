import Mathlib

/-!
# Theorem 3, final analytic step (size-bias order implies the Poisson generating-function bound)

Modelling choices.
* The law of the match count `Y` is a function `p : ℕ → ℝ` that vanishes above `n`,
  sums to one, and has mean `lam > 0`. Nonnegativity of `p` is not needed for this step.
* The size-biased law is `q k = k * p k / lam`. It is the law of `Y*`, the count after one
  match is forced.
* "`Y* - 1` is stochastically at most `Y`" is the tail comparison
  `∑_{k ≥ j+1} q k ≤ ∑_{k ≥ j} p k` for every `j`, with tails written as sums over
  `Finset.Ico`.
* `F z = ∑ k, p k * z ^ k` is the generating function `E[z^Y]`.
-/

namespace SizeBias

open Finset

/-- Summation by parts in the form used here. If every tail sum of `w` is nonpositive and `a`
is nondecreasing, then `∑_{k ≥ j} w k * a k ≤ a j * ∑_{k ≥ j} w k`. -/
theorem tail_sum_mul_le (w a : ℕ → ℝ) (N : ℕ) (ha : ∀ k, a k ≤ a (k + 1))
    (htail : ∀ j, ∑ k ∈ Ico j N, w k ≤ 0) :
    ∀ d j, j + d = N → ∑ k ∈ Ico j N, w k * a k ≤ a j * ∑ k ∈ Ico j N, w k := by
  intro d
  induction d with
  | zero =>
    intro j hj
    have : j = N := by omega
    subst this
    simp
  | succ d ih =>
    intro j hj
    have hlt : j < N := by omega
    rw [sum_eq_sum_Ico_succ_bot hlt, sum_eq_sum_Ico_succ_bot hlt]
    have h1 := ih (j + 1) (by omega)
    have h2 := htail (j + 1)
    have h3 := ha j
    nlinarith [mul_nonneg (sub_nonneg.2 h3) (neg_nonneg.2 h2)]

/-- If `w` has total zero and nonpositive tails, and `a` is nondecreasing, then
`∑ k, w k * a k ≤ 0`. This is "stochastic order plus monotonicity". -/
theorem sum_mul_nonpos (w a : ℕ → ℝ) (N : ℕ) (ha : ∀ k, a k ≤ a (k + 1))
    (htail : ∀ j, ∑ k ∈ Ico j N, w k ≤ 0) (htot : ∑ k ∈ range N, w k = 0) :
    ∑ k ∈ range N, w k * a k ≤ 0 := by
  have h := tail_sum_mul_le w a N ha htail N 0 (by omega)
  rw [range_eq_Ico] at htot ⊢
  rw [htot] at h
  simpa using h

/-- The generating function `F z = E[z^Y]`. -/
noncomputable def F (p : ℕ → ℝ) (n : ℕ) (z : ℝ) : ℝ := ∑ k ∈ range (n + 1), p k * z ^ k

/-- The derivative `F' z = E[Y z^(Y-1)]`. -/
noncomputable def F' (p : ℕ → ℝ) (n : ℕ) (z : ℝ) : ℝ :=
  ∑ k ∈ range (n + 1), p k * (k * z ^ (k - 1))

theorem hasDerivAt_F (p : ℕ → ℝ) (n : ℕ) (z : ℝ) : HasDerivAt (F p n) (F' p n z) z := by
  unfold F F'
  exact HasDerivAt.fun_sum (fun k _ => (hasDerivAt_pow k z).const_mul (p k))

section

variable {p : ℕ → ℝ} {n : ℕ} {lam : ℝ}

/-- `F' z - lam * F z = ∑ k, w k * z ^ k` with `w k = (k+1) p (k+1) - lam p k`. -/
theorem F'_sub (hsupp : ∀ k, n < k → p k = 0) (z : ℝ) :
    F' p n z - lam * F p n z
      = ∑ k ∈ range (n + 1), ((k + 1 : ℝ) * p (k + 1) - lam * p k) * z ^ k := by
  unfold F F'
  have h1 : ∑ k ∈ range (n + 1), p k * (k * z ^ (k - 1))
      = ∑ k ∈ range (n + 1), (k + 1 : ℝ) * p (k + 1) * z ^ k := by
    rw [sum_range_succ' (fun k => p k * (k * z ^ (k - 1))),
      sum_range_succ (fun k => (k + 1 : ℝ) * p (k + 1) * z ^ k), hsupp (n + 1) (by omega)]
    simp only [Nat.cast_zero, zero_mul, mul_zero, add_zero, Nat.add_sub_cancel]
    refine sum_congr rfl fun k _ => ?_
    push_cast
    ring
  rw [h1, mul_sum, ← sum_sub_distrib]
  refine sum_congr rfl fun k _ => ?_
  ring

/-- Tail sums of `w` are nonpositive, from the stochastic order. -/
theorem tail_nonpos (hlam : 0 < lam) (hsupp : ∀ k, n < k → p k = 0)
    (hord : ∀ j, ∑ k ∈ Ico (j + 1) (n + 1), (k : ℝ) * p k / lam ≤ ∑ k ∈ Ico j (n + 1), p k)
    (j : ℕ) :
    ∑ k ∈ Ico j (n + 1), ((k + 1 : ℝ) * p (k + 1) - lam * p k) ≤ 0 := by
  have hshift : ∑ k ∈ Ico j (n + 1), (k + 1 : ℝ) * p (k + 1)
      = ∑ k ∈ Ico (j + 1) (n + 1), (k : ℝ) * p k := by
    have h := sum_Ico_add' (fun k : ℕ => (k : ℝ) * p k) j (n + 1) 1
    simp only [Nat.cast_add, Nat.cast_one] at h
    rw [h]
    by_cases hj : j + 1 ≤ n + 1
    · rw [sum_Ico_succ_top hj, hsupp (n + 1) (by omega)]
      simp
    · rw [Ico_eq_empty (by omega), Ico_eq_empty (by omega)]
  have h := hord j
  rw [← sum_div, div_le_iff₀ hlam] at h
  rw [sum_sub_distrib, hshift, ← mul_sum]
  linarith

/-- The weights `w` sum to zero, from `∑ p = 1` and mean `lam`. -/
theorem total_zero (hsupp : ∀ k, n < k → p k = 0)
    (hsum : ∑ k ∈ range (n + 1), p k = 1)
    (hmean : ∑ k ∈ range (n + 1), (k : ℝ) * p k = lam) :
    ∑ k ∈ range (n + 1), ((k + 1 : ℝ) * p (k + 1) - lam * p k) = 0 := by
  have hshift : ∑ k ∈ range (n + 1), (k + 1 : ℝ) * p (k + 1)
      = ∑ k ∈ range (n + 1), (k : ℝ) * p k := by
    rw [sum_range_succ (fun k => (k + 1 : ℝ) * p (k + 1)), hsupp (n + 1) (by omega),
      sum_range_succ' (fun k => (k : ℝ) * p k)]
    simp
  rw [sum_sub_distrib, hshift, ← mul_sum, hsum, hmean]
  ring

/-- **Theorem 3, final analytic step.** Let `p` be the law of a count `Y` on `{0, …, n}`
with mean `lam > 0`, and let `q k = k * p k / lam` be its size-biased law, the law of `Y*`.
Suppose `Y* - 1` is stochastically at most `Y`: for every `j`,
`P(Y* - 1 ≥ j) ≤ P(Y ≥ j)`. Then `E[z^Y] ≤ exp (lam * (z - 1))` for every real `z ≥ 0`.

The proof is the one in Appendix A of the paper. With `F z = E[z^Y]` we have
`F' z = lam * E[z^(Y* - 1)]`. The stochastic order and the monotonicity of `t ↦ z ^ t` give
`F' ≥ lam * F` on `[0, 1]` and `F' ≤ lam * F` on `[1, ∞)`. So `G z = F z * exp (-lam * (z - 1))`
is nondecreasing on `[0, 1]` and nonincreasing on `[1, ∞)`, and `G 1 = 1`.

In the paper `Y` is the number of matches, which has the law of the number of repeats `X` in a
uniform shuffle, and the stochastic order comes from the forced-match counting argument. This
lemma turns that order into the bound `E[z^X] ≤ exp (lam * (z - 1))` of Theorem 3. -/
theorem pgf_le_exp_of_sizeBias_le (p : ℕ → ℝ) (n : ℕ) (lam : ℝ) (hlam : 0 < lam)
    (hsupp : ∀ k, n < k → p k = 0)
    (hsum : ∑ k ∈ range (n + 1), p k = 1)
    (hmean : ∑ k ∈ range (n + 1), (k : ℝ) * p k = lam)
    (hord : ∀ j, ∑ k ∈ Ico (j + 1) (n + 1), (k : ℝ) * p k / lam ≤ ∑ k ∈ Ico j (n + 1), p k)
    (z : ℝ) (hz : 0 ≤ z) :
    ∑ k ∈ range (n + 1), p k * z ^ k ≤ Real.exp (lam * (z - 1)) := by
  have htail := tail_nonpos hlam hsupp hord
  have htot := total_zero hsupp hsum hmean
  -- derivative comparison on each side of 1
  have hlow : ∀ x : ℝ, 0 ≤ x → x ≤ 1 → 0 ≤ F' p n x - lam * F p n x := by
    intro x hx0 hx1
    rw [F'_sub hsupp]
    have h := sum_mul_nonpos (fun k => (k + 1 : ℝ) * p (k + 1) - lam * p k)
      (fun k => -x ^ k) (n + 1)
      (fun k => neg_le_neg (pow_le_pow_of_le_one hx0 hx1 (Nat.le_succ k))) htail htot
    simp only [mul_neg, sum_neg_distrib] at h
    linarith
  have hhigh : ∀ x : ℝ, 1 ≤ x → F' p n x - lam * F p n x ≤ 0 := by
    intro x hx1
    rw [F'_sub hsupp]
    exact sum_mul_nonpos (fun k => (k + 1 : ℝ) * p (k + 1) - lam * p k)
      (fun k => x ^ k) (n + 1)
      (fun k => pow_le_pow_right₀ hx1 (Nat.le_succ k)) htail htot
  -- the comparison function
  set G : ℝ → ℝ := fun x => F p n x * Real.exp (-lam * (x - 1)) with hG
  have hGd : ∀ x, HasDerivAt G ((F' p n x - lam * F p n x) * Real.exp (-lam * (x - 1))) x := by
    intro x
    have he : HasDerivAt (fun x : ℝ => Real.exp (-lam * (x - 1)))
        (Real.exp (-lam * (x - 1)) * (-lam * 1)) x :=
      (((hasDerivAt_id x).sub_const 1).const_mul (-lam)).exp
    have h := (hasDerivAt_F p n x).mul he
    convert h using 1
    ring
  have hGc : Continuous G := continuous_iff_continuousAt.2 fun x => (hGd x).continuousAt
  have hG1 : G 1 = 1 := by
    simp [hG, F, hsum]
  have hGle : G z ≤ 1 := by
    rcases le_total z 1 with hz1 | hz1
    · have hmono : MonotoneOn G (Set.Icc 0 1) := by
        refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1) hGc.continuousOn
          (fun x _ => (hGd x).differentiableAt.differentiableWithinAt) ?_
        intro x hx
        rw [interior_Icc] at hx
        rw [(hGd x).deriv]
        exact mul_nonneg (hlow x hx.1.le hx.2.le) (Real.exp_pos _).le
      have := hmono ⟨hz, hz1⟩ ⟨zero_le_one, le_refl 1⟩ hz1
      rwa [hG1] at this
    · have hanti : AntitoneOn G (Set.Ici 1) := by
        refine antitoneOn_of_deriv_nonpos (convex_Ici 1) hGc.continuousOn
          (fun x _ => (hGd x).differentiableAt.differentiableWithinAt) ?_
        intro x hx
        rw [interior_Ici] at hx
        rw [(hGd x).deriv]
        exact mul_nonpos_of_nonpos_of_nonneg (hhigh x (le_of_lt hx)) (Real.exp_pos _).le
      have := hanti (Set.mem_Ici.2 (le_refl 1)) (Set.mem_Ici.2 hz1) hz1
      rwa [hG1] at this
  have hpos : 0 < Real.exp (-lam * (z - 1)) := Real.exp_pos _
  have hexp : Real.exp (lam * (z - 1)) * Real.exp (-lam * (z - 1)) = 1 := by
    rw [← Real.exp_add]
    simp
  have hFz : F p n z * Real.exp (-lam * (z - 1)) ≤ 1 := hGle
  have hfin : F p n z ≤ Real.exp (lam * (z - 1)) := by
    refine le_of_not_gt fun hcon => ?_
    have := mul_lt_mul_of_pos_right hcon hpos
    linarith
  exact hfin

end

end SizeBias
