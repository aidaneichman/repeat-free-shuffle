import Mathlib

open Equiv Finset

namespace Lemma4

variable {N : ℕ}

/-- Where the HS step `(j, j')` sends the songs that sat at positions `i` and `i'`. -/
def g (i i' : Fin N) (x : Fin N × Fin N) : Fin N × Fin N :=
  (swap i' x.2 (swap i x.1 i), swap i' x.2 (swap i x.1 i'))

lemma g_inj (i i' : Fin N) (hi : i'.val = i.val + 1) :
    Set.InjOn (g i i') (↑((univ : Finset (Fin N)) ×ˢ (univ.erase i))) := by
  rintro ⟨j, k⟩ hx ⟨l, m⟩ hy h
  simp only [coe_product, coe_univ, coe_erase, Set.mem_prod, Set.mem_univ, Set.mem_sdiff,
    Set.mem_singleton_iff, true_and] at hx hy
  have hii : i ≠ i' := by intro e; rw [e] at hi; omega
  simp only [g, Prod.mk.injEq, swap_apply_def] at h ⊢
  grind

lemma g_mem (i i' : Fin N) (hii : i ≠ i') (x : Fin N × Fin N) :
    g i i' x ∈ (univ : Finset (Fin N)).offDiag := by
  simp only [mem_offDiag, mem_univ, true_and, g]
  intro h
  exact hii ((swap i x.1).injective ((swap i' x.2).injective h))

/-- The uniformly weighted inputs of the HS step: an order `σ` (position ↦ song) with `s` at
position `i` and `s'` at position `i'`, a position `j`, and a position `j' ≠ i`. -/
def inputs (i i' s s' : Fin N) : Finset (Perm (Fin N) × Fin N × Fin N) :=
  univ.filter (fun x => x.1 i = s ∧ x.1 i' = s' ∧ x.2.2 ≠ i)

/-- The inputs are exactly the product of the three uniform choices of the lemma. -/
lemma inputs_eq_product (i i' s s' : Fin N) :
    inputs i i' s s' =
      (univ.filter (fun σ : Perm (Fin N) => σ i = s ∧ σ i' = s')) ×ˢ
        ((univ : Finset (Fin N)) ×ˢ (univ.erase i)) := by
  ext ⟨σ, j, k⟩
  simp [inputs, and_assoc]

/-- The HS step: swap positions `i` and `j`, then positions `i'` and `j'`.
With `σ` read as position ↦ song, swapping positions `a, b` gives `σ * swap a b`. -/
def hsStep (i i' : Fin N) (x : Perm (Fin N) × Fin N × Fin N) : Perm (Fin N) :=
  x.1 * swap i x.2.1 * swap i' x.2.2

/-- **Lemma 4.** Every order `τ` of the `N` songs arises from exactly one input. -/
theorem hs_step_fiber_card (i i' : Fin N) (hi : i'.val = i.val + 1) (s s' : Fin N)
    (hs : s ≠ s') (τ : Perm (Fin N)) :
    ((inputs i i' s s').filter (fun x => hsStep i i' x = τ)).card = 1 := by
  have hii : i ≠ i' := by intro e; rw [e] at hi; omega
  have hst : τ⁻¹ s ≠ τ⁻¹ s' := fun h => hs (τ⁻¹.injective h)
  have hcard : ((univ : Finset (Fin N)).offDiag).card ≤
      ((univ : Finset (Fin N)) ×ˢ (univ.erase i)).card := by
    rw [offDiag_card, card_product, card_erase_of_mem (mem_univ _), card_univ,
      Fintype.card_fin, Nat.mul_sub_one]
  obtain ⟨⟨j, k⟩, hjk, hg⟩ := surj_on_of_inj_on_of_card_le (fun x _ => g i i' x)
    (fun x _ => g_mem i i' hii x) (fun a b ha hb h => g_inj i i' hi ha hb h) hcard
    (τ⁻¹ s, τ⁻¹ s') (by simp [hs])
  simp only [g, Prod.mk.injEq] at hg
  obtain ⟨hg1, hg2⟩ := hg
  have hk : k ≠ i := by simpa using hjk
  rw [card_eq_one]
  refine ⟨(τ * swap i' k * swap i j, j, k), ?_⟩
  rw [eq_singleton_iff_unique_mem]
  constructor
  · rw [mem_filter, inputs, mem_filter]
    simp only [hsStep, mem_univ, true_and, Perm.mul_apply]
    refine ⟨⟨?_, ?_, hk⟩, ?_⟩
    · rw [← hg1]; simp
    · rw [← hg2]; simp
    · simp [mul_assoc]
  · rintro ⟨σ, l, m⟩ hx
    rw [mem_filter, inputs, mem_filter] at hx
    simp only [hsStep, mem_univ, true_and] at hx
    obtain ⟨⟨h1, h2, hm⟩, hτ⟩ := hx
    have e1 : swap i' m (swap i l i) = τ⁻¹ s := by
      rw [← hτ, ← h1]; simp [Perm.mul_apply]
    have e2 : swap i' m (swap i l i') = τ⁻¹ s' := by
      rw [← hτ, ← h2]; simp [Perm.mul_apply]
    have : (l, m) = (j, k) := by
      apply g_inj i i' hi
      · simpa using hm
      · simpa using hk
      · simp only [g, Prod.mk.injEq]; exact ⟨e1.trans hg1, e2.trans hg2⟩
    simp only [Prod.mk.injEq] at this
    obtain ⟨rfl, rfl⟩ := this
    simp [← hτ, mul_assoc]

/-- The number of equally likely inputs is `N!`. -/
theorem inputs_card (i i' : Fin N) (hi : i'.val = i.val + 1) (s s' : Fin N) (hs : s ≠ s') :
    (inputs i i' s s').card = N.factorial := by
  rw [card_eq_sum_card_fiberwise (f := hsStep i i') (t := univ) (fun _ _ => mem_univ _)]
  simp only [hs_step_fiber_card i i' hi s s' hs, sum_const, card_univ, Fintype.card_perm,
    Fintype.card_fin, smul_eq_mul, mul_one]

/-- **Lemma 4, probability form.** With all inputs equally likely, every order `τ` of the
`N` songs is the output of the HS step with probability `1 / N!`. -/
theorem hs_step_uniform (i i' : Fin N) (hi : i'.val = i.val + 1) (s s' : Fin N)
    (hs : s ≠ s') (τ : Perm (Fin N)) :
    (((inputs i i' s s').filter (fun x => hsStep i i' x = τ)).card : ℚ) /
      (inputs i i' s s').card = 1 / N.factorial := by
  rw [hs_step_fiber_card i i' hi s s' hs, inputs_card i i' hi s s' hs]
  simp

end Lemma4
