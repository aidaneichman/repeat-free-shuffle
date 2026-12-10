import Mathlib

open Finset

/-!
# Lemma 9 (appendix, `lem:same`): the HIK repair and the HS step have the same transitions

Modelling. Positions form a finite type `P` (in the paper `Fin N`). An order is any word
`w : P → α`; an order of distinct songs is the special case of injective `w`, and the result holds
without that assumption. Swapping positions `x, y` sends `w` to `w ∘ swap x y`. The repeat sits at
positions `a = i`, `b = i+1`. One step with choice `(c, c')` swaps `a` with `c` and then `b` with
`c'`. The HS step draws `(j, j')` uniformly with `j' ≠ a`; the HIK repair draws `(z, z')`
uniformly with `z ≠ b`. The probability of moving from `w` to `u` is (#choices giving `u`) /
(#choices). No `sorry`, no `decide`, no `native_decide`.
-/

namespace Lemma9

variable {P : Type*} [Fintype P] [DecidableEq P] {α : Type*}

/-- Two successive position swaps: first swap positions `a` and `j`, then positions `b` and `j'`.
A word `w : P → α` becomes `w ∘ swap a j ∘ swap b j'`. -/
def step (a b : P) (w : P → α) (p : P × P) : P → α :=
  fun x => w (Equiv.swap a p.1 (Equiv.swap b p.2 x))

/-- HS choices: `(j, j')` with `j'` different from `a` (the first position of the repeat). -/
def hsChoices (a : P) : Finset (P × P) := univ.filter (fun p => p.2 ≠ a)

/-- HIK choices: `(z, z')` with `z` different from `b` (the second position of the repeat). -/
def hikChoices (b : P) : Finset (P × P) := univ.filter (fun p => p.1 ≠ b)

/-- The bijection HIK choice ↦ HS choice. -/
def toHS (a b : P) (p : P × P) : P × P :=
  if p.2 = a then (b, if p.1 = a then b else p.1) else p

/-- Its inverse, HS choice ↦ HIK choice. -/
def toHIK (a b : P) (p : P × P) : P × P :=
  if p.1 = b then ((if p.2 = b then a else p.2), a) else p

omit [Fintype P] in
lemma perm_eq (a b : P) (hab : a ≠ b) (p : P × P) (hp : p.1 ≠ b) (x : P) :
    Equiv.swap a (toHS a b p).1 (Equiv.swap b (toHS a b p).2 x)
      = Equiv.swap a p.1 (Equiv.swap b p.2 x) := by
  obtain ⟨z, z'⟩ := p
  simp only [toHS] at *
  by_cases h2 : z' = a
  · subst h2
    by_cases h1 : z = z'
    · subst h1
      simp only [ite_true]
      simp only [Equiv.swap_apply_def]
      split_ifs <;> simp_all
    · simp only [ite_true, h1, ite_false]
      simp only [Equiv.swap_apply_def]
      split_ifs <;> simp_all
  · simp [h2]

lemma card_choices_eq (a b : P) : (hikChoices b).card = (hsChoices a).card := by
  have h1 : hikChoices b = (univ.erase b) ×ˢ (univ : Finset P) := by
    ext p; simp [hikChoices]
  have h2 : hsChoices a = (univ : Finset P) ×ˢ (univ.erase a) := by
    ext p; simp [hsChoices]
  rw [h1, h2, card_product, card_product, mul_comm, card_erase_of_mem (mem_univ _),
    card_erase_of_mem (mem_univ _), mul_comm]

omit [Fintype P] in
lemma toHS_toHIK (a b : P) (hab : a ≠ b) (p : P × P) (hp : p.2 ≠ a) :
    toHS a b (toHIK a b p) = p := by
  obtain ⟨j, j'⟩ := p
  simp only [toHS, toHIK] at *
  split_ifs <;> simp_all

omit [Fintype P] in
lemma toHIK_toHS (a b : P) (hab : a ≠ b) (p : P × P) (hp : p.1 ≠ b) :
    toHIK a b (toHS a b p) = p := by
  obtain ⟨z, z'⟩ := p
  simp only [toHS, toHIK] at *
  split_ifs <;> simp_all

omit [Fintype P] in
lemma toHS_mem (a b : P) (hab : a ≠ b) (p : P × P) (hp : p.1 ≠ b) : (toHS a b p).2 ≠ a := by
  obtain ⟨z, z'⟩ := p
  simp only [toHS] at *
  split_ifs <;> simp_all [Ne.symm hab]

omit [Fintype P] in
lemma toHIK_mem (a b : P) (hab : a ≠ b) (p : P × P) (hp : p.2 ≠ a) : (toHIK a b p).1 ≠ b := by
  obtain ⟨j, j'⟩ := p
  simp only [toHIK] at *
  split_ifs <;> simp_all

omit [Fintype P] in
lemma step_toHS (a b : P) (hab : a ≠ b) (w : P → α) (p : P × P) (hp : p.1 ≠ b) :
    step a b w (toHS a b p) = step a b w p := by
  funext x; simp only [step]; rw [perm_eq a b hab p hp x]

/-- **Lemma 9 (counting form).** For every word `w` and every resulting word `u`, the number of HIK
choices producing `u` equals the number of HS choices producing `u`. -/
theorem count_eq [DecidableEq α] (a b : P) (hab : a ≠ b) (w : P → α) (u : P → α) :
    ((hikChoices b).filter (fun p => step a b w p = u)).card
      = ((hsChoices a).filter (fun p => step a b w p = u)).card := by
  apply Finset.card_bij' (fun p _ => toHS a b p) (fun p _ => toHIK a b p)
  · intro p hp
    simp only [hikChoices, hsChoices, mem_filter, mem_univ, true_and] at hp ⊢
    exact ⟨toHS_mem a b hab p hp.1, by rw [step_toHS a b hab w p hp.1, hp.2]⟩
  · intro p hp
    simp only [hikChoices, hsChoices, mem_filter, mem_univ, true_and] at hp ⊢
    refine ⟨toHIK_mem a b hab p hp.1, ?_⟩
    rw [← step_toHS a b hab w _ (toHIK_mem a b hab p hp.1), toHS_toHIK a b hab p hp.1, hp.2]
  · intro p hp
    simp only [hikChoices, mem_filter, mem_univ, true_and] at hp
    exact toHIK_toHS a b hab p hp.1
  · intro p hp
    simp only [hsChoices, mem_filter, mem_univ, true_and] at hp
    exact toHS_toHIK a b hab p hp.1

/-- Transition probability `w → u` of one repair step whose choice is uniform on `s`. -/
def transProb [DecidableEq α] (a b : P) (s : Finset (P × P)) (w u : P → α) : ℚ :=
  ((s.filter (fun p => step a b w p = u)).card : ℚ) / s.card

/-- **Lemma 9.** Let `a, b` be the positions `i, i+1` of a repeat in any word `w`. The HIK repair
(swap `a` with a uniform `z ≠ b`, then `b` with a uniform `z'`) and the HS step (swap `a` with a
uniform `j`, then `b` with a uniform `j' ≠ a`) give every resulting word `u` the same
probability. -/
theorem hik_eq_hs [DecidableEq α] (a b : P) (hab : a ≠ b) (w u : P → α) :
    transProb a b (hikChoices b) w u = transProb a b (hsChoices a) w u := by
  rw [transProb, transProb, count_eq a b hab w u, card_choices_eq a b]

/-- Both choice sets have `N(N-1)` elements. -/
theorem card_hsChoices (a : P) : (hsChoices a).card = Fintype.card P * (Fintype.card P - 1) := by
  have h2 : hsChoices a = (univ : Finset P) ×ˢ (univ.erase a) := by
    ext p; simp [hsChoices]
  rw [h2, card_product, card_erase_of_mem (mem_univ _), card_univ]

/-- The paper's setting: positions `Fin N`, the repeat at `(i, i+1)` (0-indexed), any word `w`. -/
theorem lemma9 [DecidableEq α] (N i : ℕ) (hi : i + 1 < N) (w u : Fin N → α) :
    transProb (⟨i, by omega⟩ : Fin N) ⟨i + 1, hi⟩ (hikChoices ⟨i + 1, hi⟩) w u
      = transProb (⟨i, by omega⟩ : Fin N) ⟨i + 1, hi⟩ (hsChoices ⟨i, by omega⟩) w u :=
  hik_eq_hs _ _ (by simp [Fin.ext_iff]) w u

#print axioms lemma9

end Lemma9
