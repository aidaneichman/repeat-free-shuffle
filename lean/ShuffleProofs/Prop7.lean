import Mathlib

/-!
# Proposition 7 (two artists, `k ≥ 2` songs each: the transposition chain is stuck)

Modelling choices.
* A word of length `N` over the two artists is a function `Fin N → Bool`;
  `false` stands for artist `A` and `true` for artist `B`.
* A word is *repeat-free* if no two adjacent positions carry the same letter.
* The two alternating words are `alt false = (AB)^k` and `alt true = (BA)^k`.
* A transposition of positions `i, j` acts on a word by `w ∘ Equiv.swap i j`.
  One step of the transposition chain from `w` moves to `w ∘ swap i j` if that word is
  repeat-free and stays at `w` otherwise. "The chain never leaves its starting word"
  is therefore: for every repeat-free `w` with `k` A's and `k` B's and every pair `i, j`,
  if `w ∘ swap i j` is repeat-free then `w ∘ swap i j = w`.
-/

namespace Prop7

/-- No two adjacent letters are equal. -/
def RepeatFree {n : ℕ} (w : Fin n → Bool) : Prop :=
  ∀ i j : Fin n, j.val = i.val + 1 → w i ≠ w j

/-- Number of positions carrying letter `c`. -/
def count {n : ℕ} (w : Fin n → Bool) (c : Bool) : ℕ :=
  (Finset.univ.filter (fun i => w i = c)).card

/-- The alternating word starting with letter `b`. -/
def alt (n : ℕ) (b : Bool) : Fin n → Bool :=
  fun i => xor b (decide (i.val % 2 = 1))

/-- A repeat-free binary word is alternating, determined by its first letter. -/
lemma repeatFree_eq_alt {n : ℕ} (w : Fin n → Bool) (hw : RepeatFree w) (h0 : 0 < n) :
    w = alt n (w ⟨0, h0⟩) := by
  have key : ∀ m (hm : m < n), w ⟨m, hm⟩ = xor (w ⟨0, h0⟩) (decide (m % 2 = 1)) := by
    intro m
    induction m with
    | zero => intro hm; simp
    | succ m ih =>
      intro hm
      have h1 := ih (by omega)
      have h2 := hw ⟨m, by omega⟩ ⟨m + 1, hm⟩ rfl
      rcases Nat.mod_two_eq_zero_or_one m with hpar | hpar
      · have : (m + 1) % 2 = 1 := by omega
        simp only [hpar, this] at h1 ⊢
        revert h1 h2
        cases w ⟨m, by omega⟩ <;> cases w ⟨m + 1, hm⟩ <;> cases w ⟨0, h0⟩ <;> simp
      · have : (m + 1) % 2 = 0 := by omega
        simp only [hpar, this] at h1 ⊢
        revert h1 h2
        cases w ⟨m, by omega⟩ <;> cases w ⟨m + 1, hm⟩ <;> cases w ⟨0, h0⟩ <;> simp
  funext i
  exact key i.val i.isLt

/-- The alternating words are repeat-free. -/
lemma alt_repeatFree (n : ℕ) (b : Bool) : RepeatFree (alt n b) := by
  intro i j hij
  simp only [alt, hij]
  rcases Nat.mod_two_eq_zero_or_one i.val with h | h
  · have : (i.val + 1) % 2 = 1 := by omega
    simp [h, this]
  · have : (i.val + 1) % 2 = 0 := by omega
    simp [h, this]

/-- The two alternating words differ in every position. -/
lemma alt_ne (n : ℕ) (i : Fin n) : alt n false i ≠ alt n true i := by
  simp [alt]

/-- In `Fin (2k)` exactly `k` positions have each parity. -/
lemma card_parity (k p : ℕ) (hp : p < 2) :
    (Finset.univ.filter (fun i : Fin (2 * k) => i.val % 2 = p)).card = k := by
  have : (Finset.univ.filter (fun i : Fin (2 * k) => i.val % 2 = p)).card =
      (Finset.univ : Finset (Fin k)).card := by
    refine Finset.card_bij' (fun i _ => (⟨i.val / 2, by omega⟩ : Fin k))
      (fun m _ => (⟨2 * m.val + p, by omega⟩ : Fin (2 * k))) ?_ ?_ ?_ ?_
    · intro i _; simp
    · intro m _; simp; omega
    · intro i hi; simp at hi; ext; simp; omega
    · intro m _; ext; simp; omega
  rw [this, Finset.card_univ, Fintype.card_fin]

/-- Part 1 of the proof: the only repeat-free words with `k` A's and `k` B's are
`(AB)^k` and `(BA)^k`. -/
theorem repeatFree_iff_alternating (k : ℕ) (hk : 1 ≤ k) (w : Fin (2 * k) → Bool) :
    (RepeatFree w ∧ count w false = k ∧ count w true = k) ↔
      (w = alt (2 * k) false ∨ w = alt (2 * k) true) := by
  constructor
  · rintro ⟨hw, -, -⟩
    have h := repeatFree_eq_alt w hw (by omega)
    cases hb : w ⟨0, by omega⟩
    · left; rw [hb] at h; exact h
    · right; rw [hb] at h; exact h
  · intro h
    have hcount : ∀ b c : Bool, count (alt (2 * k) b) c = k := by
      intro b c
      unfold count alt
      cases b <;> cases c
      · rw [Finset.filter_congr (q := fun i : Fin (2 * k) => i.val % 2 = 0)
          (by intro i _; rcases Nat.mod_two_eq_zero_or_one i.val with h | h <;> simp [h])]
        exact card_parity k 0 (by omega)
      · rw [Finset.filter_congr (q := fun i : Fin (2 * k) => i.val % 2 = 1)
          (by intro i _; rcases Nat.mod_two_eq_zero_or_one i.val with h | h <;> simp [h])]
        exact card_parity k 1 (by omega)
      · rw [Finset.filter_congr (q := fun i : Fin (2 * k) => i.val % 2 = 1)
          (by intro i _; rcases Nat.mod_two_eq_zero_or_one i.val with h | h <;> simp [h])]
        exact card_parity k 1 (by omega)
      · rw [Finset.filter_congr (q := fun i : Fin (2 * k) => i.val % 2 = 0)
          (by intro i _; rcases Nat.mod_two_eq_zero_or_one i.val with h | h <;> simp [h])]
        exact card_parity k 0 (by omega)
    rcases h with h | h <;> subst h <;>
      exact ⟨alt_repeatFree _ _, hcount _ _, hcount _ _⟩

/-- Part 2 of the proof: a single transposition never maps `(AB)^k` to `(BA)^k`
(the two words differ in all `2k ≥ 4` positions, a transposition changes at most two). -/
theorem no_transposition_joins (k : ℕ) (hk : 2 ≤ k) (i j : Fin (2 * k)) :
    alt (2 * k) false ∘ Equiv.swap i j ≠ alt (2 * k) true := by
  intro h
  -- one of the positions 0, 1, 2 is neither `i` nor `j`
  obtain ⟨p, hpi, hpj⟩ : ∃ p : Fin (2 * k), p ≠ i ∧ p ≠ j := by
    by_cases h0 : (⟨0, by omega⟩ : Fin (2 * k)) ≠ i ∧ (⟨0, by omega⟩ : Fin (2 * k)) ≠ j
    · exact ⟨_, h0⟩
    by_cases h1 : (⟨1, by omega⟩ : Fin (2 * k)) ≠ i ∧ (⟨1, by omega⟩ : Fin (2 * k)) ≠ j
    · exact ⟨_, h1⟩
    refine ⟨⟨2, by omega⟩, ?_, ?_⟩ <;>
    · intro he
      simp only [ne_eq, not_and_or, not_not] at h0 h1
      rcases h0 with h0 | h0 <;> rcases h1 with h1 | h1 <;>
        simp only [Fin.ext_iff] at h0 h1 he <;> omega
  have := congrFun h p
  simp only [Function.comp_apply, Equiv.swap_apply_of_ne_of_ne hpi hpj] at this
  exact alt_ne _ p this

/-- **Proposition 7.** For two artists with `k ≥ 2` songs each, the transposition chain
never leaves its starting word: if `w` is repeat-free with `k` A's and `k` B's, then for
every pair of positions `i, j`, either `w ∘ swap i j` has a repeat (the chain stays put)
or `w ∘ swap i j = w` (the swap exchanged two equal letters). -/
theorem prop7 (k : ℕ) (hk : 2 ≤ k) (w : Fin (2 * k) → Bool)
    (hw : RepeatFree w) (hA : count w false = k) (hB : count w true = k)
    (i j : Fin (2 * k)) (hu : RepeatFree (w ∘ Equiv.swap i j)) :
    w ∘ Equiv.swap i j = w := by
  have hcA : count (w ∘ Equiv.swap i j) false = k := by
    refine Eq.trans ?_ hA; unfold count
    exact Finset.card_bij' (fun x _ => Equiv.swap i j x) (fun x _ => Equiv.swap i j x)
      (by intro x hx; simpa using hx) (by intro x hx; simpa using hx)
      (by intro x _; simp) (by intro x _; simp)
  have hcB : count (w ∘ Equiv.swap i j) true = k := by
    refine Eq.trans ?_ hB; unfold count
    exact Finset.card_bij' (fun x _ => Equiv.swap i j x) (fun x _ => Equiv.swap i j x)
      (by intro x hx; simpa using hx) (by intro x hx; simpa using hx)
      (by intro x _; simp) (by intro x _; simp)
  have hw' := (repeatFree_iff_alternating k (by omega) w).1 ⟨hw, hA, hB⟩
  have hu' := (repeatFree_iff_alternating k (by omega) _).1 ⟨hu, hcA, hcB⟩
  rcases hw' with hw' | hw' <;> rcases hu' with hu' | hu'
  · rw [hu', hw']
  · exact absurd (hw' ▸ hu') (no_transposition_joins k hk i j)
  · -- `(BA)^k ∘ swap = (AB)^k` gives `(AB)^k ∘ swap = (BA)^k` by applying the swap again
    exfalso
    apply no_transposition_joins k hk i j
    rw [← hu', hw']
    funext x; simp
  · rw [hu', hw']

end Prop7
