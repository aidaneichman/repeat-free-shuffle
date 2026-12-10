import Mathlib

/-!
# Proposition 3: local fix on the pattern (2,1,1)

Modelling choices.
* A word of length `N` over `q` artists is a function `Fin N → Fin q`.
  For the pattern `(2,1,1)` we take `N = 4`, `q = 3`, with `A = 0`, `B = 1`, `C = 2`.
* A repeat is a pair of positions `(i, i+1)` holding the same artist.
* One local-fix step from a word with at least one repeat: pick a repeat uniformly, pick one of
  its two positions uniformly, pick a position `j` uniformly among the `N` positions, and swap the
  two entries.  Since every repeat offers exactly `2 * N` (position, `j`) choices, this is the
  same as picking uniformly from the list `choices w` of all (repeat, song, `j`) triples, which is
  what `reach` does.  A word with no repeat is absorbing.
* `reach n w σ` is the probability that the chain started at `w` is at `σ` after `n` steps
  (first-step recursion, i.e. the `(w, σ)` entry of the `n`-th power of the transition matrix).
* A uniform shuffle of the four distinct songs gives each of the 12 words of the pattern with
  probability `1/12` (each word comes from the `2` orders of the two `A` songs), and the swap
  dynamics on songs projects to the swap dynamics on words.  So the output probability after
  `n` steps is the average of `reach n w σ` over the 12 words `w`, and the output distribution
  of local fix is its limit as `n → ∞` (the absorption probability, a repeat-free start counting
  as its own output).
-/

open Filter Topology

namespace Prop3

/-- Words of length `N` over `q` letters. -/
abbrev Word (N q : ℕ) := Fin N → Fin q

/-- The repeats of `w`: pairs of positions `(i, i+1)` with the same letter. -/
def repeats {N q : ℕ} (w : Word N q) : List (Fin N × Fin N) :=
  ((List.finRange N).product (List.finRange N)).filter
    (fun p => p.2.val = p.1.val + 1 ∧ w p.1 = w p.2)

/-- The equally likely choices of one local-fix step: a repeat, one of its two songs `s`,
and a position `j` to swap it with. Recorded as the pair `(s, j)`. -/
def choices {N q : ℕ} (w : Word N q) : List (Fin N × Fin N) :=
  (repeats w).flatMap (fun r => [r.1, r.2].flatMap (fun s => (List.finRange N).map (fun j => (s, j))))

/-- Swap the entries at positions `s` and `j`. -/
def next {N q : ℕ} (w : Word N q) (c : Fin N × Fin N) : Word N q :=
  w ∘ Equiv.swap c.1 c.2

/-- `reach n w σ`: probability that local fix started at `w` is at `σ` after `n` steps. -/
def reach {N q : ℕ} : ℕ → Word N q → Word N q → ℚ
  | 0, w, σ => if w = σ then 1 else 0
  | n + 1, w, σ =>
    if choices w = [] then (if w = σ then 1 else 0)
    else ((choices w).map (fun c => reach n (next w c) σ)).sum / (choices w).length

/-- Words with pattern `(2,1,1)`: two `A = 0`, one `B = 1`, one `C = 2`. -/
def S : Finset (Word 4 3) :=
  Finset.univ.filter (fun w =>
    (Finset.univ.filter (fun i => w i = 0)).card = 2 ∧
    (Finset.univ.filter (fun i => w i = 1)).card = 1 ∧
    (Finset.univ.filter (fun i => w i = 2)).card = 1)

/-- Output probability of `σ` after `n` steps from a uniform start on the pattern. -/
def outProb (n : ℕ) (σ : Word 4 3) : ℚ :=
  (∑ w ∈ S, reach n w σ) / S.card

-- the 12 words
def AABC : Word 4 3 := ![0, 0, 1, 2]
def AACB : Word 4 3 := ![0, 0, 2, 1]
def BAAC : Word 4 3 := ![1, 0, 0, 2]
def BCAA : Word 4 3 := ![1, 2, 0, 0]
def CAAB : Word 4 3 := ![2, 0, 0, 1]
def CBAA : Word 4 3 := ![2, 1, 0, 0]
def ABAC : Word 4 3 := ![0, 1, 0, 2]
def ABCA : Word 4 3 := ![0, 1, 2, 0]
def ACAB : Word 4 3 := ![0, 2, 0, 1]
def ACBA : Word 4 3 := ![0, 2, 1, 0]
def BACA : Word 4 3 := ![1, 0, 2, 0]
def CABA : Word 4 3 := ![2, 0, 1, 0]

def Slist : List (Word 4 3) :=
  [AABC, AACB, BAAC, BCAA, CAAB, CBAA, ABAC, ABCA, ACAB, ACBA, BACA, CABA]

set_option maxRecDepth 100000 in
theorem S_eq : S = Slist.toFinset := by decide


/-- The six repeat-free words of the pattern. -/
def Glist : List (Word 4 3) := [ABAC, ABCA, ACAB, ACBA, BACA, CABA]

/-- Absorption probabilities from each bad word into `ABAC, ABCA, ACAB, ACBA, BACA, CABA`
(found by solving the first-step equations; verified below). -/
def tab (u : Word 4 3) : List ℚ :=
  if u = AABC then [19/56, 0, 1/56, 2/7, 5/56, 15/56]
  else if u = AACB then [1/56, 2/7, 19/56, 0, 15/56, 5/56]
  else if u = BAAC then [5/14, 0, 1/14, 1/7, 5/14, 1/14]
  else if u = BCAA then [5/56, 0, 15/56, 2/7, 19/56, 1/56]
  else if u = CAAB then [1/14, 1/7, 5/14, 0, 1/14, 5/14]
  else if u = CBAA then [15/56, 2/7, 5/56, 0, 1/56, 19/56]
  else [0, 0, 0, 0, 0, 0]

/-- Candidate absorption probability `a(u, σ)`. -/
def a (u σ : Word 4 3) : ℚ :=
  if choices u = [] then (if u = σ then 1 else 0)
  else (((Glist.zip (tab u)).filter (fun p => p.1 = σ)).map (fun p => p.2)).sum

/-- Average of `f` over the choices of one step. -/
def avg (w : Word 4 3) (f : Word 4 3 → ℚ) : ℚ :=
  ((choices w).map (fun c => f (next w c))).sum / (choices w).length

theorem closed : ∀ w ∈ Slist, ∀ c ∈ choices w, next w c ∈ Slist := by decide

theorem good_in_G : ∀ w ∈ Slist, choices w = [] → w ∈ Glist := by decide

theorem harmonic_G : ∀ w ∈ Slist, choices w ≠ [] → ∀ σ ∈ Glist,
    a w σ = avg w (fun u => a u σ) := by decide +kernel

theorem a_bounds_G : ∀ w ∈ Slist, ∀ σ ∈ Glist, 0 ≤ a w σ ∧ a w σ ≤ 1 := by decide +kernel

theorem bad_frac : ∀ w ∈ Slist, 4 * ((choices w).filter (fun c => choices (next w c) ≠ [])).length
    ≤ 3 * (choices w).length := by decide

theorem final_G : ∀ σ ∈ Glist, (Slist.map (fun w => a w σ)).sum / 12 =
    if σ = ABCA ∨ σ = ACBA then 1/7 else 5/28 := by decide +kernel

theorem Slist_nodup : Slist.Nodup := by decide

theorem Glist_sub : ∀ σ ∈ Glist, σ ∈ Slist := by decide

/-! ### From the finite facts to all targets `σ` -/

theorem a_zero {u σ : Word 4 3} (hu : u ∈ Slist) (hσ : σ ∉ Glist) : a u σ = 0 := by
  unfold a
  split_ifs with h h'
  · subst h'; exact absurd (good_in_G u hu h) hσ
  · rfl
  · apply List.sum_eq_zero
    intro x hx
    simp only [List.mem_map, List.mem_filter, decide_eq_true_eq] at hx
    obtain ⟨p, ⟨hp, hpσ⟩, rfl⟩ := hx
    exact absurd (hpσ ▸ List.of_mem_zip hp).1 hσ

theorem harmonic {w : Word 4 3} (hw : w ∈ Slist) (hb : choices w ≠ []) (σ : Word 4 3) :
    a w σ = avg w (fun u => a u σ) := by
  by_cases hσ : σ ∈ Glist
  · exact harmonic_G w hw hb σ hσ
  · rw [a_zero hw hσ, avg, List.sum_eq_zero, zero_div]
    intro x hx
    simp only [List.mem_map] at hx
    obtain ⟨c, hc, rfl⟩ := hx
    exact a_zero (closed w hw c hc) hσ

theorem a_bounds {u : Word 4 3} (hu : u ∈ Slist) (σ : Word 4 3) : 0 ≤ a u σ ∧ a u σ ≤ 1 := by
  by_cases hσ : σ ∈ Glist
  · exact a_bounds_G u hu σ hσ
  · rw [a_zero hu hσ]; norm_num

theorem reach_good {w σ : Word 4 3} (h : choices w = []) (n : ℕ) :
    reach n w σ = if w = σ then 1 else 0 := by
  cases n <;> simp [reach, h]

/-- Sum bound used for one step. -/
theorem list_bound {α : Type*} (l : List α) (f g : α → ℚ) (p : α → Prop) [DecidablePred p]
    (r : ℚ) (h : ∀ x ∈ l, |f x - g x| ≤ if p x then r else 0) :
    |(l.map f).sum - (l.map g).sum| ≤ (l.filter (fun x => decide (p x))).length * r := by
  induction l with
  | nil => simp
  | cons x l ih =>
    have hx := h x (by simp)
    have hl := ih (fun y hy => h y (by simp [hy]))
    simp only [List.map_cons, List.sum_cons, List.filter_cons]
    have e : f x + (l.map f).sum - (g x + (l.map g).sum)
        = (f x - g x) + ((l.map f).sum - (l.map g).sum) := by ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    by_cases hp : p x
    · simp only [hp, ite_true, decide_true, List.length_cons] at hx ⊢
      push_cast; linarith
    · simp only [hp, ite_false, decide_false, Bool.false_eq_true] at hx ⊢
      linarith

/-- Geometric convergence of `reach n w σ` to `a w σ`. -/
theorem reach_close : ∀ n : ℕ, ∀ w ∈ Slist, ∀ σ : Word 4 3,
    |reach n w σ - a w σ| ≤ (3/4 : ℚ) ^ n := by
  intro n
  induction n with
  | zero =>
    intro w hw σ
    obtain ⟨h0, h1⟩ := a_bounds hw σ
    simp only [reach, pow_zero]
    rw [abs_le]
    split_ifs <;> constructor <;> linarith
  | succ n ih =>
    intro w hw σ
    by_cases hb : choices w = []
    · rw [reach_good hb, a, if_pos hb, sub_self, abs_zero]; positivity
    · have hlen : (0 : ℚ) < (choices w).length := by
        exact_mod_cast List.length_pos_of_ne_nil hb
      rw [harmonic hw hb σ, avg]
      simp only [reach, if_neg hb]
      rw [← sub_div, abs_div, abs_of_pos hlen, div_le_iff₀ hlen]
      have key := list_bound (choices w) (fun c => reach n (next w c) σ)
        (fun c => a (next w c) σ) (fun c => choices (next w c) ≠ []) ((3/4 : ℚ) ^ n)
        (by
          intro c hc
          have hc' := closed w hw c hc
          split_ifs with hg
          · exact ih _ hc' σ
          · simp only [ne_eq, not_not] at hg
            rw [reach_good hg, a, if_pos hg, sub_self, abs_zero])
      refine key.trans ?_
      have hf := bad_frac w hw
      have hf' : (4 : ℚ) * ((choices w).filter (fun c => decide (choices (next w c) ≠ []))).length
          ≤ 3 * (choices w).length := by exact_mod_cast hf
      have hp : (0 : ℚ) ≤ (3/4 : ℚ) ^ n := by positivity
      rw [pow_succ]
      nlinarith

/-- The limit distribution: `a` averaged over the uniform start. -/
def mu (σ : Word 4 3) : ℚ := (Slist.map (fun w => a w σ)).sum / 12

theorem outProb_close (n : ℕ) (σ : Word 4 3) : |outProb n σ - mu σ| ≤ (3/4 : ℚ) ^ n := by
  have hcard : S.card = 12 := by rw [S_eq, List.toFinset_card_of_nodup Slist_nodup]; rfl
  rw [outProb, mu, hcard, S_eq, List.sum_toFinset _ Slist_nodup]
  push_cast
  rw [← sub_div, abs_div, abs_of_pos (by norm_num : (0 : ℚ) < 12), div_le_iff₀ (by norm_num)]
  have key := list_bound Slist (fun w => reach n w σ) (fun w => a w σ) (fun _ => True)
    ((3/4 : ℚ) ^ n) (by
      intro w hw; simp only [ite_true]; exact reach_close n w hw σ)
  refine key.trans (le_of_eq ?_)
  simp [Slist]; ring

theorem outProb_tendsto (σ : Word 4 3) :
    Tendsto (fun n => outProb n σ) atTop (𝓝 (mu σ)) := by
  have h0 : Tendsto (fun n : ℕ => (3/4 : ℚ) ^ n) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 h0 ε hε
  refine ⟨N, fun n hn => ?_⟩
  have h := hN n hn
  rw [Rat.dist_eq] at h ⊢
  have hc : ((|outProb n σ - mu σ| : ℚ) : ℝ) ≤ (((3/4 : ℚ) ^ n : ℚ) : ℝ) := by
    exact_mod_cast outProb_close n σ
  push_cast at h hc ⊢
  rw [sub_zero, abs_of_nonneg (by positivity)] at h
  linarith

/-- Uniform distribution on the repeat-free words of the pattern. -/
def unif (σ : Word 4 3) : ℚ :=
  if σ ∈ S ∧ choices σ = [] then 1 / (S.filter (fun w => choices w = [])).card else 0

theorem tv_value : (1/2 : ℚ) * ∑ σ ∈ S, |mu σ - unif σ| = 1/21 := by
  have hc : (S.filter (fun w => choices w = [])).card = 6 := by rw [S_eq]; decide
  have hu : ∀ σ ∈ Slist, unif σ = if choices σ = [] then 1/6 else 0 := by
    intro σ hσ
    have : σ ∈ S := by rw [S_eq]; exact List.mem_toFinset.mpr hσ
    simp [unif, hc, this]
  rw [S_eq, List.sum_toFinset _ Slist_nodup, List.map_congr_left (fun σ hσ => by rw [hu σ hσ])]
  decide +kernel

/-- **Proposition 3.** For the pattern `(2,1,1)`, local fix started from a uniform word outputs
`ABAC, ACAB, BACA, CABA` with probability `5/28` each and `ABCA, ACBA` with probability `1/7`
each (as limits of the `n`-step output probabilities, i.e. absorption probabilities), every other
word with probability `0`, and the variation distance from the uniform distribution on the six
repeat-free words is `1/21`. -/
theorem prop3 : ∃ μ : Word 4 3 → ℚ,
    (∀ σ, Tendsto (fun n => outProb n σ) atTop (𝓝 (μ σ))) ∧
    μ ABAC = 5/28 ∧ μ ACAB = 5/28 ∧ μ BACA = 5/28 ∧ μ CABA = 5/28 ∧
    μ ABCA = 1/7 ∧ μ ACBA = 1/7 ∧
    (∀ σ ∉ Glist, μ σ = 0) ∧
    (1/2 : ℚ) * ∑ σ ∈ S, |μ σ - unif σ| = 1/21 := by
  refine ⟨mu, outProb_tendsto, ?_, ?_, ?_, ?_, ?_, ?_, ?_, tv_value⟩
  · have h := final_G ABAC (by decide); rw [if_neg (by decide)] at h; exact h
  · have h := final_G ACAB (by decide); rw [if_neg (by decide)] at h; exact h
  · have h := final_G BACA (by decide); rw [if_neg (by decide)] at h; exact h
  · have h := final_G CABA (by decide); rw [if_neg (by decide)] at h; exact h
  · have h := final_G ABCA (by decide); rw [if_pos (by decide)] at h; exact h
  · have h := final_G ACBA (by decide); rw [if_pos (by decide)] at h; exact h
  · intro σ hσ
    rw [mu, List.sum_eq_zero, zero_div]
    intro x hx
    simp only [List.mem_map] at hx
    obtain ⟨w, hw, rfl⟩ := hx
    exact a_zero hw hσ

end Prop3
