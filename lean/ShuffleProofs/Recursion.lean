import Mathlib

/-!
# Lemma 1 and the counting recursion (1), Section 3.2

Words are `List ℕ`; artist `a` is the letter `a`.
-/

namespace Recursion

open Finset

/-- Number of repeats of `p? ++ w`, where `p?` is an optional letter in front. -/
def repsFrom : Option ℕ → List ℕ → ℕ
  | _, [] => 0
  | p, a :: l => (if p = some a then 1 else 0) + repsFrom (some a) l

/-- Number of repeats (adjacent equal pairs) of a word. -/
def reps (w : List ℕ) : ℕ := repsFrom none w

/-- Insertion of new letter `c` into `u` by a gap vector `ms`: `ms[g]` copies of `c` go into
gap `g` (gap 0 is the front, gap `u.length` the end). The nonzero entries of `ms` are the blocks. -/
def ins (c : ℕ) : List ℕ → List ℕ → List ℕ
  | [], _ => []
  | m :: _, [] => List.replicate m c
  | m :: ms, a :: u => List.replicate m c ++ a :: ins c ms u

/-- Bad-gap flags of `p? ++ u`, one per gap of `u`: gap `g` is bad iff its two neighbours are
equal. The end gap is always good; the front gap is good when `p? = none`. -/
def flags : Option ℕ → List ℕ → List Bool
  | _, [] => [false]
  | p, a :: u => decide (p = some a) :: flags (some a) u

/-- Number of blocks put into bad gaps. -/
def hits : List Bool → List ℕ → ℕ
  | b :: bs, m :: ms => (if b ∧ 0 < m then 1 else 0) + hits bs ms
  | _, _ => 0

/-- Number of blocks (nonzero entries of the gap vector). -/
def nblocks (ms : List ℕ) : ℕ := ms.countP (0 < ·)

lemma repsFrom_rep_cons {c a : ℕ} (hac : a ≠ c) (l : List ℕ) :
    ∀ m, repsFrom (some c) (List.replicate m c ++ a :: l) = m + repsFrom (some a) l := by
  intro m
  induction m with
  | zero => simp [repsFrom, Ne.symm hac]
  | succ m ih =>
    rw [List.replicate_succ, List.cons_append, repsFrom, ih]; simp; omega

lemma repsFrom_rep {c : ℕ} : ∀ m, repsFrom (some c) (List.replicate m c) = m := by
  intro m
  induction m with
  | zero => simp [repsFrom]
  | succ m ih => rw [List.replicate_succ, repsFrom, ih]; simp; omega

/-- General form of the repeat count in Lemma 1. -/
lemma reps_ins_gen (c : ℕ) :
    ∀ (u : List ℕ) (p : Option ℕ) (ms : List ℕ), c ∉ u → p ≠ some c →
      ms.length = u.length + 1 →
      repsFrom p (ins c ms u) + hits (flags p u) ms + nblocks ms
        = repsFrom p u + ms.sum := by
  intro u
  induction u with
  | nil =>
    intro p ms _ hp hlen
    match ms, hlen with
    | [m], _ =>
      cases m with
      | zero => simp [ins, repsFrom, flags, hits, nblocks]
      | succ m =>
        simp only [ins, flags, hits, nblocks, List.replicate_succ, repsFrom, repsFrom_rep]
        simp [hp]
  | cons a u ih =>
    intro p ms hc hp hlen
    match ms, hlen with
    | m :: ms, hlen =>
      have hac : a ≠ c := fun h => hc (h ▸ List.mem_cons_self ..)
      have hcu : c ∉ u := fun h => hc (List.mem_cons_of_mem _ h)
      have hlen' : ms.length = u.length + 1 := by simpa using hlen
      have ih' := ih (some a) ms hcu (by simpa using hac) hlen'
      cases m with
      | zero =>
        simp only [ins, List.replicate_zero, List.nil_append, flags, hits, nblocks,
          repsFrom, List.sum_cons] at ih' ⊢
        simp at ih' ⊢
        omega
      | succ m =>
        simp only [ins, List.replicate_succ, List.cons_append, flags, hits, nblocks,
          repsFrom, List.sum_cons, repsFrom_rep_cons hac] at ih' ⊢
        simp [hp] at ih' ⊢
        omega

lemma count_flags : ∀ (u : List ℕ) (p : Option ℕ), (flags p u).count true = repsFrom p u := by
  intro u
  induction u with
  | nil => intro p; simp [flags, repsFrom]
  | cons a u ih =>
    intro p; simp only [flags, repsFrom, List.count_cons, ih]; split_ifs <;> simp_all <;> omega

lemma hits_le_count : ∀ (bs : List Bool) (ms : List ℕ), hits bs ms ≤ bs.count true := by
  intro bs
  induction bs with
  | nil => intro ms; cases ms <;> simp [hits]
  | cons b bs ih =>
    intro ms
    cases ms with
    | nil => simp [hits]
    | cons m ms =>
      have := ih ms
      have e : hits (b :: bs) (m :: ms) ≤ hits bs ms + (if b = true then 1 else 0) := by
        rw [hits]; cases b <;> simp; split_ifs <;> omega
      have e2 : (b :: bs).count true = bs.count true + (if b = true then 1 else 0) := by
        cases b <;> simp
      rw [e2]; omega

lemma hits_le_nblocks : ∀ (bs : List Bool) (ms : List ℕ), hits bs ms ≤ nblocks ms := by
  intro bs
  induction bs with
  | nil => intro ms; cases ms <;> simp [hits, nblocks]
  | cons b bs ih =>
    intro ms
    cases ms with
    | nil => simp [hits]
    | cons m ms =>
      have := ih ms; simp only [nblocks] at this
      simp only [hits, nblocks, List.countP_cons]; split_ifs <;> simp_all <;> omega

lemma nblocks_le_sum : ∀ (ms : List ℕ), nblocks ms ≤ ms.sum := by
  intro ms
  induction ms with
  | nil => simp [nblocks]
  | cons m ms ih => simp only [nblocks] at ih ⊢; simp [List.countP_cons]; split_ifs <;> omega

/-- **Lemma 1, repeat count.** Insert the new letter `c` (not in `u`) into a word `u` with
`j = reps u` repeats, using `k` blocks of total size `n`, `i` of them into bad gaps. The new word
has `j - i + (n - k)` repeats. -/
theorem lemma1_reps (c : ℕ) (u ms : List ℕ) (hc : c ∉ u) (hlen : ms.length = u.length + 1) :
    reps (ins c ms u) = reps u - hits (flags none u) ms + (ms.sum - nblocks ms) := by
  have h := reps_ins_gen c u none ms hc (by simp) hlen
  have h1 := hits_le_count (flags none u) ms
  rw [count_flags] at h1
  have h2 := nblocks_le_sum ms
  unfold reps; omega

/-- The number of bad gaps of `u` is its number of repeats. -/
theorem bad_gaps_eq_reps (u : List ℕ) : (flags none u).count true = reps u := count_flags u none

/-! ## Lemma 1, uniqueness: insertions are recovered from the new word -/

lemma ins_nil_len {c : ℕ} {ms : List ℕ} (h : ms.length = 1) :
    ∃ m, ms = [m] ∧ ins c ms [] = List.replicate m c := by
  match ms, h with
  | [m], _ => exact ⟨m, rfl, rfl⟩

lemma count_ins (c : ℕ) :
    ∀ (u ms : List ℕ), ms.length = u.length + 1 →
      ∀ a, (ins c ms u).count a = u.count a + if a = c then ms.sum else 0 := by
  intro u
  induction u with
  | nil =>
    intro ms h a
    match ms, h with
    | [m], _ => simp [ins, List.count_replicate]; split_ifs <;> simp_all
  | cons x u ih =>
    intro ms h a
    match ms, h with
    | m :: ms, h =>
      have h' : ms.length = u.length + 1 := by simpa using h
      simp only [ins, List.count_append, List.count_cons, ih ms h' a, List.count_replicate,
        List.sum_cons]
      split_ifs <;> simp_all <;> omega

lemma length_ins (c : ℕ) :
    ∀ (u ms : List ℕ), ms.length = u.length + 1 → (ins c ms u).length = u.length + ms.sum := by
  intro u
  induction u with
  | nil =>
    intro ms h
    match ms, h with
    | [m], _ => simp [ins]
  | cons x u ih =>
    intro ms h
    match ms, h with
    | m :: ms, h =>
      have h' : ms.length = u.length + 1 := by simpa using h
      simp only [ins, List.length_append, List.length_replicate, List.length_cons, ih ms h',
        List.sum_cons]
      omega

lemma filter_ins (c : ℕ) :
    ∀ (u ms : List ℕ), c ∉ u → ms.length = u.length + 1 →
      (ins c ms u).filter (fun x => x ≠ c) = u := by
  intro u
  induction u with
  | nil =>
    intro ms _ h
    match ms, h with
    | [m], _ => simp [ins]
  | cons x u ih =>
    intro ms hc h
    match ms, h with
    | m :: ms, h =>
      have h' : ms.length = u.length + 1 := by simpa using h
      have hxc : x ≠ c := fun e => hc (e ▸ List.mem_cons_self ..)
      have hcu : c ∉ u := fun e => hc (List.mem_cons_of_mem _ e)
      have := ih ms hcu h'
      simp at this
      simp [ins, List.filter_append, hxc]
      simpa using this

lemma rep_cons_inj {c a b : ℕ} (ha : a ≠ c) (hb : b ≠ c) :
    ∀ (m m' : ℕ) (X Y : List ℕ), List.replicate m c ++ a :: X = List.replicate m' c ++ b :: Y →
      m = m' ∧ a = b ∧ X = Y := by
  intro m
  induction m with
  | zero =>
    intro m' X Y h
    cases m' with
    | zero => simp_all
    | succ m' => simp [List.replicate_succ] at h; exact absurd h.1 ha
  | succ m ih =>
    intro m' X Y h
    cases m' with
    | zero => simp [List.replicate_succ] at h; exact absurd h.1.symm hb
    | succ m' =>
      simp only [List.replicate_succ, List.cons_append, List.cons.injEq, true_and] at h
      have := ih m' X Y h; exact ⟨by omega, this.2⟩

lemma ins_inj (c : ℕ) :
    ∀ (u ms ms' : List ℕ), c ∉ u → ms.length = u.length + 1 → ms'.length = u.length + 1 →
      ins c ms u = ins c ms' u → ms = ms' := by
  intro u
  induction u with
  | nil =>
    intro ms ms' _ h h' e
    match ms, ms', h, h' with
    | [m], [m'], _, _ =>
      have := congrArg List.length e; simp [ins] at this; simp [this]
  | cons x u ih =>
    intro ms ms' hc h h' e
    match ms, ms', h, h' with
    | m :: ms, m' :: ms', h, h' =>
      have hxc : x ≠ c := fun e => hc (e ▸ List.mem_cons_self ..)
      have hcu : c ∉ u := fun e => hc (List.mem_cons_of_mem _ e)
      simp only [ins] at e
      obtain ⟨h1, -, h3⟩ := rep_cons_inj hxc hxc m m' _ _ e
      rw [h1, ih ms ms' hcu (by simpa using h) (by simpa using h') h3]

lemma ins_succ_head (c m : ℕ) (ms : List ℕ) :
    ∀ v : List ℕ, ins c ((m + 1) :: ms) v = c :: ins c (m :: ms) v := by
  intro v; cases v <;> simp [ins, List.replicate_succ]

lemma exists_ins (c : ℕ) :
    ∀ w : List ℕ, ∃ ms : List ℕ, ms.length = (w.filter (fun x => x ≠ c)).length + 1 ∧
      ins c ms (w.filter (fun x => x ≠ c)) = w := by
  intro w
  induction w with
  | nil => exact ⟨[0], by simp, by simp [ins]⟩
  | cons x w ih =>
    obtain ⟨ms, hlen, hw⟩ := ih
    by_cases hx : x = c
    · subst hx
      match ms, hlen, hw with
      | m :: ms, hlen, hw =>
        refine ⟨(m + 1) :: ms, by simpa using hlen, ?_⟩
        simp only [List.filter_cons, ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true,
          ite_false]
        rw [ins_succ_head, hw]
    · refine ⟨0 :: ms, by simp [hx, hlen], ?_⟩
      simp at hw
      simpa [hx, ins] using hw

/-! ## Gap vectors -/

/-- Gap vectors: lists of length `len` with sum `n`. -/
def gv : ℕ → ℕ → Finset (List ℕ)
  | 0, n => if n = 0 then {[]} else ∅
  | len + 1, n => (antidiagonal n).biUnion fun p => (gv len p.2).image (p.1 :: ·)

lemma mem_gv : ∀ (len n : ℕ) (ms : List ℕ), ms ∈ gv len n ↔ ms.length = len ∧ ms.sum = n := by
  intro len
  induction len with
  | zero =>
    intro n ms
    unfold gv; split_ifs with h <;> cases ms <;> simp_all [eq_comm]
  | succ len ih =>
    intro n ms
    simp only [gv, mem_biUnion, HasAntidiagonal.mem_antidiagonal, mem_image, ih]
    constructor
    · rintro ⟨⟨a, b⟩, hab, ms', ⟨h1, h2⟩, rfl⟩
      simp_all
    · intro ⟨h1, h2⟩
      match ms, h1 with
      | m :: ms', h1 => exact ⟨⟨m, ms'.sum⟩, by simpa using h2, ms', ⟨by simpa using h1, rfl⟩, rfl⟩

lemma card_filter_gv_succ (len n : ℕ) (Q : List ℕ → Prop) [DecidablePred Q] :
    ((gv (len + 1) n).filter Q).card
      = ∑ p ∈ antidiagonal n, ((gv len p.2).filter (fun ms => Q (p.1 :: ms))).card := by
  rw [gv, filter_biUnion, card_biUnion]
  · refine sum_congr rfl fun p _ => ?_
    rw [filter_image, card_image_of_injective _ (fun x y h => by simpa using h)]
  · intro p _ p' _ hne
    simp only [Function.onFun]
    rw [disjoint_left]
    intro x hx hx'
    simp only [mem_filter, mem_image] at hx hx'
    obtain ⟨⟨y, hy, rfl⟩, -⟩ := hx
    obtain ⟨⟨y', hy', e⟩, -⟩ := hx'
    simp only [List.cons.injEq] at e
    rw [mem_gv] at hy hy'
    have hp := HasAntidiagonal.mem_antidiagonal.mp ‹p ∈ _›
    have hp' := HasAntidiagonal.mem_antidiagonal.mp ‹p' ∈ _›
    apply hne
    have : p.2 = p'.2 := by rw [← hy.2, ← hy'.2, e.2]
    ext <;> omega

/-! ## Counting gap vectors by blocks and bad blocks -/

/-- Compositions of `n` into `k` positive parts: `C(n-1, k-1)` for `n, k ≥ 1`. -/
def comp : ℕ → ℕ → ℕ
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | _ + 1, 0 => 0
  | n + 1, k + 1 => n.choose k

lemma comp_rec (K : ℕ) : ∀ n, ∑ c ∈ range (n + 1), comp c K = comp (n + 1) (K + 1) := by
  intro n
  induction n with
  | zero => cases K <;> simp [comp]
  | succ n ih =>
    rw [sum_range_succ, ih]
    cases K with
    | zero => simp [comp]
    | succ K => simp [comp, Nat.choose_succ_succ]; ring

/-- `C(T, i) C(F, k - i)`, zero when `i > k`. -/
def P (T F k i : ℕ) : ℕ := if i ≤ k then T.choose i * F.choose (k - i) else 0

lemma P_true (T F k i : ℕ) :
    P (T + 1) F k i = P T F k i + if 1 ≤ i ∧ 1 ≤ k then P T F (k - 1) (i - 1) else 0 := by
  unfold P
  rcases Nat.eq_zero_or_pos i with rfl | hi
  · simp
  · obtain ⟨i, rfl⟩ : ∃ i', i = i' + 1 := ⟨i - 1, by omega⟩
    by_cases hk : i + 1 ≤ k
    · obtain ⟨k, rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      have e1 : k + 1 - (i + 1) = k - i := by omega
      have e2 : k + 1 - 1 = k := by omega
      have e3 : i + 1 - 1 = i := by omega
      rw [if_pos hk, if_pos hk, if_pos ⟨by omega, by omega⟩, e2, e3, if_pos (by omega : i ≤ k), e1,
        Nat.choose_succ_succ']
      ring
    · rw [if_neg hk, if_neg hk]
      split_ifs with h1 h2
      · omega
      · rfl
      · rfl

lemma P_false (T F k i : ℕ) :
    P T (F + 1) k i = P T F k i + if 1 ≤ k then P T F (k - 1) i else 0 := by
  unfold P
  by_cases hk : i + 1 ≤ k
  · obtain ⟨d, rfl⟩ : ∃ d, k = i + d + 1 := ⟨k - i - 1, by omega⟩
    simp only [show i ≤ i + d + 1 from by omega, if_true, show 1 ≤ i + d + 1 from by omega,
      show i + d + 1 - 1 = i + d from by omega, show i ≤ i + d from by omega,
      show i + d + 1 - i = d + 1 from by omega, show i + d - i = d from by omega,
      Nat.choose_succ_succ]
    ring
  · by_cases hik : i = k
    · subst hik
      rw [if_pos le_rfl, if_pos le_rfl, Nat.sub_self]
      by_cases h1 : 1 ≤ i
      · rw [if_pos h1, if_neg (by omega)]; simp
      · rw [if_neg h1]; simp
    · rw [if_neg (by omega), if_neg (by omega)]
      by_cases h1 : 1 ≤ k
      · rw [if_pos h1, if_neg (by omega)]
      · rw [if_neg h1]

/-- Number of gap vectors (gap flags `fl`, total `n`) with `k` blocks, `i` of them bad. -/
def H (fl : List Bool) (n k i : ℕ) : ℕ :=
  ((gv fl.length n).filter (fun ms => nblocks ms = k ∧ hits fl ms = i)).card

lemma H_eq : ∀ (fl : List Bool) (n k i : ℕ),
    H fl n k i = comp n k * P (fl.count true) (fl.count false) k i := by
  intro fl
  induction fl with
  | nil =>
    intro n k i
    unfold H
    simp only [List.length_nil, gv]
    rcases n with _ | n
    · rw [if_pos rfl, filter_singleton]
      rcases k with _ | k <;> rcases i with _ | i <;> simp [nblocks, hits, comp, P]
    · rw [if_neg (by omega)]
      rcases k with _ | k
      · simp [comp]
      · simp only [filter_empty, card_empty, comp, P, List.count_nil]
        split_ifs with h
        · rcases i with _ | i <;> simp
        · simp
  | cons b fl ih =>
    intro n k i
    unfold H
    rw [List.length_cons, card_filter_gv_succ]
    -- split off the head gap
    have key : ∀ p ∈ antidiagonal n,
        ((gv fl.length p.2).filter
          (fun ms => nblocks (p.1 :: ms) = k ∧ hits (b :: fl) (p.1 :: ms) = i)).card
        = if p.1 = 0 then H fl p.2 k i
          else if 1 ≤ k ∧ (if b then 1 else 0) ≤ i
            then H fl p.2 (k - 1) (i - if b then 1 else 0) else 0 := by
      intro p _
      unfold H
      by_cases h0 : p.1 = 0
      · rw [if_pos h0]; congr 1; apply filter_congr; intro ms _
        simp [nblocks, hits, h0, List.countP_cons]
      · rw [if_neg h0]
        have hp : 0 < p.1 := Nat.pos_of_ne_zero h0
        have e1 : ∀ ms, nblocks (p.1 :: ms) = nblocks ms + 1 := by
          intro ms; simp [nblocks, List.countP_cons, hp]
        have e2 : ∀ ms, hits (b :: fl) (p.1 :: ms) = (if b = true then 1 else 0) + hits fl ms := by
          intro ms; cases b <;> simp [hits, hp]
        simp only [e1, e2]
        generalize (if b = true then 1 else 0) = e
        split_ifs with h1
        · congr 1; apply filter_congr; intro ms _; omega
        · rw [card_eq_zero, filter_eq_empty_iff]; intro ms _; omega
    rw [sum_congr rfl key]
    have hT : (b :: fl).count true = fl.count true + (if b then 1 else 0) := by cases b <;> simp
    have hF : (b :: fl).count false = fl.count false + (if b then 0 else 1) := by cases b <;> simp
    cases n with
    | zero =>
      simp only [Finset.Nat.antidiagonal_zero, sum_singleton, if_true, ih]
      rcases k with _ | k
      · simp only [P, comp]; split_ifs <;> simp_all
      · simp [comp]
    | succ n =>
      rw [Finset.Nat.sum_antidiagonal_succ]
      simp only [if_true, Nat.succ_ne_zero, if_false, ih]
      rw [hT, hF]
      by_cases hk : 1 ≤ k
      · obtain ⟨k, rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
        have hsum : ∑ p ∈ antidiagonal n, comp p.2 k = comp (n + 1) (k + 1) := by
          rw [← comp_rec, Finset.Nat.sum_antidiagonal_eq_sum_range_succ (fun _ b => comp b k)]
          exact sum_range_reflect (fun c => comp c k) (n + 1)
        cases b
        · simp only [if_false, Bool.false_eq_true, Nat.add_zero, zero_le, and_true, hk,
            if_true, Nat.sub_zero, ← sum_mul, hsum, P_false]
          simp
          rw [hsum]; ring
        · by_cases hi : 1 ≤ i
          · simp only [if_true, hk, hi, and_self, ← sum_mul, hsum, P_true]
            simp
            rw [hsum]; ring
          · simp only [if_true, P_true, hi, false_and, and_false, if_false, sum_const_zero,
              Nat.add_zero]
      · have : k = 0 := by omega
        subst this
        simp [comp]

/-! ## The count table and the recursion (1) -/

/-- `c_{t+1}(j,k,i) = C(n-1,k-1) C(j,i) C(L+1-j,k-i)` with `L = L_t`, `n = n_{t+1}`. -/
def cc (L n j k i : ℕ) : ℕ := (n - 1).choose (k - 1) * j.choose i * (L + 1 - j).choose (k - i)

/-- The count table on the reversed pattern `[n_t, ..., n_1]`, by the recursion (1):
`D_{t+1}(j') = ∑_{j-i+n_{t+1}-k=j'} D_t(j) c_{t+1}(j,k,i)` over `1 ≤ k ≤ n_{t+1}`,
`0 ≤ i ≤ min(j,k)` and `0 ≤ j ≤ L_t`, starting from `D_0(0) = 1`. -/
def Drev : List ℕ → ℕ → ℕ
  | [], j => if j = 0 then 1 else 0
  | n :: rs, j' => ∑ j ∈ range (rs.sum + 1), ∑ k ∈ Icc 1 n, ∑ i ∈ range (min j k + 1),
      if j - i + (n - k) = j' then Drev rs j * cc rs.sum n j k i else 0

/-- `D ns j = D_t(j)` for the pattern `ns = [n_1, ..., n_t]` (artist `a` has `ns[a]` songs). -/
def D (ns : List ℕ) (j : ℕ) : ℕ := Drev ns.reverse j

/-- All words on the reversed pattern, built by insertions (used as a finite carrier). -/
def wR : List ℕ → Finset (List ℕ)
  | [] => {[]}
  | n :: rs => (wR rs).biUnion fun u => (gv (u.length + 1) n).image fun ms => ins rs.length ms u

lemma getD_ge (l : List ℕ) (a : ℕ) (h : l.length ≤ a) : l.getD a 0 = 0 := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_none h]

lemma getD_snoc (l : List ℕ) (n a : ℕ) :
    (l ++ [n]).getD a 0 = if a = l.length then n else l.getD a 0 := by
  rcases lt_trichotomy a l.length with h | h | h
  · simp [List.getD_eq_getElem?_getD, List.getElem?_append_left h, h.ne]
  · subst h; simp [List.getD_eq_getElem?_getD]
  · rw [if_neg h.ne', getD_ge l a h.le, List.getD_eq_getElem?_getD, List.getElem?_eq_none]
    · rfl
    · simp; omega

lemma count_filter_ne (w : List ℕ) (c a : ℕ) :
    (w.filter (fun x => x ≠ c)).count a = if a = c then 0 else w.count a := by
  split_ifs with h
  · subst h; rw [List.count_eq_zero]; simp
  · exact List.count_filter (by simpa using h)

lemma mem_wR : ∀ (rs : List ℕ) (w : List ℕ), w ∈ wR rs ↔ ∀ a, w.count a = rs.reverse.getD a 0 := by
  intro rs
  induction rs with
  | nil =>
    intro w
    simp only [wR, mem_singleton, List.reverse_nil, List.getD_nil]
    constructor
    · rintro rfl a; simp
    · intro h
      cases w with
      | nil => rfl
      | cons x w => have := h x; simp at this
  | cons n rs ih =>
    intro w
    have hlen : rs.reverse.length = rs.length := List.length_reverse
    simp only [wR, mem_biUnion, mem_image, List.reverse_cons, getD_snoc, hlen]
    constructor
    · rintro ⟨u, hu, ms, hms, rfl⟩ a
      rw [mem_gv] at hms
      rw [ih] at hu
      rw [count_ins _ u ms hms.1, hu, hms.2]
      split_ifs with h
      · subst h; rw [getD_ge _ _ (by simp)]; simp
      · simp
    · intro h
      refine ⟨w.filter (fun x => x ≠ rs.length), ?_, ?_⟩
      · rw [ih]; intro a
        rw [count_filter_ne, h]
        split_ifs with h1
        · rw [getD_ge _ _ (by simp [h1])]
        · rfl
      · obtain ⟨ms, hl, hw⟩ := exists_ins rs.length w
        refine ⟨ms, ?_, hw⟩
        rw [mem_gv]
        refine ⟨hl, ?_⟩
        have := count_ins rs.length _ ms hl rs.length
        rw [hw, count_filter_ne, h] at this
        simpa using this.symm

lemma length_mem_wR : ∀ (rs : List ℕ) (w : List ℕ), w ∈ wR rs → w.length = rs.sum := by
  intro rs
  induction rs with
  | nil => intro w h; simp [wR] at h; simp [h]
  | cons n rs ih =>
    intro w h
    simp only [wR, mem_biUnion, mem_image] at h
    obtain ⟨u, hu, ms, hms, rfl⟩ := h
    rw [mem_gv] at hms
    rw [length_ins _ u ms hms.1, ih u hu, hms.2, List.sum_cons]; ring

lemma not_mem_wR (rs u : List ℕ) (hu : u ∈ wR rs) : rs.length ∉ u := by
  rw [mem_wR] at hu
  intro h
  have := hu rs.length
  rw [getD_ge _ _ (by simp)] at this
  exact (List.count_pos_iff.mpr h).ne' this

lemma repsFrom_le : ∀ (l : List ℕ) (p : Option ℕ), repsFrom p l ≤ l.length := by
  intro l
  induction l with
  | nil => intro p; simp [repsFrom]
  | cons a l ih => intro p; have := ih (some a); simp only [repsFrom, List.length_cons]; split_ifs <;> omega

lemma length_flags : ∀ (u : List ℕ) (p : Option ℕ), (flags p u).length = u.length + 1 := by
  intro u
  induction u with
  | nil => intro p; simp [flags]
  | cons a u ih => intro p; simp [flags, ih]

lemma nblocks_pos (ms : List ℕ) (h : 0 < ms.sum) : 0 < nblocks ms := by
  unfold nblocks
  rw [List.countP_pos_iff]
  by_contra hc
  push_neg at hc
  have : ms.sum = 0 := List.sum_eq_zero (fun x hx => by simpa using hc x hx)
  omega

/-- Number of ways to insert `n ≥ 1` copies of a new letter into a fixed word `u` with `j` repeats,
landing on `j'` repeats, is `∑_{j-i+n-k=j'} c(j,k,i)`; it depends on `u` only through `j`. -/
lemma card_insertions (c n j' : ℕ) (hn : 0 < n) (u : List ℕ) (hc : c ∉ u) :
    ((gv (u.length + 1) n).filter (fun ms => reps (ins c ms u) = j')).card
      = ∑ k ∈ Icc 1 n, ∑ i ∈ range (min (reps u) k + 1),
          if reps u - i + (n - k) = j' then cc u.length n (reps u) k i else 0 := by
  set fl := flags none u with hfl
  set j := reps u with hj
  have hT : fl.count true = j := count_flags u none
  have hF : fl.count false = u.length + 1 - j := by
    have h1 := List.count_true_add_count_false fl
    rw [length_flags] at h1; omega
  have hlenfl : fl.length = u.length + 1 := length_flags u none
  -- rewrite the repeat count with Lemma 1
  have e : (gv (u.length + 1) n).filter (fun ms => reps (ins c ms u) = j')
      = (gv (u.length + 1) n).filter (fun ms => j - hits fl ms + (n - nblocks ms) = j') := by
    apply filter_congr
    intro ms hms
    rw [mem_gv] at hms
    rw [lemma1_reps c u ms hc hms.1, hms.2]
  rw [e]
  rw [card_eq_sum_card_fiberwise (f := nblocks) (t := Icc 1 n)]
  swap
  · intro ms hms
    rw [mem_coe, mem_filter, mem_gv] at hms
    rw [mem_coe, mem_Icc]
    exact ⟨nblocks_pos ms (by omega), hms.1.2 ▸ nblocks_le_sum ms⟩
  refine sum_congr rfl fun k hk => ?_
  rw [mem_Icc] at hk
  rw [card_eq_sum_card_fiberwise (f := hits fl) (t := range (min j k + 1))]
  swap
  · intro ms hms
    rw [mem_coe, mem_filter, mem_filter] at hms
    rw [mem_coe, mem_range]
    have h1 := hits_le_count fl ms
    have h2 := hits_le_nblocks fl ms
    omega
  refine sum_congr rfl fun i hi => ?_
  rw [mem_range] at hi
  rw [filter_filter, filter_filter]
  split_ifs with hji
  · have : H fl n k i = cc u.length n j k i := by
      rw [H_eq, hT, hF]
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      obtain ⟨n', rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
      simp only [comp, P, cc, show i ≤ k' + 1 from by omega, if_true]
      simp; ring
    rw [← this]
    unfold H
    rw [hlenfl]
    apply congrArg card
    apply filter_congr
    intro ms _
    constructor <;> intro h <;> omega
  · rw [card_eq_zero, filter_eq_empty_iff]
    rintro ms _ ⟨⟨h0, h1⟩, h2⟩
    omega

lemma card_wR_cons (n : ℕ) (rs : List ℕ) (hn : 0 < n) (j' : ℕ) :
    ((wR (n :: rs)).filter (fun w => reps w = j')).card
      = ∑ j ∈ range (rs.sum + 1), ((wR rs).filter (fun w => reps w = j)).card *
          ∑ k ∈ Icc 1 n, ∑ i ∈ range (min j k + 1),
            if j - i + (n - k) = j' then cc rs.sum n j k i else 0 := by
  rw [wR, filter_biUnion, card_biUnion]
  · have step : ∀ u ∈ wR rs,
        ((image (fun ms => ins rs.length ms u) (gv (u.length + 1) n)).filter
          (fun w => reps w = j')).card
        = (fun j => ∑ k ∈ Icc 1 n, ∑ i ∈ range (min j k + 1),
            if j - i + (n - k) = j' then cc rs.sum n j k i else 0) (reps u) := by
      intro u hu
      have hc := not_mem_wR rs u hu
      rw [filter_image, card_image_of_injOn]
      · rw [card_insertions _ n j' hn u hc, length_mem_wR rs u hu]
      · intro x hx y hy hxy
        simp only [coe_filter, Set.mem_setOf_eq, mem_gv] at hx hy
        exact ins_inj _ u x y hc hx.1.1 hy.1.1 hxy
    rw [sum_congr rfl step]
    rw [← sum_fiberwise_of_maps_to (g := reps) (t := range (rs.sum + 1))]
    · refine sum_congr rfl fun j _ => ?_
      rw [sum_congr rfl (fun x hx => by rw [(mem_filter.mp hx).2]), sum_const, smul_eq_mul]
    · intro u hu
      rw [mem_range]
      have := repsFrom_le u none
      rw [length_mem_wR rs u hu] at this
      unfold reps; omega
  · intro u hu u' hu' hne
    simp only [Function.onFun]
    rw [disjoint_left]
    intro w hw hw'
    simp only [mem_filter, mem_image] at hw hw'
    obtain ⟨⟨ms, hms, rfl⟩, -⟩ := hw
    obtain ⟨⟨ms', hms', e⟩, -⟩ := hw'
    rw [mem_gv] at hms hms'
    apply hne
    have h1 := filter_ins _ u ms (not_mem_wR rs u hu) hms.1
    have h2 := filter_ins _ u' ms' (not_mem_wR rs u' hu') hms'.1
    rw [← h1, ← h2, e]

theorem card_wR (rs : List ℕ) (hpos : ∀ n ∈ rs, 0 < n) :
    ∀ j, ((wR rs).filter (fun w => reps w = j)).card = Drev rs j := by
  induction rs with
  | nil =>
    intro j
    simp only [wR, Drev]
    rw [filter_singleton]
    split_ifs with h1 h2 h2 <;> simp_all [reps, repsFrom]
  | cons n rs ih =>
    intro j'
    have hn : 0 < n := hpos n (List.mem_cons_self ..)
    have ih' := ih (fun m hm => hpos m (List.mem_cons_of_mem _ hm))
    rw [card_wR_cons n rs hn j', Drev]
    refine sum_congr rfl fun j _ => ?_
    rw [ih', mul_sum]
    refine sum_congr rfl fun k _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    split_ifs <;> simp

/-- **Recursion (1) counts words.** For a pattern `ns = [n_1, ..., n_t]` of positive song counts,
`D ns j` (defined by recursion (1)) is the number of words in which artist `a` appears exactly
`ns[a]` times and that have exactly `j` repeats. -/
theorem D_eq_card (ns : List ℕ) (hpos : ∀ n ∈ ns, 0 < n) (j : ℕ) :
    Set.ncard {w : List ℕ | (∀ a, w.count a = ns.getD a 0) ∧ reps w = j} = D ns j := by
  have hpos' : ∀ n ∈ ns.reverse, 0 < n := fun n hn => hpos n (List.mem_reverse.mp hn)
  rw [D, ← card_wR ns.reverse hpos' j, ← Set.ncard_coe_finset]
  congr 1
  ext w
  simp [mem_wR, List.reverse_reverse]

/-- **`D_q(0)` is the number of repeat-free words.** -/
theorem D_zero_eq_card_repeat_free (ns : List ℕ) (hpos : ∀ n ∈ ns, 0 < n) :
    Set.ncard {w : List ℕ | (∀ a, w.count a = ns.getD a 0) ∧ reps w = 0} = D ns 0 :=
  D_eq_card ns hpos 0

/-- **Lemma 1, uniqueness.** Every word `w` arises from exactly one pair (old word `u` without the
letter `c`, gap vector `ms`) by insertion; the old word is `w` with the `c`'s deleted. -/
theorem lemma1_unique (c : ℕ) (w : List ℕ) :
    ∃! p : List ℕ × List ℕ, c ∉ p.1 ∧ p.2.length = p.1.length + 1 ∧ ins c p.2 p.1 = w := by
  obtain ⟨ms, hl, hw⟩ := exists_ins c w
  refine ⟨(w.filter (fun x => x ≠ c), ms), ⟨by simp, hl, hw⟩, ?_⟩
  rintro ⟨u, ms'⟩ ⟨hu, hl', hw'⟩
  have hfu : w.filter (fun x => x ≠ c) = u := by rw [← hw']; exact filter_ins c u ms' hu hl'
  subst hfu
  simp only [Prod.mk.injEq, true_and]
  exact ins_inj c _ ms' ms hu hl' hl (hw'.trans hw.symm)

end Recursion

/-- The running example `AABC` of Section 3.1 has 6 repeat-free orders. -/
example : Recursion.D [2, 1, 1] 0 = 6 := by decide
