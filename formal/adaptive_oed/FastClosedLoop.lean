import Mathlib.Data.List.Sort
import Mathlib.Data.Nat.Pairing
import ClosedLoop

/-!
# L1 Prototype — Proved-Equivalent Fast Executable Verifiers for `ClosedLoop.lean`

Architecture strictly following GPT-6.3 Astra Consultations #13 and #17:
- Preserves ALL existing predicates in `ClosedLoop.lean` as the authoritative specifications.
- Introduces ZERO second trusted evidence representation: every fast checker is proved
  **unconditionally equal** (`Bool` / `List` equality) to its specification in `ClosedLoop.lean`.
- Key Lean 4.35 kernel finding: standard `List.mergeSort` uses `WellFounded` recursion (only
  replaced by `mergeSortTR₂` in compiled code via `@[csimp]`), so `decide +kernel` gets stuck
  on `List.mergeSort`. Likewise, 2-argument simultaneous recursion on `xs, ys` compiles via
  `WellFounded.fix`. We implement a **100% kernel-reducible structural bottom-up merge sort
  (`kMergeFuel` + `kMergeSort`)** driven strictly by `Nat.rec` fuel, with `O(N log N)` kernel
  reduction, and prove exact equivalence to:
  1. `nodupIds` via `fastNodupIds_iff` (injective `eventKey : EventId → ℕ` + Mathlib
     `List.sortedLT_iff_isChain`, `List.sortedLT_iff_nodup_and_sortedLE`, `List.Perm.nodup_iff`,
     `List.nodup_map_iff`) + `O(E)` per-channel monotonic fast path (`checkMonoIdsAux`);
  2. `sortRats` via `fastSortRats_eq_sortRats` (`O(M)` monotone fast path + `kMergeSort`);
  3. `sortTimed` via `fastSortTimed_eq_sortTimed` (`O(M)` chronological fast path + exact
     stable `kMergeSort` equality preserving equal-timestamp ordering for `noSustainedWarmingAux`);
  4. `checkZeroLoadPowerChannel` & `checkSettlementEvidenceFrom` via pre-filtering to
     `[b1Start, tEnd]` BEFORE sorting + exact `O(M)` `all (·.1 ≤ tEnd)` freshness guard;
  5. `checkTraceChain`, `checkChunkAssembly`, and compositional `fastCheckChunkAssembly_implies_global`
     binding raw chunks via `hmap : summarizeChunks chunks = some summaries`.
-/

namespace CVTL.AdaptiveOED.FastClosedLoop

open CVTL.AdaptiveOED.ObservationLedger
open CVTL.AdaptiveOED.OptimalStopping
open CVTL.AdaptiveOED.ClosedLoop

/-! ## 0. 100% Kernel-Reducible Structural Bottom-Up Merge Sort (`kMergeSort`) -/

/-- Structural-fuel stable merge (`Nat.rec` only — 100% `decide +kernel`-reducible!).
    Takes left element `x` when `le x y = true` (stable tie-breaking!). -/
def kMergeFuel {α : Type} (le : α → α → Bool) : ℕ → List α → List α → List α
  | 0, xs, ys => xs ++ ys
  | _ + 1, [], ys => ys
  | _ + 1, xs, [] => xs
  | n + 1, x :: xs, y :: ys =>
      if le x y then
        x :: kMergeFuel le n xs (y :: ys)
      else
        y :: kMergeFuel le n (x :: xs) ys

/-- Exact-fuel wrapper (`xs.length + ys.length` is always sufficient!). -/
def kMerge {α : Type} (le : α → α → Bool) (xs ys : List α) : List α :=
  kMergeFuel le (xs.length + ys.length) xs ys

private lemma kMergeFuel_eq_of_ge {α : Type} (le : α → α → Bool) :
    ∀ (n m : ℕ) (xs ys : List α),
      xs.length + ys.length ≤ n →
      xs.length + ys.length ≤ m →
      kMergeFuel le n xs ys = kMergeFuel le m xs ys
  | 0, m, xs, ys, hn, _ => by
      have hx : xs = [] := List.eq_nil_of_length_eq_zero (by omega)
      have hy : ys = [] := List.eq_nil_of_length_eq_zero (by omega)
      subst hx; subst hy
      cases m <;> rfl
  | n + 1, 0, xs, ys, _, hm => by
      have hx : xs = [] := List.eq_nil_of_length_eq_zero (by omega)
      have hy : ys = [] := List.eq_nil_of_length_eq_zero (by omega)
      subst hx; subst hy; rfl
  | n + 1, m + 1, [], ys, _, _ => rfl
  | n + 1, m + 1, x :: xs, [], _, _ => rfl
  | n + 1, m + 1, x :: xs, y :: ys, hn, hm => by
      simp only [kMergeFuel]
      split_ifs
      · congr 1
        exact kMergeFuel_eq_of_ge le n m xs (y :: ys)
          (by simp only [List.length_cons] at hn ⊢; omega)
          (by simp only [List.length_cons] at hm ⊢; omega)
      · congr 1
        exact kMergeFuel_eq_of_ge le n m (x :: xs) ys
          (by simp only [List.length_cons] at hn ⊢; omega)
          (by simp only [List.length_cons] at hm ⊢; omega)

private lemma kMerge_nil_left {α : Type} (le : α → α → Bool) (ys : List α) :
    kMerge le [] ys = ys := by
  cases ys with
  | nil => rfl
  | cons y ys => simp [kMerge, kMergeFuel]

private lemma kMerge_nil_right {α : Type} (le : α → α → Bool) (xs : List α) :
    kMerge le xs [] = xs := by
  cases xs with
  | nil => rfl
  | cons x xs => simp [kMerge, kMergeFuel]

private lemma kMerge_cons_cons {α : Type} (le : α → α → Bool) (x : α) (xs : List α) (y : α) (ys : List α) :
    kMerge le (x :: xs) (y :: ys) =
      if le x y then x :: kMerge le xs (y :: ys) else y :: kMerge le (x :: xs) ys := by
  unfold kMerge
  have h1 : (x :: xs).length + (y :: ys).length = (xs.length + (y :: ys).length) + 1 := by simp; omega
  have h2 : (x :: xs).length + (y :: ys).length = ((x :: xs).length + ys.length) + 1 := by simp; omega
  rw [h1]
  simp only [kMergeFuel]
  split_ifs
  · rfl
  · congr 1
    exact kMergeFuel_eq_of_ge le (xs.length + (y :: ys).length) ((x :: xs).length + ys.length)
      (x :: xs) ys (by simp; omega) (le_refl _)

/-- One bottom-up merge pass over adjacent sorted runs (`O(N)`). -/
def kMergePairs {α : Type} (le : α → α → Bool) : List (List α) → List (List α)
  | [] => []
  | [x] => [x]
  | x :: y :: rest => kMerge le x y :: kMergePairs le rest

/-- Iterated merge passes bounded by structural fuel (`O(N log N)` total work; stops as soon
    as `runs` collapses to `[]` or `[sorted]`). -/
def kMergeAll {α : Type} (le : α → α → Bool) : ℕ → List (List α) → List α
  | _, [] => []
  | _, [x] => x
  | 0, runs => runs.flatten
  | fuel + 1, runs => kMergeAll le fuel (kMergePairs le runs)

/-- Kernel-reducible `O(N log N)` stable bottom-up merge sort (zero `WellFounded.fix`!). -/
def kMergeSort {α : Type} (le : α → α → Bool) (xs : List α) : List α :=
  kMergeAll le xs.length (xs.map fun x => [x])

private lemma kMergeFuel_perm {α : Type} (le : α → α → Bool) :
    ∀ (n : ℕ) (xs ys : List α), (kMergeFuel le n xs ys).Perm (xs ++ ys)
  | 0, xs, ys => List.Perm.refl _
  | _ + 1, [], ys => by simp [kMergeFuel]
  | _ + 1, x :: xs, [] => by simp [kMergeFuel]
  | n + 1, x :: xs, y :: ys => by
      simp only [kMergeFuel]
      split_ifs
      · exact List.Perm.cons x (kMergeFuel_perm le n xs (y :: ys))
      · have h1 := List.Perm.cons y (kMergeFuel_perm le n (x :: xs) ys)
        have h2 : (y :: ((x :: xs) ++ ys)).Perm ((x :: xs) ++ (y :: ys)) := by
          simpa [List.cons_append] using
            (List.perm_middle (l₁ := x :: xs) (a := y) (l₂ := ys)).symm
        exact h1.trans h2

private lemma kMerge_perm {α : Type} (le : α → α → Bool) (xs ys : List α) :
    (kMerge le xs ys).Perm (xs ++ ys) :=
  kMergeFuel_perm le _ xs ys

private lemma kMergePairs_flatten_perm {α : Type} (le : α → α → Bool) :
    ∀ (runs : List (List α)), (kMergePairs le runs).flatten.Perm runs.flatten
  | [] => List.Perm.refl _
  | [_] => List.Perm.refl _
  | x :: y :: rest => by
      simp only [kMergePairs, List.flatten_cons, ← List.append_assoc]
      exact (kMerge_perm le x y).append (kMergePairs_flatten_perm le rest)

private lemma kMergeAll_perm {α : Type} (le : α → α → Bool) :
    ∀ (fuel : ℕ) (runs : List (List α)), (kMergeAll le fuel runs).Perm runs.flatten
  | _, [] => by simp [kMergeAll]
  | _, [x] => by simp [kMergeAll]
  | 0, _ :: _ :: _ => List.Perm.refl _
  | fuel + 1, x :: y :: rest => by
      simp only [kMergeAll]
      exact (kMergeAll_perm le fuel (kMergePairs le (x :: y :: rest))).trans
        (kMergePairs_flatten_perm le (x :: y :: rest))

private lemma map_singleton_flatten {α : Type} :
    ∀ (xs : List α), (xs.map fun x => [x]).flatten = xs
  | [] => rfl
  | x :: rest => by simp [map_singleton_flatten rest]

theorem kMergeSort_perm {α : Type} (le : α → α → Bool) (xs : List α) :
    (kMergeSort le xs).Perm xs := by
  unfold kMergeSort
  have h1 := kMergeAll_perm le xs.length (xs.map fun x => [x])
  rw [map_singleton_flatten] at h1
  exact h1

private lemma kMergeFuel_pairwise {α : Type} {le : α → α → Bool}
    (htrans : ∀ a b c, le a b = true → le b c = true → le a c = true)
    (htotal : ∀ a b, le a b = false → le b a = true) :
    ∀ (n : ℕ) (xs ys : List α),
      xs.length + ys.length ≤ n →
      List.Pairwise (fun a b => le a b = true) xs →
      List.Pairwise (fun a b => le a b = true) ys →
      List.Pairwise (fun a b => le a b = true) (kMergeFuel le n xs ys)
  | 0, xs, ys, hn, _, _ => by
      have hx : xs = [] := List.eq_nil_of_length_eq_zero (by omega)
      have hy : ys = [] := List.eq_nil_of_length_eq_zero (by omega)
      subst hx; subst hy; exact List.Pairwise.nil
  | _ + 1, [], ys, _, _, hys => by simpa [kMergeFuel] using hys
  | _ + 1, x :: xs, [], _, hxs, _ => by simpa [kMergeFuel] using hxs
  | n + 1, x :: xs, y :: ys, hn, hxs, hys => by
      rw [List.pairwise_cons] at hxs hys
      simp only [kMergeFuel]
      cases hxy : le x y with
      | true =>
          simp only [↓reduceIte]
          apply List.Pairwise.cons _
            (kMergeFuel_pairwise htrans htotal n xs (y :: ys)
              (by simp only [List.length_cons] at hn ⊢; omega)
              hxs.2 (List.Pairwise.cons hys.1 hys.2))
          intro z hz
          have hmem : z ∈ xs ++ (y :: ys) := (kMergeFuel_perm le n xs (y :: ys)).subset hz
          rcases List.mem_append.mp hmem with hzx | hzy
          · exact hxs.1 z hzx
          · rcases List.mem_cons.mp hzy with rfl | hzy'
            · exact hxy
            · exact htrans x y z hxy (hys.1 z hzy')
      | false =>
          have hyx : le y x = true := htotal x y hxy
          simp only [Bool.false_eq_true, ↓reduceIte]
          apply List.Pairwise.cons _
            (kMergeFuel_pairwise htrans htotal n (x :: xs) ys
              (by simp only [List.length_cons] at hn ⊢; omega)
              (List.Pairwise.cons hxs.1 hxs.2) hys.2)
          intro z hz
          have hmem : z ∈ (x :: xs) ++ ys := (kMergeFuel_perm le n (x :: xs) ys).subset hz
          rcases List.mem_append.mp hmem with hzx | hzy
          · rcases List.mem_cons.mp hzx with rfl | hzx'
            · exact hyx
            · exact htrans y x z hyx (hxs.1 z hzx')
          · exact hys.1 z hzy

private lemma kMerge_pairwise {α : Type} {le : α → α → Bool}
    (htrans : ∀ a b c, le a b = true → le b c = true → le a c = true)
    (htotal : ∀ a b, le a b = false → le b a = true)
    (xs ys : List α)
    (hxs : List.Pairwise (fun a b => le a b = true) xs)
    (hys : List.Pairwise (fun a b => le a b = true) ys) :
    List.Pairwise (fun a b => le a b = true) (kMerge le xs ys) :=
  kMergeFuel_pairwise htrans htotal _ xs ys (le_refl _) hxs hys

private lemma kMergePairs_length_lt {α : Type} (le : α → α → Bool) :
    ∀ (runs : List (List α)), 2 ≤ runs.length → (kMergePairs le runs).length < runs.length
  | [], h => by simp at h
  | [_], h => by simp at h
  | [_, _], _ => by simp [kMergePairs]
  | [_, _, _], _ => by simp [kMergePairs]
  | _ :: _ :: c :: d :: rest, _ => by
      have ih := kMergePairs_length_lt le (c :: d :: rest) (by simp)
      simp only [kMergePairs, List.length_cons] at ih ⊢
      omega

private lemma kMergePairs_all_pairwise {α : Type} {le : α → α → Bool}
    (htrans : ∀ a b c, le a b = true → le b c = true → le a c = true)
    (htotal : ∀ a b, le a b = false → le b a = true) :
    ∀ (runs : List (List α)),
      (∀ r ∈ runs, List.Pairwise (fun a b => le a b = true) r) →
      ∀ r ∈ kMergePairs le runs, List.Pairwise (fun a b => le a b = true) r
  | [], _, _, hr => by simp [kMergePairs] at hr
  | [a], hall, r, hr => by
      simp only [kMergePairs, List.mem_singleton] at hr
      subst hr
      exact hall r (List.mem_singleton_self _)
  | a :: b :: rest, hall, r, hr => by
      simp only [kMergePairs, List.mem_cons] at hr
      rcases hr with rfl | hrest
      · exact kMerge_pairwise htrans htotal a b
          (hall a (List.mem_cons_self ..))
          (hall b (List.mem_cons_of_mem _ (List.mem_cons_self ..)))
      · exact kMergePairs_all_pairwise htrans htotal rest
          (fun z hz => hall z (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hz))) r hrest

private lemma kMergeAll_pairwise {α : Type} {le : α → α → Bool}
    (htrans : ∀ a b c, le a b = true → le b c = true → le a c = true)
    (htotal : ∀ a b, le a b = false → le b a = true) :
    ∀ (fuel : ℕ) (runs : List (List α)),
      runs.length ≤ fuel + 1 →
      (∀ r ∈ runs, List.Pairwise (fun a b => le a b = true) r) →
      List.Pairwise (fun a b => le a b = true) (kMergeAll le fuel runs)
  | _, [], _, _ => by simp [kMergeAll]
  | _, [a], _, hall => by simpa [kMergeAll] using hall a (List.mem_singleton_self _)
  | 0, _ :: _ :: _, hlen, _ => by simp at hlen
  | fuel + 1, a :: b :: rest, hlen, hall => by
      simp only [kMergeAll]
      have hlt := kMergePairs_length_lt le (a :: b :: rest) (by simp)
      exact kMergeAll_pairwise htrans htotal fuel (kMergePairs le (a :: b :: rest))
        (by omega) (kMergePairs_all_pairwise htrans htotal (a :: b :: rest) hall)

theorem kMergeSort_pairwise {α : Type} {le : α → α → Bool}
    (htrans : ∀ a b c, le a b = true → le b c = true → le a c = true)
    (htotal : ∀ a b, le a b = false → le b a = true)
    (xs : List α) :
    List.Pairwise (fun a b => le a b = true) (kMergeSort le xs) := by
  unfold kMergeSort
  apply kMergeAll_pairwise htrans htotal xs.length (xs.map fun x => [x])
  · simp
  · intro r hr
    rcases List.mem_map.mp hr with ⟨x, _, rfl⟩
    exact List.pairwise_singleton _ x

/-! ## 1. Lossless Injective `EventId → ℕ` Key and `fastNodupIds` -/

/-- Fixed Unicode radix `2^21 = 2097152 > 0x110000` for strictly linear-bit string encoding
    (`21 * L` bits for an `L`-character string, preventing exponential `Nat.pair` bit blowup
    caught in Astra Consultation #23 §1). -/
def unicodeRadix : ℕ := 2097152

private lemma char_digit_lt_radix (c : Char) : c.val.toNat + 1 < unicodeRadix := by
  have hv := c.valid
  unfold UInt32.isValidChar at hv
  unfold unicodeRadix
  rcases hv with h1 | ⟨_, h2⟩
  · have : c.val.toNat < 0xd800 := h1
    omega
  · have : c.val.toNat < 0x110000 := h2
    omega

/-- Linear-bit lossless injective encoding of a character list into `ℕ` in fixed base `2^21`:
    each character occupies one non-zero base-`2^21` digit `c.val.toNat + 1 ∈ [1, 1114112]`. -/
def encodeCharsLinear : List Char → ℕ
  | [] => 0
  | c :: cs => encodeCharsLinear cs * unicodeRadix + (c.val.toNat + 1)

theorem encodeCharsLinear_injective : Function.Injective encodeCharsLinear := by
  intro l₁ l₂ h
  induction l₁ generalizing l₂ with
  | nil =>
      cases l₂ with
      | nil => rfl
      | cons c₂ cs₂ =>
          unfold encodeCharsLinear at h
          omega
  | cons c₁ cs₁ ih =>
      cases l₂ with
      | nil =>
          unfold encodeCharsLinear at h
          omega
      | cons c₂ cs₂ =>
          unfold encodeCharsLinear unicodeRadix at h
          have hd₁ := char_digit_lt_radix c₁
          have hd₂ := char_digit_lt_radix c₂
          unfold unicodeRadix at hd₁ hd₂
          have hval : c₁.val.toNat = c₂.val.toNat := by omega
          have htail : encodeCharsLinear cs₁ = encodeCharsLinear cs₂ := by omega
          rw [Char.ext (UInt32.ext hval), ih htail]

/-- Lossless linear-bit injective encoding of any `String` into `ℕ` (`O(L)` bits). -/
def stringToNat (s : String) : ℕ :=
  encodeCharsLinear s.toList

theorem stringToNat_injective : Function.Injective stringToNat := by
  intro s₁ s₂ h
  exact String.ext (encodeCharsLinear_injective h)

/-- Known hardware channel codes `< 8` (fast single-multiply path for the 8 CVTL channels). -/
def knownChannelCode? : String → Option ℕ
  | "T2" => some 0
  | "T1" => some 1
  | "T_screen" => some 2
  | "Tf_top" => some 3
  | "Tf_mid" => some 4
  | "Tf_bot" => some 5
  | "P_a" => some 6
  | "P_b" => some 7
  | _ => none

/-- Exact inverse for known channel codes. -/
def codeToKnownChannel : ℕ → String
  | 0 => "T2"
  | 1 => "T1"
  | 2 => "T_screen"
  | 3 => "Tf_top"
  | 4 => "Tf_mid"
  | 5 => "Tf_bot"
  | 6 => "P_a"
  | 7 => "P_b"
  | _ => ""

private lemma knownChannelCode?_spec {s : String} {k : ℕ}
    (h : knownChannelCode? s = some k) : k < 8 ∧ s = codeToKnownChannel k := by
  unfold knownChannelCode? at h
  split at h
  · simp only [Option.some.injEq] at h; subst h; exact ⟨by omega, rfl⟩
  · simp only [Option.some.injEq] at h; subst h; exact ⟨by omega, rfl⟩
  · simp only [Option.some.injEq] at h; subst h; exact ⟨by omega, rfl⟩
  · simp only [Option.some.injEq] at h; subst h; exact ⟨by omega, rfl⟩
  · simp only [Option.some.injEq] at h; subst h; exact ⟨by omega, rfl⟩
  · simp only [Option.some.injEq] at h; subst h; exact ⟨by omega, rfl⟩
  · simp only [Option.some.injEq] at h; subst h; exact ⟨by omega, rfl⟩
  · simp only [Option.some.injEq] at h; subst h; exact ⟨by omega, rfl⟩
  · simp at h

/-- Injective key `EventId → ℕ` (Astra #13 §4):
    - Known channel (`code < 8`): `9 * cid + code` (fast `Nat` arithmetic, zero `< 10^9` assumption!);
    - Unknown channel string: `9 * Nat.pair (stringToNat ch) cid + 8` (disjoint residue `mod 9 = 8`). -/
def eventKey (e : EventId) : ℕ :=
  match knownChannelCode? e.channel with
  | some k => 9 * e.conversionId + k
  | none => 9 * Nat.pair (stringToNat e.channel) e.conversionId + 8

theorem eventKey_injective : Function.Injective eventKey := by
  intro e₁ e₂ h
  cases e₁ with
  | mk ch₁ cid₁ =>
    cases e₂ with
    | mk ch₂ cid₂ =>
      unfold eventKey at h
      simp only at h
      cases hk₁ : knownChannelCode? ch₁ with
      | some k₁ =>
          obtain ⟨hlt₁, hch₁⟩ := knownChannelCode?_spec hk₁
          cases hk₂ : knownChannelCode? ch₂ with
          | some k₂ =>
              obtain ⟨hlt₂, hch₂⟩ := knownChannelCode?_spec hk₂
              simp only [hk₁, hk₂] at h
              have hmod : k₁ = k₂ := by omega
              have hdiv : cid₁ = cid₂ := by omega
              subst hmod; subst hdiv
              rw [hch₁, hch₂]
          | none =>
              simp only [hk₁, hk₂] at h
              omega
      | none =>
          cases hk₂ : knownChannelCode? ch₂ with
          | some k₂ =>
              obtain ⟨hlt₂, _⟩ := knownChannelCode?_spec hk₂
              simp only [hk₁, hk₂] at h
              omega
          | none =>
              simp only [hk₁, hk₂] at h
              have hpair : Nat.pair (stringToNat ch₁) cid₁ = Nat.pair (stringToNat ch₂) cid₂ := by omega
              have ⟨hs, hcid⟩ := Nat.pair_eq_pair.mp hpair
              rw [stringToNat_injective hs, hcid]

/-- Linear-time strictly ascending adjacency check on `List ℕ`. -/
def strictAdjacent : List ℕ → Bool
  | [] => true
  | [_] => true
  | a :: b :: xs => decide (a < b) && strictAdjacent (b :: xs)

theorem strictAdjacent_eq_true_iff_isChain :
    ∀ l : List ℕ, strictAdjacent l = true ↔ List.IsChain (· < ·) l
  | [] => by simp [strictAdjacent]
  | [_] => by simp [strictAdjacent]
  | a :: b :: xs => by
      simp only [strictAdjacent, Bool.and_eq_true, decide_eq_true_eq, List.isChain_cons_cons]
      rw [strictAdjacent_eq_true_iff_isChain (b :: xs)]

private lemma natLe_trans (a b c : ℕ)
    (h1 : decide (a ≤ b) = true) (h2 : decide (b ≤ c) = true) : decide (a ≤ c) = true :=
  decide_eq_true (Nat.le_trans (decide_eq_true_eq.mp h1) (decide_eq_true_eq.mp h2))

private lemma natLe_total (a b : ℕ) (h : decide (a ≤ b) = false) : decide (b ≤ a) = true :=
  decide_eq_true (Nat.le_of_not_ge (of_decide_eq_false h))

/-- Kernel-reducible `O(E log E)` uniqueness checker via `eventKey` + `kMergeSort` + `strictAdjacent`. -/
def fastNodupIdsCore (xs : List EventId) : Bool :=
  strictAdjacent (kMergeSort (fun a b => decide (a ≤ b)) (xs.map eventKey))

/-- Equivalence theorem (Astra Consultation #13 §1):
    `fastNodupIdsCore xs = true ↔ xs.Nodup`. -/
theorem fastNodupIdsCore_iff (xs : List EventId) :
    fastNodupIdsCore xs = true ↔ xs.Nodup := by
  unfold fastNodupIdsCore
  set s := kMergeSort (fun a b => decide (a ≤ b)) (xs.map eventKey)
  have hpw : List.Pairwise (· ≤ ·) s :=
    (kMergeSort_pairwise natLe_trans natLe_total (xs.map eventKey)).imp fun h => decide_eq_true_eq.mp h
  have hle : s.SortedLE := List.sortedLE_iff_pairwise.mpr hpw
  have hperm : s.Perm (xs.map eventKey) := kMergeSort_perm _ (xs.map eventKey)
  rw [strictAdjacent_eq_true_iff_isChain, ← List.sortedLT_iff_isChain,
    List.sortedLT_iff_nodup_and_sortedLE]
  constructor
  · intro h
    exact (List.nodup_map_iff eventKey_injective).mp ((List.Perm.nodup_iff hperm).mp h.1)
  · intro hnd
    exact ⟨(List.Perm.nodup_iff hperm).mpr ((List.nodup_map_iff eventKey_injective).mpr hnd), hle⟩

theorem fastNodupIdsCore_eq_nodupIds (xs : List EventId) :
    fastNodupIdsCore xs = nodupIds xs := by
  apply Bool.eq_iff_iff.mpr
  rw [fastNodupIdsCore_iff, nodupIds_eq_true_iff]

/-- Per-channel strictly-increasing last-seen state for the 8 known CVTL channels (`O(1)` lookup). -/
structure MonoState where
  c0 : Option ℕ := none
  c1 : Option ℕ := none
  c2 : Option ℕ := none
  c3 : Option ℕ := none
  c4 : Option ℕ := none
  c5 : Option ℕ := none
  c6 : Option ℕ := none
  c7 : Option ℕ := none
  deriving Repr

def MonoState.get (st : MonoState) : ℕ → Option ℕ
  | 0 => st.c0
  | 1 => st.c1
  | 2 => st.c2
  | 3 => st.c3
  | 4 => st.c4
  | 5 => st.c5
  | 6 => st.c6
  | 7 => st.c7
  | _ => none

def MonoState.set (st : MonoState) (k : ℕ) (v : ℕ) : MonoState :=
  match k with
  | 0 => { st with c0 := some v }
  | 1 => { st with c1 := some v }
  | 2 => { st with c2 := some v }
  | 3 => { st with c3 := some v }
  | 4 => { st with c4 := some v }
  | 5 => { st with c5 := some v }
  | 6 => { st with c6 := some v }
  | 7 => { st with c7 := some v }
  | _ => st

private lemma MonoState.get_set_same (st : MonoState) {k : ℕ} (hk : k < 8) (v : ℕ) :
    (st.set k v).get k = some v := by
  rcases k with _ | _ | _ | _ | _ | _ | _ | _ | k <;> first | rfl | omega

private lemma MonoState.get_set_ne (st : MonoState) {k j : ℕ} (hk : k < 8) (hne : j ≠ k) (v : ℕ) :
    (st.set k v).get j = st.get j := by
  rcases k with _ | _ | _ | _ | _ | _ | _ | _ | k
  · rcases j with _ | j'
    · exact absurd rfl hne
    · rcases j' with _ | _ | _ | _ | _ | _ | _ | _ <;> rfl
  · rcases j with _ | _ | j'
    · rfl
    · exact absurd rfl hne
    · rcases j' with _ | _ | _ | _ | _ | _ | _ <;> rfl
  · rcases j with _ | _ | _ | j'
    · rfl
    · rfl
    · exact absurd rfl hne
    · rcases j' with _ | _ | _ | _ | _ | _ <;> rfl
  · rcases j with _ | _ | _ | _ | j'
    · rfl
    · rfl
    · rfl
    · exact absurd rfl hne
    · rcases j' with _ | _ | _ | _ | _ <;> rfl
  · rcases j with _ | _ | _ | _ | _ | j'
    · rfl
    · rfl
    · rfl
    · rfl
    · exact absurd rfl hne
    · rcases j' with _ | _ | _ | _ <;> rfl
  · rcases j with _ | _ | _ | _ | _ | _ | j'
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · exact absurd rfl hne
    · rcases j' with _ | _ | _ <;> rfl
  · rcases j with _ | _ | _ | _ | _ | _ | _ | j'
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · exact absurd rfl hne
    · rcases j' with _ | _ <;> rfl
  · rcases j with _ | _ | _ | _ | _ | _ | _ | _ | j'
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · exact absurd rfl hne
    · rfl
  · omega

/-- Linear `O(E)` check that every `EventId` belongs to a known channel and strictly increases
    that channel's `conversionId`. -/
def checkMonoIdsAux (st : MonoState) : List EventId → Bool
  | [] => true
  | e :: rest =>
      match knownChannelCode? e.channel with
      | none => false
      | some k =>
          match st.get k with
          | none => checkMonoIdsAux (st.set k e.conversionId) rest
          | some prev =>
              decide (prev < e.conversionId) &&
              checkMonoIdsAux (st.set k e.conversionId) rest

private lemma checkMonoIdsAux_gt_bound :
    ∀ (xs : List EventId) (st : MonoState),
      checkMonoIdsAux st xs = true →
      ∀ e ∈ xs, ∀ k, knownChannelCode? e.channel = some k →
        ∀ prev, st.get k = some prev → prev < e.conversionId
  | [], _, _, _, he, _, _, _, _ => by simp at he
  | x :: rest, st, hok, e, he, k, hk, prev, hget => by
      unfold checkMonoIdsAux at hok
      cases hkx : knownChannelCode? x.channel with
      | none => simp only [hkx] at hok; exact Bool.noConfusion hok
      | some kx =>
          have hkxLt : kx < 8 := (knownChannelCode?_spec hkx).1
          simp only [hkx] at hok
          have hstep :
              (∀ p, st.get kx = some p → p < x.conversionId) ∧
              checkMonoIdsAux (st.set kx x.conversionId) rest = true := by
            cases hg : st.get kx with
            | none =>
                simp only [hg] at hok
                exact ⟨fun _ hp => by simp at hp, hok⟩
            | some p =>
                simp only [hg, Bool.and_eq_true, decide_eq_true_eq] at hok
                exact ⟨fun p' hp' => by simp only [Option.some.injEq] at hp'; subst hp'; exact hok.1, hok.2⟩
          rcases List.mem_cons.mp he with rfl | hmem
          · rw [hkx] at hk; simp only [Option.some.injEq] at hk; subst hk
            exact hstep.1 prev hget
          · by_cases heq : k = kx
            · subst heq
              have hlt1 : prev < x.conversionId := hstep.1 prev hget
              have hlt2 : x.conversionId < e.conversionId :=
                checkMonoIdsAux_gt_bound rest (st.set k x.conversionId) hstep.2 e hmem k hk
                  x.conversionId (MonoState.get_set_same st hkxLt x.conversionId)
              exact Nat.lt_trans hlt1 hlt2
            · have hget' : (st.set kx x.conversionId).get k = some prev := by
                rw [MonoState.get_set_ne st hkxLt heq, hget]
              exact checkMonoIdsAux_gt_bound rest (st.set kx x.conversionId) hstep.2 e hmem k hk prev hget'

private lemma checkMonoIdsAux_nodup :
    ∀ (xs : List EventId) (st : MonoState),
      checkMonoIdsAux st xs = true → xs.Nodup
  | [], _, _ => List.nodup_nil
  | x :: rest, st, hok => by
      unfold checkMonoIdsAux at hok
      cases hkx : knownChannelCode? x.channel with
      | none => simp only [hkx] at hok; exact Bool.noConfusion hok
      | some kx =>
          have hkxLt : kx < 8 := (knownChannelCode?_spec hkx).1
          simp only [hkx] at hok
          have hrest : checkMonoIdsAux (st.set kx x.conversionId) rest = true := by
            cases hg : st.get kx with
            | none => simp only [hg] at hok; exact hok
            | some p => simp only [hg, Bool.and_eq_true] at hok; exact hok.2
          rw [List.nodup_cons]
          refine ⟨?_, checkMonoIdsAux_nodup rest (st.set kx x.conversionId) hrest⟩
          intro hmem
          have hlt := checkMonoIdsAux_gt_bound rest (st.set kx x.conversionId) hrest x hmem kx hkx
            x.conversionId (MonoState.get_set_same st hkxLt x.conversionId)
          exact Nat.lt_irrefl x.conversionId hlt

/-- Production fast uniqueness checker (Astra #13 §1):
    `O(E)` strictly-increasing per-channel fast path with exact kernel-reducible `O(E log E)`
    `kMergeSort` fallback whenever any channel is out-of-order or uses an unknown channel name. -/
def fastNodupIds (xs : List EventId) : Bool :=
  if checkMonoIdsAux {} xs then true else fastNodupIdsCore xs

theorem fastNodupIds_iff (xs : List EventId) :
    fastNodupIds xs = true ↔ xs.Nodup := by
  unfold fastNodupIds
  cases hm : checkMonoIdsAux {} xs with
  | true =>
      simp only [↓reduceIte, true_iff]
      exact checkMonoIdsAux_nodup xs {} hm
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact fastNodupIdsCore_iff xs

theorem fastNodupIds_eq_nodupIds (xs : List EventId) :
    fastNodupIds xs = nodupIds xs := by
  apply Bool.eq_iff_iff.mpr
  rw [fastNodupIds_iff, nodupIds_eq_true_iff]

/-! ## 2. Exact-Equivalence Fast `sortRats` and Stable `sortTimed` -/

/-- Linear check that a `List ℚ` is already nondecreasing. -/
def isNondecreasingRat : List ℚ → Bool
  | [] => true
  | [_] => true
  | a :: b :: xs => decide (a ≤ b) && isNondecreasingRat (b :: xs)

private lemma isNondecreasingRat_pairwise :
    ∀ l : List ℚ, isNondecreasingRat l = true → List.Pairwise (· ≤ ·) l
  | [], _ => List.Pairwise.nil
  | [_], _ => List.pairwise_singleton _ _
  | a :: b :: xs, h => by
      simp only [isNondecreasingRat, Bool.and_eq_true, decide_eq_true_eq] at h
      have hp := isNondecreasingRat_pairwise (b :: xs) h.2
      apply List.Pairwise.cons _ hp
      intro y hy
      rcases List.mem_cons.mp hy with rfl | hy'
      · exact h.1
      · exact le_trans h.1 ((List.pairwise_cons.mp hp).1 y hy')

private lemma ratLe_trans (a b c : ℚ)
    (h1 : decide (a ≤ b) = true) (h2 : decide (b ≤ c) = true) : decide (a ≤ c) = true :=
  decide_eq_true (le_trans (decide_eq_true_eq.mp h1) (decide_eq_true_eq.mp h2))

private lemma ratLe_total (a b : ℚ) (h : decide (a ≤ b) = false) : decide (b ≤ a) = true :=
  decide_eq_true (le_of_not_ge (of_decide_eq_false h))

private lemma insertRat_eq_orderedInsert (x : ℚ) :
    ∀ l : List ℚ, insertRat x l = List.orderedInsert (· ≤ ·) x l
  | [] => rfl
  | y :: ys => by
      simp only [insertRat, List.orderedInsert]
      by_cases h : x ≤ y
      · simp [h]
      · simp [h, insertRat_eq_orderedInsert x ys]

theorem sortRats_eq_insertionSort :
    ∀ l : List ℚ, sortRats l = List.insertionSort (· ≤ ·) l
  | [] => rfl
  | x :: xs => by
      simp only [sortRats, List.insertionSort, List.foldr_cons, insertRat_eq_orderedInsert]
      rw [sortRats_eq_insertionSort xs]
      rfl

/-- Fast `O(M)` / `O(M log M)` kernel-reducible ascending rational sort,
    proved unconditionally equal to `ClosedLoop.sortRats`. -/
def fastSortRats (xs : List ℚ) : List ℚ :=
  if isNondecreasingRat xs then xs else kMergeSort (fun a b => decide (a ≤ b)) xs

theorem fastSortRats_eq_sortRats (xs : List ℚ) : fastSortRats xs = sortRats xs := by
  have hsort_perm : (sortRats xs).Perm xs := by
    rw [sortRats_eq_insertionSort]; exact List.perm_insertionSort _ xs
  have hsort_pw : List.Pairwise (· ≤ ·) (sortRats xs) := by
    rw [sortRats_eq_insertionSort]; exact List.pairwise_insertionSort _ xs
  have hkm_perm : (kMergeSort (fun a b => decide (a ≤ b)) xs).Perm xs :=
    kMergeSort_perm _ xs
  have hkm_pw : List.Pairwise (· ≤ ·) (kMergeSort (fun a b => decide (a ≤ b)) xs) :=
    (kMergeSort_pairwise ratLe_trans ratLe_total xs).imp fun h => decide_eq_true_eq.mp h
  have hkm_eq : kMergeSort (fun a b => decide (a ≤ b)) xs = sortRats xs :=
    List.Perm.eq_of_pairwise (fun _ _ _ _ h1 h2 => le_antisymm h1 h2) hkm_pw hsort_pw
      (hkm_perm.trans hsort_perm.symm)
  unfold fastSortRats
  cases hnd : isNondecreasingRat xs with
  | false => simpa using hkm_eq
  | true =>
      simp only [↓reduceIte]
      have hpw : List.Pairwise (· ≤ ·) xs := isNondecreasingRat_pairwise xs hnd
      exact List.Perm.eq_of_pairwise (fun _ _ _ _ h1 h2 => le_antisymm h1 h2) hpw hsort_pw hsort_perm.symm

/-- Linear check that a `List (ℚ × ℚ)` is already nondecreasing in `sampleTime`. -/
def isNondecreasingTimed : List (ℚ × ℚ) → Bool
  | [] => true
  | [_] => true
  | a :: b :: xs => decide (a.1 ≤ b.1) && isNondecreasingTimed (b :: xs)

private lemma isNondecreasingTimed_pairwise :
    ∀ l : List (ℚ × ℚ), isNondecreasingTimed l = true →
      List.Pairwise (fun a b : ℚ × ℚ => a.1 ≤ b.1) l
  | [], _ => List.Pairwise.nil
  | [_], _ => List.pairwise_singleton _ _
  | a :: b :: xs, h => by
      simp only [isNondecreasingTimed, Bool.and_eq_true, decide_eq_true_eq] at h
      have hp := isNondecreasingTimed_pairwise (b :: xs) h.2
      apply List.Pairwise.cons _ hp
      intro y hy
      rcases List.mem_cons.mp hy with rfl | hy'
      · exact h.1
      · exact le_trans h.1 ((List.pairwise_cons.mp hp).1 y hy')

private lemma timedLe_trans (a b c : ℚ × ℚ)
    (hab : decide (a.1 ≤ b.1) = true) (hbc : decide (b.1 ≤ c.1) = true) :
    decide (a.1 ≤ c.1) = true :=
  decide_eq_true (le_trans (decide_eq_true_eq.mp hab) (decide_eq_true_eq.mp hbc))

private lemma timedLe_total (a b : ℚ × ℚ) (h : decide (a.1 ≤ b.1) = false) :
    decide (b.1 ≤ a.1) = true :=
  decide_eq_true (le_of_not_ge (of_decide_eq_false h))

private lemma insertTimed_pairwise (a : ℚ × ℚ) :
    ∀ l : List (ℚ × ℚ),
      List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) l →
      List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) (insertTimed a l)
  | [], _ => List.pairwise_singleton _ _
  | y :: ys, hpw => by
      simp only [insertTimed]
      by_cases h : a.1 ≤ y.1
      · simp only [decide_eq_true h, ↓reduceIte]
        apply List.Pairwise.cons _ hpw
        intro z hz
        rcases List.mem_cons.mp hz with rfl | hz'
        · exact h
        · exact le_trans h ((List.pairwise_cons.mp hpw).1 z hz')
      · simp only [decide_eq_false h, Bool.false_eq_true, ↓reduceIte]
        have hya : y.1 ≤ a.1 := le_of_not_ge h
        rw [List.pairwise_cons] at hpw
        apply List.Pairwise.cons _ (insertTimed_pairwise a ys hpw.2)
        intro z hz
        have hmem : z = a ∨ z ∈ ys := by
          clear hpw hya h
          induction ys with
          | nil => simpa [insertTimed] using hz
          | cons w ws ih =>
              simp only [insertTimed] at hz
              split_ifs at hz
              · rcases List.mem_cons.mp hz with rfl | hz'
                · exact Or.inl rfl
                · exact Or.inr hz'
              · rcases List.mem_cons.mp hz with rfl | hz'
                · exact Or.inr (List.mem_cons_self ..)
                · rcases ih hz' with rfl | hws
                  · exact Or.inl rfl
                  · exact Or.inr (List.mem_cons_of_mem _ hws)
        rcases hmem with rfl | hys
        · exact hya
        · exact hpw.1 z hys

private lemma sortTimed_pairwise :
    ∀ xs : List (ℚ × ℚ), List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) (sortTimed xs)
  | [] => List.Pairwise.nil
  | x :: xs => insertTimed_pairwise x (sortTimed xs) (sortTimed_pairwise xs)

private lemma sortTimed_of_pairwise :
    ∀ l : List (ℚ × ℚ), List.Pairwise (fun a b : ℚ × ℚ => a.1 ≤ b.1) l → sortTimed l = l
  | [], _ => rfl
  | [_], _ => rfl
  | a :: b :: xs, hpw => by
      rw [List.pairwise_cons] at hpw
      have hab : a.1 ≤ b.1 := hpw.1 b (List.mem_cons_self ..)
      have ih := sortTimed_of_pairwise (b :: xs) hpw.2
      unfold sortTimed
      rw [ih]
      simp [insertTimed, hab]

/-- Core stability commutation lemma: inserting `a` into `kMerge xs ys` equals merging
    `insertTimed a xs` with `ys` whenever `xs` and `ys` are sorted. -/
private lemma insertTimed_kMerge (a : ℚ × ℚ) :
    ∀ (xs ys : List (ℚ × ℚ)),
      List.Pairwise (fun u v : ℚ × ℚ => u.1 ≤ v.1) xs →
      List.Pairwise (fun u v : ℚ × ℚ => u.1 ≤ v.1) ys →
      insertTimed a (kMerge (fun u v => decide (u.1 ≤ v.1)) xs ys) =
      kMerge (fun u v => decide (u.1 ≤ v.1)) (insertTimed a xs) ys
  | xs, [], _, _ => by
      rw [kMerge_nil_right, kMerge_nil_right]
  | [], y :: ys, _, hys => by
      rw [kMerge_nil_left]
      simp only [insertTimed, kMerge_cons_cons]
      by_cases hay : a.1 ≤ y.1
      · simp [hay, kMerge_nil_left]
      · simp only [decide_eq_false hay, Bool.false_eq_true, ↓reduceIte]
        congr 1
        have ih := insertTimed_kMerge a [] ys List.Pairwise.nil (List.pairwise_cons.mp hys).2
        simpa [kMerge_nil_left, insertTimed] using ih
  | x :: xs, y :: ys, hxs, hys => by
      by_cases hax : a.1 ≤ x.1
      · simp only [insertTimed, decide_eq_true hax, ↓reduceIte]
        rw [kMerge_cons_cons, kMerge_cons_cons]
        by_cases hay : a.1 ≤ y.1
        · by_cases hxy : x.1 ≤ y.1
          · simp [hxy, hay, insertTimed, hax, kMerge_cons_cons]
          · simp [hxy, hay, insertTimed, kMerge_cons_cons]
        · have hyx : ¬ (x.1 ≤ y.1) := not_le.mpr (lt_of_lt_of_le (lt_of_not_ge hay) hax)
          simp only [decide_eq_false hay, decide_eq_false hyx, Bool.false_eq_true, ↓reduceIte, insertTimed]
          congr 1
          have ih := insertTimed_kMerge a (x :: xs) ys hxs (List.pairwise_cons.mp hys).2
          simpa [insertTimed, hax] using ih
      · have hxa : x.1 < a.1 := lt_of_not_ge hax
        rw [kMerge_cons_cons]
        by_cases hxy : x.1 ≤ y.1
        · simp only [decide_eq_true hxy, ↓reduceIte, insertTimed, decide_eq_false hax,
            Bool.false_eq_true, kMerge_cons_cons]
          congr 1
          exact insertTimed_kMerge a xs (y :: ys) (List.pairwise_cons.mp hxs).2 hys
        · have hya : ¬ (a.1 ≤ y.1) := not_le.mpr (lt_trans (lt_of_not_ge hxy) hxa)
          simp only [decide_eq_false hxy, decide_eq_false hax, decide_eq_false hya,
            Bool.false_eq_true, ↓reduceIte, insertTimed, kMerge_cons_cons]
          congr 1
          have ih := insertTimed_kMerge a (x :: xs) ys hxs (List.pairwise_cons.mp hys).2
          simpa [insertTimed, decide_eq_false hax] using ih

/-- Exact stability append homomorphism: `sortTimed (u ++ v) = kMerge (sortTimed u) (sortTimed v)`. -/
private lemma sortTimed_append_eq_kMerge :
    ∀ (u v : List (ℚ × ℚ)),
      sortTimed (u ++ v) = kMerge (fun a b => decide (a.1 ≤ b.1)) (sortTimed u) (sortTimed v)
  | [], v => by simp [sortTimed, kMerge_nil_left]
  | a :: u, v => by
      simp only [List.cons_append, sortTimed]
      rw [sortTimed_append_eq_kMerge u v]
      exact insertTimed_kMerge a (sortTimed u) (sortTimed v) (sortTimed_pairwise u) (sortTimed_pairwise v)

private lemma kMerge_eq_sortTimed_append
    {xs ys : List (ℚ × ℚ)}
    (hxs : List.Pairwise (fun a b : ℚ × ℚ => a.1 ≤ b.1) xs)
    (hys : List.Pairwise (fun a b : ℚ × ℚ => a.1 ≤ b.1) ys) :
    kMerge (fun a b => decide (a.1 ≤ b.1)) xs ys = sortTimed (xs ++ ys) := by
  rw [sortTimed_append_eq_kMerge, sortTimed_of_pairwise xs hxs, sortTimed_of_pairwise ys hys]

private lemma kMergePairs_sortTimed_flatten :
    ∀ (runs : List (List (ℚ × ℚ))),
      (∀ r ∈ runs, List.Pairwise (fun a b : ℚ × ℚ => a.1 ≤ b.1) r) →
      sortTimed (kMergePairs (fun a b => decide (a.1 ≤ b.1)) runs).flatten = sortTimed runs.flatten
  | [], _ => rfl
  | [_], _ => rfl
  | x :: y :: rest, hall => by
      have hx := hall x (List.mem_cons_self ..)
      have hy := hall y (List.mem_cons_of_mem _ (List.mem_cons_self ..))
      have hrest := fun r hr => hall r (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hr))
      simp only [kMergePairs, List.flatten_cons, ← List.append_assoc]
      rw [sortTimed_append_eq_kMerge, sortTimed_append_eq_kMerge (x ++ y) rest.flatten,
        kMerge_eq_sortTimed_append hx hy,
        sortTimed_of_pairwise (sortTimed (x ++ y)) (sortTimed_pairwise _),
        kMergePairs_sortTimed_flatten rest hrest]

private lemma kMergeAll_eq_sortTimed_flatten :
    ∀ (fuel : ℕ) (runs : List (List (ℚ × ℚ))),
      runs.length ≤ fuel + 1 →
      (∀ r ∈ runs, List.Pairwise (fun a b : ℚ × ℚ => a.1 ≤ b.1) r) →
      kMergeAll (fun a b => decide (a.1 ≤ b.1)) fuel runs = sortTimed runs.flatten
  | _, [], _, _ => by simp [kMergeAll, sortTimed]
  | _, [x], _, hall => by
      simp only [kMergeAll, List.flatten_cons, List.flatten_nil, List.append_nil]
      exact (sortTimed_of_pairwise x (hall x (List.mem_singleton_self _))).symm
  | 0, _ :: _ :: _, hlen, _ => by simp at hlen
  | fuel + 1, x :: y :: rest, hlen, hall => by
      simp only [kMergeAll]
      have hlt := kMergePairs_length_lt (fun a b : ℚ × ℚ => decide (a.1 ≤ b.1)) (x :: y :: rest) (by simp)
      have hallDec : ∀ r ∈ x :: y :: rest, List.Pairwise (fun a b : ℚ × ℚ => decide (a.1 ≤ b.1) = true) r :=
        fun r hr => (hall r hr).imp fun h => decide_eq_true h
      have hpairs : ∀ r ∈ kMergePairs (fun a b : ℚ × ℚ => decide (a.1 ≤ b.1)) (x :: y :: rest),
          List.Pairwise (fun a b : ℚ × ℚ => a.1 ≤ b.1) r :=
        fun r hr => (kMergePairs_all_pairwise timedLe_trans timedLe_total (x :: y :: rest) hallDec r hr).imp
          fun h => decide_eq_true_eq.mp h
      rw [kMergeAll_eq_sortTimed_flatten fuel (kMergePairs _ (x :: y :: rest)) (by omega) hpairs,
        kMergePairs_sortTimed_flatten (x :: y :: rest) hall]

/-- Exact stability equivalence for `kMergeSort` on timestamps (Astra Consultation #13 §2):
    proves `kMergeSort (fun a b => decide (a.1 ≤ b.1)) xs = sortTimed xs` WITHOUT antisymmetry,
    preserving exact order of equal-timestamp pairs for `noSustainedWarmingAux`! -/
theorem kMergeSort_timed_eq_sortTimed (xs : List (ℚ × ℚ)) :
    kMergeSort (fun a b => decide (a.1 ≤ b.1)) xs = sortTimed xs := by
  unfold kMergeSort
  rw [kMergeAll_eq_sortTimed_flatten xs.length (xs.map fun x => [x]) (by simp) (by
    intro r hr
    rcases List.mem_map.mp hr with ⟨x, _, rfl⟩
    exact List.pairwise_singleton _ x), map_singleton_flatten]

/-- Fast `O(M)` chronological / `O(M log M)` kernel-reducible stable merge sort,
    proved unconditionally equal to `ClosedLoop.sortTimed`. -/
def fastSortTimed (xs : List (ℚ × ℚ)) : List (ℚ × ℚ) :=
  if isNondecreasingTimed xs then xs else kMergeSort (fun a b => decide (a.1 ≤ b.1)) xs

theorem fastSortTimed_eq_sortTimed (xs : List (ℚ × ℚ)) :
    fastSortTimed xs = sortTimed xs := by
  unfold fastSortTimed
  cases hnd : isNondecreasingTimed xs with
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact kMergeSort_timed_eq_sortTimed xs
  | true =>
      simp only [↓reduceIte]
      exact (sortTimed_of_pairwise xs (isNondecreasingTimed_pairwise xs hnd)).symm

/-! ## 3. Exact Filter-Before-Sort Settlement & Freshness Guard (Astra #13 §2) -/

private lemma sortTimed_perm (xs : List (ℚ × ℚ)) : (sortTimed xs).Perm xs := by
  rw [← kMergeSort_timed_eq_sortTimed xs]
  exact kMergeSort_perm _ xs

private lemma insertTimed_of_le_all (a : ℚ × ℚ) :
    ∀ l : List (ℚ × ℚ), (∀ z ∈ l, a.1 ≤ z.1) → insertTimed a l = a :: l
  | [], _ => rfl
  | z :: zs, hall => by
      have h : a.1 ≤ z.1 := hall z (List.mem_cons_self ..)
      simp [insertTimed, h]

private lemma filter_insertTimed_of_pairwise (pred : (ℚ × ℚ) → Bool) (a : ℚ × ℚ) :
    ∀ l : List (ℚ × ℚ),
      List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) l →
      (insertTimed a l).filter pred =
        if pred a then insertTimed a (l.filter pred) else l.filter pred
  | [], _ => by
      cases hp : pred a <;> simp [insertTimed, hp]
  | y :: ys, hpw => by
      rw [List.pairwise_cons] at hpw
      by_cases h : a.1 ≤ y.1
      · simp only [insertTimed, decide_eq_true h, ↓reduceIte, List.filter_cons]
        cases hpa : pred a with
        | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
        | true =>
            simp only [↓reduceIte]
            cases hpy : pred y with
            | true =>
                simp [insertTimed, h]
            | false =>
                have hall : ∀ z ∈ ys.filter pred, a.1 ≤ z.1 := by
                  intro z hz
                  exact le_trans h (hpw.1 z (List.mem_filter.mp hz).1)
                exact (insertTimed_of_le_all a (ys.filter pred) hall).symm
      · simp only [insertTimed, decide_eq_false h, Bool.false_eq_true, ↓reduceIte, List.filter_cons]
        have ih := filter_insertTimed_of_pairwise pred a ys hpw.2
        cases hpa : pred a with
        | false =>
            rw [hpa] at ih
            simp only [Bool.false_eq_true, ↓reduceIte] at ih
            cases hpy : pred y <;> simp [ih]
        | true =>
            rw [hpa] at ih
            simp only [↓reduceIte] at ih
            cases hpy : pred y with
            | true =>
                simp [insertTimed, h, ih]
            | false =>
                exact ih

/-- Exact filter/sort commutation for `sortTimed` (preserves multiplicity, endpoints, and
    equal-timestamp order!). -/
theorem filter_sortTimed (pred : (ℚ × ℚ) → Bool) :
    ∀ xs : List (ℚ × ℚ), (sortTimed xs).filter pred = sortTimed (xs.filter pred)
  | [] => rfl
  | x :: xs => by
      simp only [sortTimed, List.filter_cons]
      rw [filter_insertTimed_of_pairwise pred x (sortTimed xs) (sortTimed_pairwise xs),
        filter_sortTimed pred xs]
      cases hpx : pred x <;> simp [sortTimed]

private lemma pairwise_le_last {l : List (ℚ × ℚ)} {pLast : ℚ × ℚ}
    (hpw : List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) l)
    (hlast : l.getLast? = some pLast) :
    ∀ p ∈ l, p.1 ≤ pLast.1 := by
  induction l generalizing pLast with
  | nil => simp at hlast
  | cons x xs ih =>
      cases xs with
      | nil =>
          simp only [List.getLast?_singleton, Option.some.injEq] at hlast
          subst hlast
          intro p hp
          simp only [List.mem_singleton] at hp
          subst hp
          exact le_refl _
      | cons y ys =>
          rw [List.pairwise_cons] at hpw
          have hlast' : (y :: ys).getLast? = some pLast := by
            simpa [List.getLast?_cons_cons] using hlast
          have hmemLast : pLast ∈ y :: ys := List.mem_of_getLast? hlast'
          intro p hp
          rcases List.mem_cons.mp hp with rfl | hp'
          · exact hpw.1 pLast hmemLast
          · exact ih hpw.2 hlast' p hp'

private lemma getLast?_filter_of_last_pred {α : Type} (pred : α → Bool) :
    ∀ (l : List α) (x : α), l.getLast? = some x → pred x = true →
      (l.filter pred).getLast? = some x
  | [], _, h, _ => by simp at h
  | [a], x, h, hp => by
      simp only [List.getLast?_singleton, Option.some.injEq] at h
      subst h
      simp [hp]
  | a :: b :: xs, x, h, hp => by
      have h' : (b :: xs).getLast? = some x := by simpa [List.getLast?_cons_cons] using h
      have ih := getLast?_filter_of_last_pred pred (b :: xs) x h' hp
      have hne : (b :: xs).filter pred ≠ [] := by
        intro hemp; rw [hemp] at ih; simp at ih
      rw [List.filter_cons]
      cases pred a with
      | false => exact ih
      | true =>
          cases hf : (b :: xs).filter pred with
          | nil => exact absurd hf hne
          | cons y ys =>
              rw [hf] at ih
              simpa [List.getLast?_cons_cons] using ih

/-- Fast `O(M)` pre-filtered zero-load power channel verifier (Astra #13 §2):
    - Checks `allLeEnd : rawPts.all (·.1 ≤ tEnd)` in `O(M)` (closes the freshness trap!);
    - Filters `rawPts` to `[b1Start, tEnd]` BEFORE sorting;
    - Uses `fastSortTimed` on the small trailing window only! -/
def fastCheckZeroLoadPowerChannel
    (rawPts : List (ℚ × ℚ))
    (b1Start b1End tEnd : ℚ)
    (minBlockSamples : ℕ)
    (maxGap offPowerTol : ℚ) : Bool :=
  if minBlockSamples = 0 then
    checkZeroLoadPowerChannel rawPts b1Start b1End tEnd minBlockSamples maxGap offPowerTol
  else
    let allLeEnd := rawPts.all fun p => decide (p.1 ≤ tEnd)
    let inWin := rawPts.filter fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd)
    let ptsWin := fastSortTimed inWin
    let b1 := ptsWin.filter fun p => decide (b1Start ≤ p.1) && decide (p.1 < b1End)
    let b2 := ptsWin.filter fun p => decide (b1End ≤ p.1) && decide (p.1 ≤ tEnd)
    allLeEnd &&
    decide (minBlockSamples ≤ b1.length) &&
    decide (minBlockSamples ≤ b2.length) &&
    b1.all (fun p => decide (-offPowerTol ≤ p.2) && decide (p.2 ≤ offPowerTol)) &&
    b2.all (fun p => decide (-offPowerTol ≤ p.2) && decide (p.2 ≤ offPowerTol)) &&
    consecutiveGapsBounded maxGap ([b1Start] ++ b1.map (·.1) ++ [b1End]) &&
    consecutiveGapsBounded maxGap ([b1End] ++ b2.map (·.1) ++ [tEnd]) &&
    (match lastOption? b2 with
     | none => false
     | some (tLast, _) => decide (0 ≤ tEnd - tLast) && decide (tEnd - tLast ≤ maxGap))

private lemma win_filter_b1_eq (rawPts : List (ℚ × ℚ)) {b1Start b1End tEnd : ℚ}
    (h12 : b1End ≤ tEnd) :
    ((sortTimed (rawPts.filter fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd))).filter
      fun p => decide (b1Start ≤ p.1) && decide (p.1 < b1End)) =
    ((sortTimed rawPts).filter fun p => decide (b1Start ≤ p.1) && decide (p.1 < b1End)) := by
  rw [← filter_sortTimed, List.filter_filter]
  apply List.filter_congr
  intro p _
  by_cases h1 : b1Start ≤ p.1 <;> by_cases h2 : p.1 < b1End <;> by_cases h3 : p.1 ≤ tEnd
  · simp [h1, h2, h3]
  · exact absurd (le_trans (le_of_lt h2) h12) h3
  · simp [h1, h2, h3]
  · simp [h1, h2, h3]
  · simp [h1, h2, h3]
  · simp [h1, h2, h3]
  · simp [h1, h2, h3]
  · simp [h1, h2, h3]

private lemma win_filter_b2_eq (rawPts : List (ℚ × ℚ)) {b1Start b1End tEnd : ℚ}
    (h12 : b1Start ≤ b1End) :
    ((sortTimed (rawPts.filter fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd))).filter
      fun p => decide (b1End ≤ p.1) && decide (p.1 ≤ tEnd)) =
    ((sortTimed rawPts).filter fun p => decide (b1End ≤ p.1) && decide (p.1 ≤ tEnd)) := by
  rw [← filter_sortTimed, List.filter_filter]
  apply List.filter_congr
  intro p _
  by_cases h1 : b1Start ≤ p.1 <;> by_cases h2 : b1End ≤ p.1 <;> by_cases h3 : p.1 ≤ tEnd
  · simp [h1, h2, h3]
  · simp [h1, h2, h3]
  · simp [h1, h2, h3]
  · simp [h1, h2, h3]
  · exact absurd (le_trans h12 h2) h1
  · exact absurd (le_trans h12 h2) h1
  · simp [h1, h2, h3]
  · simp [h1, h2, h3]

/-- Exact unconditional equivalence for `fastCheckZeroLoadPowerChannel` whenever `b1Start ≤ b1End ≤ tEnd`. -/
theorem fastCheckZeroLoadPowerChannel_eq
    (rawPts : List (ℚ × ℚ))
    {b1Start b1End tEnd : ℚ}
    (h1 : b1Start ≤ b1End) (h2 : b1End ≤ tEnd)
    (minBlockSamples : ℕ) (maxGap offPowerTol : ℚ) :
    fastCheckZeroLoadPowerChannel rawPts b1Start b1End tEnd minBlockSamples maxGap offPowerTol =
    checkZeroLoadPowerChannel rawPts b1Start b1End tEnd minBlockSamples maxGap offPowerTol := by
  unfold fastCheckZeroLoadPowerChannel
  by_cases hm0 : minBlockSamples = 0
  · simp [hm0]
  · simp only [hm0, ↓reduceIte]
    unfold checkZeroLoadPowerChannel
    dsimp only
    rw [fastSortTimed_eq_sortTimed, win_filter_b1_eq rawPts h2, win_filter_b2_eq rawPts h1,
      lastOption?_eq_getLast?, lastOption?_eq_getLast?]
    have hperm0 : (sortTimed rawPts).Perm rawPts := sortTimed_perm rawPts
    have hpw0 : List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) (sortTimed rawPts) := sortTimed_pairwise rawPts
    generalize sortTimed rawPts = pts at hperm0 hpw0 ⊢
    have hperm : pts.Perm rawPts := hperm0
    have hpw : List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) pts := hpw0
    let p1 : (ℚ × ℚ) → Bool := fun p => decide (b1Start ≤ p.1) && decide (p.1 < b1End)
    let p2 : (ℚ × ℚ) → Bool := fun p => decide (b1End ≤ p.1) && decide (p.1 ≤ tEnd)
    change (rawPts.all (fun p => decide (p.1 ≤ tEnd)) &&
      decide (minBlockSamples ≤ (pts.filter p1).length) &&
      decide (minBlockSamples ≤ (pts.filter p2).length) &&
      (pts.filter p1).all (fun p => decide (-offPowerTol ≤ p.2) && decide (p.2 ≤ offPowerTol)) &&
      (pts.filter p2).all (fun p => decide (-offPowerTol ≤ p.2) && decide (p.2 ≤ offPowerTol)) &&
      consecutiveGapsBounded maxGap ([b1Start] ++ (pts.filter p1).map (·.1) ++ [b1End]) &&
      consecutiveGapsBounded maxGap ([b1End] ++ (pts.filter p2).map (·.1) ++ [tEnd]) &&
      (match (pts.filter p2).getLast? with
       | none => false
       | some (tLast, _) => decide (0 ≤ tEnd - tLast) && decide (tEnd - tLast ≤ maxGap))) =
      (decide (minBlockSamples ≤ (pts.filter p1).length) &&
      decide (minBlockSamples ≤ (pts.filter p2).length) &&
      (pts.filter p1).all (fun p => decide (-offPowerTol ≤ p.2) && decide (p.2 ≤ offPowerTol)) &&
      (pts.filter p2).all (fun p => decide (-offPowerTol ≤ p.2) && decide (p.2 ≤ offPowerTol)) &&
      consecutiveGapsBounded maxGap ([b1Start] ++ (pts.filter p1).map (·.1) ++ [b1End]) &&
      consecutiveGapsBounded maxGap ([b1End] ++ (pts.filter p2).map (·.1) ++ [tEnd]) &&
      (match pts.getLast? with
       | none => false
       | some (tLast, _) => decide (0 ≤ tEnd - tLast) && decide (tEnd - tLast ≤ maxGap)))
    apply Bool.eq_iff_iff.mpr
    simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨⟨⟨⟨⟨⟨⟨hallEnd, hn1⟩, hn2⟩, hb1⟩, hb2⟩, hg1⟩, hg2⟩, hfresh⟩
      refine ⟨⟨⟨⟨⟨⟨hn1, hn2⟩, hb1⟩, hb2⟩, hg1⟩, hg2⟩, ?_⟩
      cases hglB2 : (pts.filter p2).getLast? with
      | none => rw [hglB2] at hfresh; exact Bool.noConfusion hfresh
      | some pB2 =>
          rw [hglB2] at hfresh
          have hmemB2 : pB2 ∈ pts.filter p2 := List.mem_of_getLast? hglB2
          have hmemPts : pB2 ∈ pts := (List.mem_filter.mp hmemB2).1
          have hnePts : pts ≠ [] := fun h => by rw [h] at hmemPts; simp at hmemPts
          cases hglPts : pts.getLast? with
          | none => exact absurd (List.getLast?_eq_none_iff.mp hglPts) hnePts
          | some pLast =>
              have hleLast : pB2.1 ≤ pLast.1 := pairwise_le_last hpw hglPts pB2 hmemPts
              have hmemRaw : pLast ∈ rawPts := hperm.subset (List.mem_of_getLast? hglPts)
              have hlastLeEnd : pLast.1 ≤ tEnd := hallEnd pLast hmemRaw
              have hb1LeB2 : b1End ≤ pB2.1 := by
                have hf := (List.mem_filter.mp hmemB2).2
                dsimp only [p2] at hf
                simp only [Bool.and_eq_true, decide_eq_true_eq] at hf
                exact hf.1
              have hpLastPred : p2 pLast = true := by
                dsimp only [p2]
                simp only [Bool.and_eq_true, decide_eq_true_eq]
                exact ⟨le_trans hb1LeB2 hleLast, hlastLeEnd⟩
              have hsame := getLast?_filter_of_last_pred p2 pts pLast hglPts hpLastPred
              rw [hglB2] at hsame
              simp only [Option.some.injEq] at hsame
              subst hsame
              exact hfresh
    · rintro ⟨⟨⟨⟨⟨⟨hn1, hn2⟩, hb1⟩, hb2⟩, hg1⟩, hg2⟩, hfresh⟩
      cases hglPts : pts.getLast? with
      | none => rw [hglPts] at hfresh; exact Bool.noConfusion hfresh
      | some pLast =>
          rw [hglPts] at hfresh
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hfresh
          have hlastLeEnd : pLast.1 ≤ tEnd := sub_nonneg.mp hfresh.1
          have hallEnd : ∀ p ∈ rawPts, p.1 ≤ tEnd := fun p hp =>
            le_trans (pairwise_le_last hpw hglPts p (hperm.symm.subset hp)) hlastLeEnd
          have hb2Ne : pts.filter p2 ≠ [] := by
            intro hemp; rw [hemp] at hn2; simp at hn2; omega
          cases hglB2 : (pts.filter p2).getLast? with
          | none => exact absurd (List.getLast?_eq_none_iff.mp hglB2) hb2Ne
          | some pB2 =>
              have hmemB2 : pB2 ∈ pts.filter p2 := List.mem_of_getLast? hglB2
              have hleLast : pB2.1 ≤ pLast.1 :=
                pairwise_le_last hpw hglPts pB2 (List.mem_filter.mp hmemB2).1
              have hb1LeB2 : b1End ≤ pB2.1 := by
                have hf := (List.mem_filter.mp hmemB2).2
                dsimp only [p2] at hf
                simp only [Bool.and_eq_true, decide_eq_true_eq] at hf
                exact hf.1
              have hpLastPred : p2 pLast = true := by
                dsimp only [p2]
                simp only [Bool.and_eq_true, decide_eq_true_eq]
                exact ⟨le_trans hb1LeB2 hleLast, hlastLeEnd⟩
              have hsame := getLast?_filter_of_last_pred p2 pts pLast hglPts hpLastPred
              rw [hglB2] at hsame
              simp only [Option.some.injEq] at hsame
              subst hsame
              refine ⟨⟨⟨⟨⟨⟨⟨hallEnd, hn1⟩, hn2⟩, hb1⟩, hb2⟩, hg1⟩, hg2⟩, ?_⟩
              simp [hfresh.1, hfresh.2]

/-- Fast exact-rational settlement-evidence verifier (Astra #13 §2):
    filters `T2`, `P_a`, and `P_b` to `[b1Start, tEnd]` BEFORE sorting while preserving the
    exact freshness semantics of `ClosedLoop.checkSettlementEvidenceFrom` via `all (·.1 ≤ tEnd)`. -/
def fastCheckSettlementEvidenceFrom
    (firstOff : Option ℚ)
    (tEnd : ℚ)
    (rawPts rawPaPts rawPbPts : List (ℚ × ℚ))
    (minBlockSamples : ℕ := 10)
    (maxGap : ℚ := 5)
    (driftTol : ℚ := mkRat 1 200)
    (minBlockDur : ℚ := 60)
    (maxBlockDur : ℚ := 300)
    (offPowerTol : ℚ := mkRat 1 1000) : Bool :=
  decide (1 ≤ minBlockSamples) &&
  decide (0 < maxGap) &&
  decide (0 ≤ driftTol) &&
  decide (0 < minBlockDur) &&
  decide (minBlockDur ≤ maxBlockDur) &&
  decide (0 ≤ offPowerTol) &&
  match firstOff with
  | some tOff =>
      let blockL := ratMin ((tEnd - tOff) * mkRat 1 2) maxBlockDur
      if decide (minBlockDur ≤ blockL) then
        let b1Start := tEnd - 2 * blockL
        let b1End := tEnd - blockL
        let allLeEnd := rawPts.all fun p => decide (p.1 ≤ tEnd)
        let inWin := rawPts.filter fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd)
        let ptsWin := fastSortTimed inWin
        let b1 := ptsWin.filter fun p => decide (b1Start ≤ p.1) && decide (p.1 < b1End)
        let b2 := ptsWin.filter fun p => decide (b1End ≤ p.1) && decide (p.1 ≤ tEnd)
        let n1 := b1.length
        let n2 := b2.length
        let s1 := sumBlockValues b1
        let s2 := sumBlockValues b2
        let n1q : ℚ := (n1 : ℚ)
        let n2q : ℚ := (n2 : ℚ)
        let diff := s2 * n1q - s1 * n2q
        let bound := driftTol * n1q * n2q
        allLeEnd &&
        decide (minBlockSamples ≤ n1) &&
        decide (minBlockSamples ≤ n2) &&
        b1.all (fun p => decide (0 < p.2)) &&
        b2.all (fun p => decide (0 < p.2)) &&
        consecutiveGapsBounded maxGap ([b1Start] ++ b1.map (·.1) ++ [b1End]) &&
        consecutiveGapsBounded maxGap ([b1End] ++ b2.map (·.1) ++ [tEnd]) &&
        (match lastOption? b2 with
         | none => false
         | some (tLast, _) => decide (0 ≤ tEnd - tLast) && decide (tEnd - tLast ≤ maxGap)) &&
        decide (-bound ≤ diff) &&
        decide (diff ≤ bound) &&
        fastCheckZeroLoadPowerChannel rawPaPts b1Start b1End tEnd minBlockSamples maxGap offPowerTol &&
        fastCheckZeroLoadPowerChannel rawPbPts b1Start b1End tEnd minBlockSamples maxGap offPowerTol
      else
        false
  | none => false

/-- Unconditional exact `Bool` equality: `fastCheckSettlementEvidenceFrom = checkSettlementEvidenceFrom`! -/
theorem fastCheckSettlementEvidenceFrom_eq
    (firstOff : Option ℚ) (tEnd : ℚ)
    (rawPts rawPaPts rawPbPts : List (ℚ × ℚ))
    (minBlockSamples : ℕ) (maxGap driftTol minBlockDur maxBlockDur offPowerTol : ℚ) :
    fastCheckSettlementEvidenceFrom firstOff tEnd rawPts rawPaPts rawPbPts
      minBlockSamples maxGap driftTol minBlockDur maxBlockDur offPowerTol =
    checkSettlementEvidenceFrom firstOff tEnd rawPts rawPaPts rawPbPts
      minBlockSamples maxGap driftTol minBlockDur maxBlockDur offPowerTol := by
  unfold fastCheckSettlementEvidenceFrom checkSettlementEvidenceFrom
  by_cases hpre :
      (decide (1 ≤ minBlockSamples) && decide (0 < maxGap) && decide (0 ≤ driftTol) &&
       decide (0 < minBlockDur) && decide (minBlockDur ≤ maxBlockDur) && decide (0 ≤ offPowerTol)) = true
  · rw [hpre]
    simp only [Bool.true_and]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hpre
    obtain ⟨⟨⟨⟨⟨hminS, _⟩, _⟩, hminDurPos⟩, _⟩, _⟩ := hpre
    cases firstOff with
    | none => rfl
    | some tOff =>
        dsimp only
        set blockL := ratMin ((tEnd - tOff) * mkRat 1 2) maxBlockDur
        by_cases hbl : minBlockDur ≤ blockL
        · have hblPos : 0 < blockL := lt_of_lt_of_le hminDurPos hbl
          have h12 : tEnd - 2 * blockL ≤ tEnd - blockL := by linarith
          have h23 : tEnd - blockL ≤ tEnd := by linarith
          simp only [decide_eq_true hbl, ↓reduceIte, Bool.true_and]
          rw [fastSortTimed_eq_sortTimed, win_filter_b1_eq rawPts h23, win_filter_b2_eq rawPts h12,
            fastCheckZeroLoadPowerChannel_eq rawPaPts h12 h23,
            fastCheckZeroLoadPowerChannel_eq rawPbPts h12 h23,
            lastOption?_eq_getLast?, lastOption?_eq_getLast?]
          have hperm0 : (sortTimed rawPts).Perm rawPts := sortTimed_perm rawPts
          have hpw0 : List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) (sortTimed rawPts) := sortTimed_pairwise rawPts
          generalize sortTimed rawPts = pts at hperm0 hpw0 ⊢
          have hperm : pts.Perm rawPts := hperm0
          have hpw : List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) pts := hpw0
          let p1 : (ℚ × ℚ) → Bool := fun p => decide (tEnd - 2 * blockL ≤ p.1) && decide (p.1 < tEnd - blockL)
          let p2 : (ℚ × ℚ) → Bool := fun p => decide (tEnd - blockL ≤ p.1) && decide (p.1 ≤ tEnd)
          change (rawPts.all (fun p => decide (p.1 ≤ tEnd)) &&
            decide (minBlockSamples ≤ (pts.filter p1).length) &&
            decide (minBlockSamples ≤ (pts.filter p2).length) &&
            (pts.filter p1).all (fun p => decide (0 < p.2)) &&
            (pts.filter p2).all (fun p => decide (0 < p.2)) &&
            consecutiveGapsBounded maxGap ([tEnd - 2 * blockL] ++ (pts.filter p1).map (·.1) ++ [tEnd - blockL]) &&
            consecutiveGapsBounded maxGap ([tEnd - blockL] ++ (pts.filter p2).map (·.1) ++ [tEnd]) &&
            (match (pts.filter p2).getLast? with
             | none => false
             | some (tLast, _) => decide (0 ≤ tEnd - tLast) && decide (tEnd - tLast ≤ maxGap)) &&
            decide (-(driftTol * ((pts.filter p1).length : ℚ) * ((pts.filter p2).length : ℚ)) ≤
              sumBlockValues (pts.filter p2) * ((pts.filter p1).length : ℚ) -
              sumBlockValues (pts.filter p1) * ((pts.filter p2).length : ℚ)) &&
            decide (sumBlockValues (pts.filter p2) * ((pts.filter p1).length : ℚ) -
              sumBlockValues (pts.filter p1) * ((pts.filter p2).length : ℚ) ≤
              driftTol * ((pts.filter p1).length : ℚ) * ((pts.filter p2).length : ℚ)) &&
            checkZeroLoadPowerChannel rawPaPts (tEnd - 2 * blockL) (tEnd - blockL) tEnd minBlockSamples maxGap offPowerTol &&
            checkZeroLoadPowerChannel rawPbPts (tEnd - 2 * blockL) (tEnd - blockL) tEnd minBlockSamples maxGap offPowerTol) =
            (decide (minBlockSamples ≤ (pts.filter p1).length) &&
            decide (minBlockSamples ≤ (pts.filter p2).length) &&
            (pts.filter p1).all (fun p => decide (0 < p.2)) &&
            (pts.filter p2).all (fun p => decide (0 < p.2)) &&
            consecutiveGapsBounded maxGap ([tEnd - 2 * blockL] ++ (pts.filter p1).map (·.1) ++ [tEnd - blockL]) &&
            consecutiveGapsBounded maxGap ([tEnd - blockL] ++ (pts.filter p2).map (·.1) ++ [tEnd]) &&
            (match pts.getLast? with
             | none => false
             | some (tLast, _) => decide (0 ≤ tEnd - tLast) && decide (tEnd - tLast ≤ maxGap)) &&
            decide (-(driftTol * ((pts.filter p1).length : ℚ) * ((pts.filter p2).length : ℚ)) ≤
              sumBlockValues (pts.filter p2) * ((pts.filter p1).length : ℚ) -
              sumBlockValues (pts.filter p1) * ((pts.filter p2).length : ℚ)) &&
            decide (sumBlockValues (pts.filter p2) * ((pts.filter p1).length : ℚ) -
              sumBlockValues (pts.filter p1) * ((pts.filter p2).length : ℚ) ≤
              driftTol * ((pts.filter p1).length : ℚ) * ((pts.filter p2).length : ℚ)) &&
            checkZeroLoadPowerChannel rawPaPts (tEnd - 2 * blockL) (tEnd - blockL) tEnd minBlockSamples maxGap offPowerTol &&
            checkZeroLoadPowerChannel rawPbPts (tEnd - 2 * blockL) (tEnd - blockL) tEnd minBlockSamples maxGap offPowerTol)
          apply Bool.eq_iff_iff.mpr
          simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
          constructor
          · rintro ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hallEnd, hn1⟩, hn2⟩, hb1⟩, hb2⟩, hg1⟩, hg2⟩, hfresh⟩, hd1⟩, hd2⟩, hpa⟩, hpb⟩
            refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hn1, hn2⟩, hb1⟩, hb2⟩, hg1⟩, hg2⟩, ?_⟩, hd1⟩, hd2⟩, hpa⟩, hpb⟩
            cases hglB2 : (pts.filter p2).getLast? with
            | none => rw [hglB2] at hfresh; exact Bool.noConfusion hfresh
            | some pB2 =>
                rw [hglB2] at hfresh
                have hmemB2 : pB2 ∈ pts.filter p2 := List.mem_of_getLast? hglB2
                have hmemPts : pB2 ∈ pts := (List.mem_filter.mp hmemB2).1
                have hnePts : pts ≠ [] := fun h => by rw [h] at hmemPts; simp at hmemPts
                cases hglPts : pts.getLast? with
                | none => exact absurd (List.getLast?_eq_none_iff.mp hglPts) hnePts
                | some pLast =>
                    have hleLast : pB2.1 ≤ pLast.1 := pairwise_le_last hpw hglPts pB2 hmemPts
                    have hlastLeEnd : pLast.1 ≤ tEnd := hallEnd pLast (hperm.subset (List.mem_of_getLast? hglPts))
                    have hb1LeB2 : tEnd - blockL ≤ pB2.1 := by
                      have hf := (List.mem_filter.mp hmemB2).2
                      dsimp only [p2] at hf
                      simp only [Bool.and_eq_true, decide_eq_true_eq] at hf
                      exact hf.1
                    have hpLastPred : p2 pLast = true := by
                      dsimp only [p2]
                      simp only [Bool.and_eq_true, decide_eq_true_eq]
                      exact ⟨le_trans hb1LeB2 hleLast, hlastLeEnd⟩
                    have hsame := getLast?_filter_of_last_pred p2 pts pLast hglPts hpLastPred
                    rw [hglB2] at hsame
                    simp only [Option.some.injEq] at hsame
                    subst hsame
                    exact hfresh
          · rintro ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hn1, hn2⟩, hb1⟩, hb2⟩, hg1⟩, hg2⟩, hfresh⟩, hd1⟩, hd2⟩, hpa⟩, hpb⟩
            cases hglPts : pts.getLast? with
            | none => rw [hglPts] at hfresh; exact Bool.noConfusion hfresh
            | some pLast =>
                rw [hglPts] at hfresh
                simp only [Bool.and_eq_true, decide_eq_true_eq] at hfresh
                have hlastLeEnd : pLast.1 ≤ tEnd := sub_nonneg.mp hfresh.1
                have hallEnd : ∀ p ∈ rawPts, p.1 ≤ tEnd := fun p hp =>
                  le_trans (pairwise_le_last hpw hglPts p (hperm.symm.subset hp)) hlastLeEnd
                have hb2Ne : pts.filter p2 ≠ [] := by
                  intro hemp; rw [hemp] at hn2; simp at hn2; omega
                cases hglB2 : (pts.filter p2).getLast? with
                | none => exact absurd (List.getLast?_eq_none_iff.mp hglB2) hb2Ne
                | some pB2 =>
                    have hmemB2 : pB2 ∈ pts.filter p2 := List.mem_of_getLast? hglB2
                    have hleLast : pB2.1 ≤ pLast.1 :=
                      pairwise_le_last hpw hglPts pB2 (List.mem_filter.mp hmemB2).1
                    have hb1LeB2 : tEnd - blockL ≤ pB2.1 := by
                      have hf := (List.mem_filter.mp hmemB2).2
                      dsimp only [p2] at hf
                      simp only [Bool.and_eq_true, decide_eq_true_eq] at hf
                      exact hf.1
                    have hpLastPred : p2 pLast = true := by
                      dsimp only [p2]
                      simp only [Bool.and_eq_true, decide_eq_true_eq]
                      exact ⟨le_trans hb1LeB2 hleLast, hlastLeEnd⟩
                    have hsame := getLast?_filter_of_last_pred p2 pts pLast hglPts hpLastPred
                    rw [hglB2] at hsame
                    simp only [Option.some.injEq] at hsame
                    subst hsame
                    refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hallEnd, hn1⟩, hn2⟩, hb1⟩, hb2⟩, hg1⟩, hg2⟩, ?_⟩, hd1⟩, hd2⟩, hpa⟩, hpb⟩
                    simp [hfresh.1, hfresh.2]
        · simp [hbl]
  · have hfalse :
        (decide (1 ≤ minBlockSamples) && decide (0 < maxGap) && decide (0 ≤ driftTol) &&
         decide (0 < minBlockDur) && decide (minBlockDur ≤ maxBlockDur) && decide (0 ≤ offPowerTol)) = false := by
      cases h : (decide (1 ≤ minBlockSamples) && decide (0 < maxGap) && decide (0 ≤ driftTol) &&
         decide (0 < minBlockDur) && decide (minBlockDur ≤ maxBlockDur) && decide (0 ≤ offPowerTol))
      · rfl
      · exact absurd h hpre
    rw [hfalse]
    simp

/-! ## 4. Fast `T2` Support, Cooling Direction, `fastCheckTraceChain`, & `fastCheckChunkAssembly` -/

def fastHasColdWarmAndInteriorT2SupportFrom
    (pts : List (ℚ × ℚ)) (tColdMax tWarmMin maxAllowedGap : ℚ) : Bool :=
  decide (0 < tColdMax) &&
  decide (tColdMax < tWarmMin) &&
  decide (0 < maxAllowedGap) &&
  let vals := pts.map (·.2)
  let interior := vals.filter fun t => decide (tColdMax ≤ t) && decide (t ≤ tWarmMin)
  let grid := [tColdMax] ++ fastSortRats interior ++ [tWarmMin]
  vals.all (fun t => decide (0 < t)) &&
  vals.any (fun t => decide (0 < t) && decide (t ≤ tColdMax)) &&
  vals.any (fun t => decide (tWarmMin ≤ t)) &&
  consecutiveGapsBounded maxAllowedGap grid

theorem fastHasColdWarmAndInteriorT2SupportFrom_eq
    (pts : List (ℚ × ℚ)) (tColdMax tWarmMin maxAllowedGap : ℚ) :
    fastHasColdWarmAndInteriorT2SupportFrom pts tColdMax tWarmMin maxAllowedGap =
    hasColdWarmAndInteriorT2SupportFrom pts tColdMax tWarmMin maxAllowedGap := by
  unfold fastHasColdWarmAndInteriorT2SupportFrom hasColdWarmAndInteriorT2SupportFrom
  dsimp only
  rw [fastSortRats_eq_sortRats]

def fastHasCoolingDirectionFrom
    (pts : List (ℚ × ℚ)) (tColdMax tWarmMin : ℚ) (noiseTol : ℚ := 1) : Bool :=
  decide (0 ≤ noiseTol) &&
  decide (0 < tColdMax) &&
  pts.all (fun p => decide (0 < p.2)) &&
  match fastSortTimed pts with
  | [] => false
  | [_] => false
  | (t0, v0) :: rest =>
      match lastOption? ((t0, v0) :: rest) with
      | none => false
      | some (_, vLast) =>
          let warmEvents := ((t0, v0) :: rest).filter (fun p => decide (tWarmMin ≤ p.2))
          let coldEvents := ((t0, v0) :: rest).filter (fun p => decide (p.2 ≤ tColdMax))
          match warmEvents.head?, lastOption? coldEvents with
          | some (tWarmFirst, _), some (tColdLast, _) =>
              decide (tWarmMin - noiseTol ≤ v0) &&
              decide (vLast ≤ tColdMax + noiseTol) &&
              decide (vLast < v0) &&
              decide (tWarmFirst < tColdLast) &&
              noSustainedWarmingAux noiseTol v0 rest
          | _, _ => false

theorem fastHasCoolingDirectionFrom_eq
    (pts : List (ℚ × ℚ)) (tColdMax tWarmMin noiseTol : ℚ) :
    fastHasCoolingDirectionFrom pts tColdMax tWarmMin noiseTol =
    hasCoolingDirectionFrom pts tColdMax tWarmMin noiseTol := by
  unfold fastHasCoolingDirectionFrom hasCoolingDirectionFrom
  rw [fastSortTimed_eq_sortTimed]
  cases sortTimed pts with
  | nil => rfl
  | cons p rest =>
      cases rest with
      | nil => rfl
      | cons p2 rest2 =>
          simp only [lastOption?_eq_getLast?]
          rfl

/-- Fast per-chunk trace chain verifier using `fastNodupIds`, proved unconditionally equal to
    `ClosedLoop.checkTraceChain`. -/
def fastCheckTraceChain (certs : List StepCertificate) (requireFreshStart : Bool := true) : Bool :=
  match certs with
  | [] => false
  | c₀ :: _ =>
      (!requireFreshStart || decide (c₀.priorUniqueCount = 0)) &&
      certs.all (fun c => checkStepCertificate c && activeStepHasSubcerts c) &&
      checkChainLinks certs &&
      fastNodupIds (chainEventIds certs)

theorem fastCheckTraceChain_eq (certs : List StepCertificate) (requireFreshStart : Bool) :
    fastCheckTraceChain certs requireFreshStart = checkTraceChain certs requireFreshStart := by
  cases certs with
  | nil => rfl
  | cons c₀ rest =>
      unfold fastCheckTraceChain checkTraceChain
      rw [fastNodupIds_eq_nodupIds]

theorem fastCheckTraceChain_of_true {certs : List StepCertificate}
    (h : fastCheckTraceChain certs true = true) :
    fastCheckTraceChain certs false = true := by
  cases certs with
  | nil => simp [fastCheckTraceChain] at h
  | cons c₀ rest =>
      simp only [fastCheckTraceChain, Bool.and_eq_true, Bool.not_true, Bool.false_or,
        Bool.not_false, Bool.true_or, true_and] at h ⊢
      exact ⟨⟨h.1.1.2, h.1.2⟩, h.2⟩

/-- Fast compositional global assembly verifier, proved unconditionally equal to
    `ClosedLoop.checkChunkAssembly` (Astra Consultation #13 §3). -/
def fastCheckChunkAssembly
    (summaries : List ChunkSummary)
    (requireFreshStart : Bool := true)
    (requireNominalDescent : Bool := false)
    (requireSettlementEvidence : Bool := false)
    (tColdMax : ℚ := mkRat 9 2)
    (tWarmMin : ℚ := 280)
    (maxAllowedTempGap : ℚ := 5)
    (coolingNoiseTol : ℚ := 1)
    (settleMinBlockSamples : ℕ := 10)
    (settleMaxGap : ℚ := 5)
    (settleDriftTol : ℚ := mkRat 1 200) : Bool :=
  match summaries, lastOption? summaries with
  | s₀ :: _, some sLast =>
      summaries.all (fun s => decide (0 < s.nSteps)) &&
      (!requireFreshStart || decide (s₀.first.priorUniqueCount = 0)) &&
      checkSummarySeams requireNominalDescent summaries &&
      fastNodupIds (summaries.flatMap (·.eventIds)) &&
      (!requireNominalDescent ||
        ((decide (s₀.first.lifecyclePhase = LifecyclePhase.PreEngage) ||
          decide (s₀.first.lifecyclePhase = LifecyclePhase.ActiveContinuousHeating)) &&
         decide (sLast.last.lifecyclePhase = LifecyclePhase.RunComplete) &&
         decide (sLast.last.actuatorMode = ActuatorMode.Track) &&
         decide (sLast.last.powerW = 0) &&
         decide (sLast.last.powerAW = 0) &&
         decide (sLast.last.powerBW = 0) &&
         sLast.last.branchAOffConfirmed &&
         sLast.last.branchBOffConfirmed &&
         sLast.last.settlementVerified &&
         sLast.last.frozenBeforePostHeat &&
         fastHasColdWarmAndInteriorT2SupportFrom
           (summaries.flatMap (·.goodT2)) tColdMax tWarmMin maxAllowedTempGap &&
         fastHasCoolingDirectionFrom
           (summaries.flatMap (·.goodT2)) tColdMax tWarmMin coolingNoiseTol)) &&
      (!requireSettlementEvidence ||
        fastCheckSettlementEvidenceFrom
          (summariesFirstOff summaries) sLast.last.now
          (summaries.flatMap (·.goodT2))
          (summaries.flatMap (·.goodPa))
          (summaries.flatMap (·.goodPb))
          settleMinBlockSamples settleMaxGap settleDriftTol)
  | _, _ => false

theorem fastCheckChunkAssembly_eq
    (summaries : List ChunkSummary)
    (requireFreshStart requireNominalDescent requireSettlementEvidence : Bool)
    (tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol : ℚ)
    (settleMinBlockSamples : ℕ) (settleMaxGap settleDriftTol : ℚ) :
    fastCheckChunkAssembly summaries requireFreshStart requireNominalDescent
      requireSettlementEvidence tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol
      settleMinBlockSamples settleMaxGap settleDriftTol =
    checkChunkAssembly summaries requireFreshStart requireNominalDescent
      requireSettlementEvidence tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol
      settleMinBlockSamples settleMaxGap settleDriftTol := by
  unfold fastCheckChunkAssembly checkChunkAssembly
  cases summaries with
  | nil => rfl
  | cons s₀ rest =>
      cases lastOption? (s₀ :: rest) with
      | none => rfl
      | some sLast =>
          dsimp only
          rw [fastNodupIds_eq_nodupIds,
            fastHasColdWarmAndInteriorT2SupportFrom_eq,
            fastHasCoolingDirectionFrom_eq,
            fastCheckSettlementEvidenceFrom_eq]

/-- Per-chunk raw-to-summary receipt composition lemma (`hmap` builder):
    lets each chunk independently prove `summarizeChunk rawChunk_i = some summary_i` in the kernel
    and lifts those receipts without trusted Python summaries into `summarizeChunks chunks = some summaries`. -/
theorem summarizeChunks_cons_of_eq
    {ch : List StepCertificate} {s : ChunkSummary}
    {rest : List (List StepCertificate)} {restS : List ChunkSummary}
    (h1 : summarizeChunk ch = some s)
    (hrest : summarizeChunks rest = some restS) :
    summarizeChunks (ch :: rest) = some (s :: restS) := by
  simp [summarizeChunks, h1, hrest]

/-- Helper for proving `lastOption? (xs ++ ys) = some y` without traversing `xs` in `isDefEq`. -/
theorem lastOption?_append_right {α : Type} (xs ys : List α) {y : α}
    (h : lastOption? ys = some y) : lastOption? (xs ++ ys) = some y := by
  rw [lastOption?_eq_getLast?] at h ⊢
  have hne : ys ≠ [] := fun he => by rw [he] at h; simp at h
  rw [List.getLast?_append_of_ne_nil xs hne]
  exact h

/-- Kernel-friendly raw-chunk-to-summary receipt constructor: verifies `nSteps`, `eventIds`,
    `goodT2`, `goodPa`, `goodPb`, and `firstOff` via `decide +kernel` (avoiding `isDefEq`
    `maxRecDepth` on long lists) while binding `first` and `last` directly to the raw chunk. -/
theorem summarizeChunk_eq_of_fields
    (certs : List StepCertificate) (c₀ cLast : StepCertificate)
    (n : ℕ) (evIds : List EventId) (t2 pa pb : List (ℚ × ℚ)) (fOff : Option ℚ)
    (hhead : certs.head? = some c₀)
    (hlast : lastOption? certs = some cLast)
    (hlen : decide (certs.length = n) = true)
    (hev : decide (chainEventIds certs = evIds) = true)
    (ht2 : decide (chainGoodT2Timed certs = t2) = true)
    (hpa : decide (chainGoodChannelTimed "P_a" certs = pa) = true)
    (hpb : decide (chainGoodChannelTimed "P_b" certs = pb) = true)
    (hoff : decide (firstZeroLoadSettleTime? certs = fOff) = true) :
    summarizeChunk certs = some
      { first := c₀, last := cLast, nSteps := n, eventIds := evIds,
        goodT2 := t2, goodPa := pa, goodPb := pb, firstOff := fOff } := by
  cases certs with
  | nil => simp at hhead
  | cons c rest =>
      simp only [List.head?_cons, Option.some.injEq] at hhead
      subst hhead
      unfold summarizeChunk
      rw [hlast]
      simp only [decide_eq_true_eq] at hlen hev ht2 hpa hpb hoff
      rw [hlen, hev, ht2, hpa, hpb, hoff]

/-- End-to-End Compositional Soundness Theorem for L1 (Astra Consultation #13 §3):
    Rewrites `fastCheckTraceChain` and `fastCheckChunkAssembly` back to the exact specifications in
    `ClosedLoop.lean` and invokes `ClosedLoop.checkChunkAssembly_implies_global` — ZERO second
    trusted evidence representation! -/
theorem fastCheckChunkAssembly_implies_global
    (chunks : List (List StepCertificate))
    (summaries : List ChunkSummary)
    (requireFreshStart requireNominalDescent requireSettlementEvidence : Bool)
    (tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol : ℚ)
    (settleMinBlockSamples : ℕ) (settleMaxGap settleDriftTol : ℚ)
    (hmap : summarizeChunks chunks = some summaries)
    (hchunks : ∀ ch ∈ chunks,
      fastCheckTraceChain ch false = true ∧
      (requireNominalDescent = true →
        ch.all nominalStepPhaseOk = true ∧ checkNominalPhaseLinks ch = true))
    (hfast : fastCheckChunkAssembly summaries requireFreshStart requireNominalDescent
      requireSettlementEvidence tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol
      settleMinBlockSamples settleMaxGap settleDriftTol = true) :
    checkTraceChain chunks.flatten requireFreshStart = true ∧
    (requireNominalDescent = true →
      checkNominalDescent chunks.flatten = true ∧
      hasColdWarmAndInteriorT2Support chunks.flatten tColdMax tWarmMin maxAllowedTempGap = true ∧
      hasCoolingDirection chunks.flatten tColdMax tWarmMin coolingNoiseTol = true) ∧
    (requireSettlementEvidence = true →
      checkSettlementEvidence chunks.flatten settleMinBlockSamples settleMaxGap settleDriftTol = true) := by
  have hchunksOrig : ∀ ch ∈ chunks,
      checkTraceChain ch false = true ∧
      (requireNominalDescent = true →
        ch.all nominalStepPhaseOk = true ∧ checkNominalPhaseLinks ch = true) := by
    intro ch hmem
    have ⟨hf, hn⟩ := hchunks ch hmem
    rw [fastCheckTraceChain_eq] at hf
    exact ⟨hf, hn⟩
  rw [fastCheckChunkAssembly_eq] at hfast
  exact checkChunkAssembly_implies_global chunks summaries requireFreshStart requireNominalDescent
    requireSettlementEvidence tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol
    settleMinBlockSamples settleMaxGap settleDriftTol hmap hchunksOrig hfast

/-! ## 4b. L1.1 Proved Pre-Settlement Chunk Pruning & Single-Pass Sorted Block Split -/

/-- Semantic upper bound: every `(sampleTime, value)` pair in `pts` has `sampleTime ≤ tMax`. -/
def AllTimestampsLe (pts : List (ℚ × ℚ)) (tMax : ℚ) : Prop :=
  ∀ p ∈ pts, p.1 ≤ tMax

/-- Semantic upper bound on all `goodT2`, `goodPa`, and `goodPb` timestamps of a `ChunkSummary`. -/
def SummaryTimeBounded (s : ChunkSummary) (tMax : ℚ) : Prop :=
  AllTimestampsLe s.goodT2 tMax ∧
  AllTimestampsLe s.goodPa tMax ∧
  AllTimestampsLe s.goodPb tMax

/-- Executable per-chunk timestamp upper-bound witness (`decide +kernel`-checkable on any
    standalone `ChunkSummary`; never trusted without proof). -/
def chunkPointsBoundedBy (s : ChunkSummary) (tMax : ℚ) : Bool :=
  s.goodT2.all (fun p => decide (p.1 ≤ tMax)) &&
  s.goodPa.all (fun p => decide (p.1 ≤ tMax)) &&
  s.goodPb.all (fun p => decide (p.1 ≤ tMax))

theorem chunkPointsBoundedBy_iff (s : ChunkSummary) (tMax : ℚ) :
    chunkPointsBoundedBy s tMax = true ↔ SummaryTimeBounded s tMax := by
  unfold chunkPointsBoundedBy SummaryTimeBounded AllTimestampsLe
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, and_assoc]

/-- In any linked trace chain (`checkChainLinks`), every step timestamp `c.now` is bounded above
    by the final step's `cLast.now`. -/
theorem checkChainLinks_now_le_last :
    ∀ (certs : List StepCertificate) (cLast : StepCertificate),
      checkChainLinks certs = true →
      certs.getLast? = some cLast →
      ∀ c ∈ certs, c.now ≤ cLast.now
  | [], _, _, hgl, _, hc => by simp at hc
  | [c₀], cLast, _, hgl, c, hc => by
      simp only [List.getLast?_singleton, Option.some.injEq] at hgl
      simp only [List.mem_singleton] at hc
      subst hgl; subst hc
      exact le_refl _
  | c₁ :: c₂ :: rest, cLast, hlinks, hgl, c, hc => by
      simp only [checkChainLinks, linkOK, Bool.and_eq_true, decide_eq_true_eq] at hlinks
      have hlt : c₁.now < c₂.now := hlinks.1.1.1.1.1.1
      have hglRest : (c₂ :: rest).getLast? = some cLast := by
        simpa [List.getLast?_cons_cons] using hgl
      have ih := checkChainLinks_now_le_last (c₂ :: rest) cLast hlinks.2 hglRest
      rcases List.mem_cons.mp hc with rfl | hmem
      · exact le_trans (le_of_lt hlt) (ih c₂ (List.mem_cons_self ..))
      · exact ih c hmem

/-- Every good timed event emitted by `chainGoodChannelTimed` on a valid `checkTraceChain` chunk
    has `sampleTime ≤ cLast.now` — deduced purely symbolically from step causality and chain
    monotonicity (ZERO extra per-chunk kernel evaluation!). -/
theorem chainGoodChannelTimed_le_last_now
    (chName : String) (certs : List StepCertificate) (cLast : StepCertificate)
    (hchain : checkTraceChain certs false = true)
    (hlast : certs.getLast? = some cLast) :
    AllTimestampsLe (chainGoodChannelTimed chName certs) cLast.now := by
  obtain ⟨_, _, hall, hlinks, _⟩ := checkTraceChain_sound certs false hchain
  intro p hp
  unfold chainGoodChannelTimed at hp
  rw [List.mem_map] at hp
  obtain ⟨e, heFilt, rfl⟩ := hp
  have heFlat : e ∈ certs.flatMap (·.events) := (List.mem_filter.mp heFilt).1
  rw [List.mem_flatMap] at heFlat
  obtain ⟨c, hcMem, heMem⟩ := heFlat
  have hstep := checkStepCertificate_sound c (hall c hcMem).1
  have hcausal : e.sampleTime ≤ e.availableTime ∧ e.availableTime ≤ c.now := hstep.2.2.1.2.1 e heMem
  have hnowLe : c.now ≤ cLast.now := checkChainLinks_now_le_last certs cLast hlinks hlast c hcMem
  exact le_trans (le_trans hcausal.1 hcausal.2) hnowLe

/-- Symbolic per-chunk time-bound theorem: any chunk verified by `checkTraceChain` and summarized
    by `summarizeChunk` automatically satisfies `SummaryTimeBounded s s.last.now`. -/
theorem summarizeChunk_timeBounded_of_traceChain
    (ch : List StepCertificate) (s : ChunkSummary)
    (hchain : checkTraceChain ch false = true)
    (hsum : summarizeChunk ch = some s) :
    SummaryTimeBounded s s.last.now := by
  unfold summarizeChunk at hsum
  rw [lastOption?_eq_getLast?] at hsum
  cases ch with
  | nil => simp at hsum
  | cons c₀ rest =>
      cases hgl : (c₀ :: rest).getLast? with
      | none => rw [hgl] at hsum; simp at hsum
      | some cLast =>
          rw [hgl] at hsum
          simp only [Option.some.injEq] at hsum
          subst hsum
          refine ⟨?_, ?_, ?_⟩
          · exact chainGoodChannelTimed_le_last_now "T2" (c₀ :: rest) cLast hchain hgl
          · exact chainGoodChannelTimed_le_last_now "P_a" (c₀ :: rest) cLast hchain hgl
          · exact chainGoodChannelTimed_le_last_now "P_b" (c₀ :: rest) cLast hchain hgl

/-- Lifting `summarizeChunk_timeBounded_of_traceChain` across all chunks in `summarizeChunks`. -/
theorem summarizeChunks_timeBounded_of_traceChain :
    ∀ (chunks : List (List StepCertificate)) (summaries : List ChunkSummary),
      summarizeChunks chunks = some summaries →
      (∀ ch ∈ chunks, checkTraceChain ch false = true) →
      ∀ s ∈ summaries, SummaryTimeBounded s s.last.now
  | [], summaries, hmap, _ => by
      simp only [summarizeChunks, Option.some.injEq] at hmap
      subst hmap
      intro _ hs; simp at hs
  | ch :: rest, summaries, hmap, hchunks => by
      unfold summarizeChunks at hmap
      cases hs : summarizeChunk ch with
      | none => rw [hs] at hmap; simp at hmap
      | some s₀ =>
          cases hrest : summarizeChunks rest with
          | none => rw [hs, hrest] at hmap; simp at hmap
          | some restS =>
              rw [hs, hrest] at hmap
              simp only [Option.some.injEq] at hmap
              subst hmap
              intro s hmem
              rcases List.mem_cons.mp hmem with rfl | hmemRest
              · exact summarizeChunk_timeBounded_of_traceChain ch s
                  (hchunks ch (List.mem_cons_self ..)) hs
              · exact summarizeChunks_timeBounded_of_traceChain rest restS hrest
                  (fun c hc => hchunks c (List.mem_cons_of_mem _ hc)) s hmemRest

private lemma flatMap_filter_prune {α β : Type} (xs : List α) (f : α → List β)
    (keep : α → Bool) (p : β → Bool)
    (hskip : ∀ a ∈ xs, keep a = false → ∀ b ∈ f a, p b = false) :
    ((xs.filter keep).flatMap f).filter p = (xs.flatMap f).filter p := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
      have ih' := ih (fun x hx hkx b hb => hskip x (List.mem_cons_of_mem _ hx) hkx b hb)
      cases hka : keep a
      · have hnil : (f a).filter p = [] :=
          List.filter_eq_nil_iff.mpr fun b hb => by
            rw [hskip a (List.mem_cons_self ..) hka b hb]; decide
        simp [hka, List.flatMap_cons, List.filter_append, hnil, ih']
      · simp [hka, List.flatMap_cons, List.filter_append, ih']

private lemma flatMap_all_prune {α β : Type} (xs : List α) (f : α → List β)
    (keep : α → Bool) (q : β → Bool)
    (hskip : ∀ a ∈ xs, keep a = false → ∀ b ∈ f a, q b = true) :
    ((xs.filter keep).flatMap f).all q = (xs.flatMap f).all q := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
      have ih' := ih (fun x hx hkx b hb => hskip x (List.mem_cons_of_mem _ hx) hkx b hb)
      cases hka : keep a
      · have hall : (f a).all q = true :=
          List.all_eq_true.mpr fun b hb => hskip a (List.mem_cons_self ..) hka b hb
        simp [hka, List.flatMap_cons, List.all_append, hall, ih']
      · simp [hka, List.flatMap_cons, List.all_append, ih']

/-- Single-pass structural split of a timestamp-sorted window list at `b1End`:
    stops scanning in `O(1)` as soon as the first `b1End ≤ p.1` element is reached! -/
def splitLtTimed (b1End : ℚ) : List (ℚ × ℚ) → List (ℚ × ℚ) × List (ℚ × ℚ)
  | [] => ([], [])
  | p :: rest =>
      if decide (p.1 < b1End) then
        let res := splitLtTimed b1End rest
        (p :: res.1, res.2)
      else
        ([], p :: rest)

private lemma splitLtTimed_eq_filters (b1Start b1End tEnd : ℚ) :
    ∀ (pts : List (ℚ × ℚ)),
      List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) pts →
      (∀ p ∈ pts, b1Start ≤ p.1 ∧ p.1 ≤ tEnd) →
      (splitLtTimed b1End pts).1 =
        pts.filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 < b1End)) ∧
      (splitLtTimed b1End pts).2 =
        pts.filter (fun p => decide (b1End ≤ p.1) && decide (p.1 ≤ tEnd))
  | [], _, _ => ⟨rfl, rfl⟩
  | p :: rest, hpw, hwin => by
      obtain ⟨hhead, hpwRest⟩ := List.pairwise_cons.mp hpw
      have hpWin := hwin p (List.mem_cons_self ..)
      have hrestWin : ∀ q ∈ rest, b1Start ≤ q.1 ∧ q.1 ≤ tEnd :=
        fun q hq => hwin q (List.mem_cons_of_mem _ hq)
      unfold splitLtTimed
      by_cases hlt : p.1 < b1End
      · have hnotGe : ¬ (b1End ≤ p.1) := not_le.mpr hlt
        have ih := splitLtTimed_eq_filters b1Start b1End tEnd rest hpwRest hrestWin
        simp [hlt, hnotGe, hpWin.1, ih.1, ih.2]
      · have hge : b1End ≤ p.1 := not_lt.mp hlt
        have hnil1 : ((p :: rest).filter (fun q => decide (b1Start ≤ q.1) && decide (q.1 < b1End))) = [] := by
          apply List.filter_eq_nil_iff.mpr
          intro q hq
          have hqGe : b1End ≤ q.1 := by
            rcases List.mem_cons.mp hq with rfl | hqm
            · exact hge
            · exact le_trans hge (hhead q hqm)
          have hqNotLt : ¬ (q.1 < b1End) := not_lt.mpr hqGe
          simp [hqNotLt]
        have hself2 : ((p :: rest).filter (fun q => decide (b1End ≤ q.1) && decide (q.1 ≤ tEnd))) = p :: rest := by
          apply List.filter_eq_self.mpr
          intro q hq
          have hqGe : b1End ≤ q.1 := by
            rcases List.mem_cons.mp hq with rfl | hqm
            · exact hge
            · exact le_trans hge (hhead q hqm)
          have hqLe : q.1 ≤ tEnd := (hwin q hq).2
          simp [hqGe, hqLe]
        simp [hlt, hnil1, hself2]

/-- Bounded fast zero-load power-channel verifier (`L1.1`):
    when `allKnownLeEnd = true`, skips both the redundant `all (·.1 ≤ tEnd)` pass and the
    redundant upper-bound check in `inWin`, and splits `b1`/`b2` via single-pass `splitLtTimed`. -/
def fastCheckZeroLoadPowerChannelBounded
    (rawPts : List (ℚ × ℚ))
    (allKnownLeEnd : Bool)
    (b1Start b1End tEnd : ℚ)
    (minBlockSamples : ℕ)
    (maxGap offPowerTol : ℚ) : Bool :=
  if minBlockSamples = 0 then
    checkZeroLoadPowerChannel rawPts b1Start b1End tEnd minBlockSamples maxGap offPowerTol
  else
    let allLeEnd := allKnownLeEnd || rawPts.all (fun p => decide (p.1 ≤ tEnd))
    let inWin :=
      if allKnownLeEnd then
        rawPts.filter (fun p => decide (b1Start ≤ p.1))
      else
        rawPts.filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd))
    let ptsWin := fastSortTimed inWin
    let split := splitLtTimed b1End ptsWin
    let b1 := split.1
    let b2 := split.2
    allLeEnd &&
    decide (minBlockSamples ≤ b1.length) &&
    decide (minBlockSamples ≤ b2.length) &&
    b1.all (fun p => decide (-offPowerTol ≤ p.2) && decide (p.2 ≤ offPowerTol)) &&
    b2.all (fun p => decide (-offPowerTol ≤ p.2) && decide (p.2 ≤ offPowerTol)) &&
    consecutiveGapsBounded maxGap ([b1Start] ++ b1.map (·.1) ++ [b1End]) &&
    consecutiveGapsBounded maxGap ([b1End] ++ b2.map (·.1) ++ [tEnd]) &&
    (match lastOption? b2 with
     | none => false
     | some (tLast, _) => decide (0 ≤ tEnd - tLast) && decide (tEnd - tLast ≤ maxGap))

theorem fastCheckZeroLoadPowerChannelBounded_eq
    (rawPts : List (ℚ × ℚ)) (allKnownLeEnd : Bool)
    {b1Start b1End tEnd : ℚ}
    (h1 : b1Start ≤ b1End) (h2 : b1End ≤ tEnd)
    (hknown : allKnownLeEnd = true → AllTimestampsLe rawPts tEnd)
    (minBlockSamples : ℕ) (maxGap offPowerTol : ℚ) :
    fastCheckZeroLoadPowerChannelBounded rawPts allKnownLeEnd b1Start b1End tEnd
      minBlockSamples maxGap offPowerTol =
    checkZeroLoadPowerChannel rawPts b1Start b1End tEnd minBlockSamples maxGap offPowerTol := by
  rw [← fastCheckZeroLoadPowerChannel_eq rawPts h1 h2 minBlockSamples maxGap offPowerTol]
  unfold fastCheckZeroLoadPowerChannelBounded fastCheckZeroLoadPowerChannel
  by_cases hm0 : minBlockSamples = 0
  · simp [hm0]
  · simp only [hm0, ↓reduceIte]
    have hallEq :
        (allKnownLeEnd || rawPts.all (fun p => decide (p.1 ≤ tEnd))) =
        rawPts.all (fun p => decide (p.1 ≤ tEnd)) := by
      cases allKnownLeEnd with
      | false => simp
      | true =>
          have hall : rawPts.all (fun p => decide (p.1 ≤ tEnd)) = true :=
            List.all_eq_true.mpr fun p hp => decide_eq_true (hknown rfl p hp)
          simp [hall]
    have hinWinEq :
        (if allKnownLeEnd = true then
          rawPts.filter (fun p => decide (b1Start ≤ p.1))
         else
          rawPts.filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd))) =
        rawPts.filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd)) := by
      cases allKnownLeEnd with
      | false => simp
      | true =>
          simp only [↓reduceIte]
          apply List.filter_congr
          intro p hp
          have hle : p.1 ≤ tEnd := hknown rfl p hp
          simp [hle]
    rw [hallEq, hinWinEq]
    set inWin := rawPts.filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd))
    have hpw : List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) (fastSortTimed inWin) := by
      rw [fastSortTimed_eq_sortTimed]
      exact sortTimed_pairwise inWin
    have hmemWin : ∀ p ∈ fastSortTimed inWin, b1Start ≤ p.1 ∧ p.1 ≤ tEnd := by
      intro p hp
      rw [fastSortTimed_eq_sortTimed] at hp
      have hpin : p ∈ inWin := (sortTimed_perm inWin).subset hp
      have hf := (List.mem_filter.mp hpin).2
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hf
      exact hf
    have hsplit := splitLtTimed_eq_filters b1Start b1End tEnd (fastSortTimed inWin) hpw hmemWin
    rw [hsplit.1, hsplit.2]

/-- `L1.1` chunk-pruned settlement-evidence verifier:
    1. Drops every pre-settlement chunk `s` whose proved upper bound satisfies `tMaxOf s < b1Start`
       BEFORE flattening `goodT2`, `goodPa`, or `goodPb` (skipping `~85–89%` of points on 22k traces!);
    2. When every active chunk also satisfies `tMaxOf s ≤ tEnd` (`allActiveLeEnd = true`), skips the
       redundant `all (·.1 ≤ tEnd)` scans and splits `b1`/`b2` via single-pass `splitLtTimed`;
    3. Whenever any chunk violates `tMaxOf s ≤ tEnd`, falls back to full `all (·.1 ≤ tEnd)` on
       `activeSummaries` so hidden future timestamps (`tEnd + 100`) are ALWAYS rejected identically
       to `ClosedLoop.checkSettlementEvidenceFrom`! -/
def fastCheckSettlementEvidencePruned
    (summaries : List ChunkSummary)
    (tMaxOf : ChunkSummary → ℚ := fun s => s.last.now)
    (minBlockSamples : ℕ := 10)
    (maxGap : ℚ := 5)
    (driftTol : ℚ := mkRat 1 200)
    (minBlockDur : ℚ := 60)
    (maxBlockDur : ℚ := 300)
    (offPowerTol : ℚ := mkRat 1 1000) : Bool :=
  decide (1 ≤ minBlockSamples) &&
  decide (0 < maxGap) &&
  decide (0 ≤ driftTol) &&
  decide (0 < minBlockDur) &&
  decide (minBlockDur ≤ maxBlockDur) &&
  decide (0 ≤ offPowerTol) &&
  match lastOption? summaries with
  | none => false
  | some sLast =>
      match summariesFirstOff summaries with
      | none => false
      | some tOff =>
          let tEnd := sLast.last.now
          let blockL := ratMin ((tEnd - tOff) * mkRat 1 2) maxBlockDur
          if decide (minBlockDur ≤ blockL) then
            let b1Start := tEnd - 2 * blockL
            let b1End := tEnd - blockL
            let activeSummaries := summaries.filter fun s => decide (b1Start ≤ tMaxOf s)
            let allActiveLeEnd := activeSummaries.all fun s => decide (tMaxOf s ≤ tEnd)
            let rawPts := activeSummaries.flatMap (·.goodT2)
            let rawPaPts := activeSummaries.flatMap (·.goodPa)
            let rawPbPts := activeSummaries.flatMap (·.goodPb)
            let allLeEnd := allActiveLeEnd || rawPts.all (fun p => decide (p.1 ≤ tEnd))
            let inWin :=
              if allActiveLeEnd then
                rawPts.filter (fun p => decide (b1Start ≤ p.1))
              else
                rawPts.filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd))
            let ptsWin := fastSortTimed inWin
            let split := splitLtTimed b1End ptsWin
            let b1 := split.1
            let b2 := split.2
            let n1 := b1.length
            let n2 := b2.length
            let s1 := sumBlockValues b1
            let s2 := sumBlockValues b2
            let n1q : ℚ := (n1 : ℚ)
            let n2q : ℚ := (n2 : ℚ)
            let diff := s2 * n1q - s1 * n2q
            let bound := driftTol * n1q * n2q
            allLeEnd &&
            decide (minBlockSamples ≤ n1) &&
            decide (minBlockSamples ≤ n2) &&
            b1.all (fun p => decide (0 < p.2)) &&
            b2.all (fun p => decide (0 < p.2)) &&
            consecutiveGapsBounded maxGap ([b1Start] ++ b1.map (·.1) ++ [b1End]) &&
            consecutiveGapsBounded maxGap ([b1End] ++ b2.map (·.1) ++ [tEnd]) &&
            (match lastOption? b2 with
             | none => false
             | some (tLast, _) => decide (0 ≤ tEnd - tLast) && decide (tEnd - tLast ≤ maxGap)) &&
            decide (-bound ≤ diff) &&
            decide (diff ≤ bound) &&
            fastCheckZeroLoadPowerChannelBounded rawPaPts allActiveLeEnd b1Start b1End tEnd
              minBlockSamples maxGap offPowerTol &&
            fastCheckZeroLoadPowerChannelBounded rawPbPts allActiveLeEnd b1Start b1End tEnd
              minBlockSamples maxGap offPowerTol
          else
            false

/-- Exact equivalence of `fastCheckSettlementEvidencePruned` to `ClosedLoop.checkSettlementEvidenceFrom`
    under any proved per-chunk upper bound `hbound : ∀ s ∈ summaries, SummaryTimeBounded s (tMaxOf s)`! -/
theorem fastCheckSettlementEvidencePruned_eq
    (summaries : List ChunkSummary) (sLast : ChunkSummary)
    (tMaxOf : ChunkSummary → ℚ)
    (hlast : lastOption? summaries = some sLast)
    (hbound : ∀ s ∈ summaries, SummaryTimeBounded s (tMaxOf s))
    (minBlockSamples : ℕ) (maxGap driftTol minBlockDur maxBlockDur offPowerTol : ℚ) :
    fastCheckSettlementEvidencePruned summaries tMaxOf
      minBlockSamples maxGap driftTol minBlockDur maxBlockDur offPowerTol =
    checkSettlementEvidenceFrom
      (summariesFirstOff summaries) sLast.last.now
      (summaries.flatMap (·.goodT2))
      (summaries.flatMap (·.goodPa))
      (summaries.flatMap (·.goodPb))
      minBlockSamples maxGap driftTol minBlockDur maxBlockDur offPowerTol := by
  rw [← fastCheckSettlementEvidenceFrom_eq]
  unfold fastCheckSettlementEvidencePruned fastCheckSettlementEvidenceFrom
  rw [hlast]
  by_cases hpre :
      (decide (1 ≤ minBlockSamples) && decide (0 < maxGap) && decide (0 ≤ driftTol) &&
       decide (0 < minBlockDur) && decide (minBlockDur ≤ maxBlockDur) && decide (0 ≤ offPowerTol)) = true
  · rw [hpre]
    simp only [Bool.true_and]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hpre
    obtain ⟨⟨⟨⟨⟨hminS, _⟩, _⟩, hminDurPos⟩, _⟩, _⟩ := hpre
    have hminNe0 : minBlockSamples ≠ 0 := by omega
    cases summariesFirstOff summaries with
    | none => rfl
    | some tOff =>
        dsimp only
        set tEnd := sLast.last.now
        set blockL := ratMin ((tEnd - tOff) * mkRat 1 2) maxBlockDur
        by_cases hbl : minBlockDur ≤ blockL
        · have hblPos : 0 < blockL := lt_of_lt_of_le hminDurPos hbl
          have h12 : tEnd - 2 * blockL ≤ tEnd - blockL := by linarith
          have h23 : tEnd - blockL ≤ tEnd := by linarith
          have h13 : tEnd - 2 * blockL ≤ tEnd := le_trans h12 h23
          simp only [decide_eq_true hbl, ↓reduceIte]
          set b1Start := tEnd - 2 * blockL
          set b1End := tEnd - blockL
          let keep : ChunkSummary → Bool := fun s => decide (b1Start ≤ tMaxOf s)
          set activeSummaries := summaries.filter keep
          set allActiveLeEnd := activeSummaries.all fun s => decide (tMaxOf s ≤ tEnd)
          have hActiveBound :
              ∀ (f : ChunkSummary → List (ℚ × ℚ)),
                (∀ s ∈ summaries, AllTimestampsLe (f s) (tMaxOf s)) →
                allActiveLeEnd = true →
                AllTimestampsLe (activeSummaries.flatMap f) tEnd := by
            intro f hf hall p hp
            rw [List.mem_flatMap] at hp
            obtain ⟨s, hsAct, hpMem⟩ := hp
            have hsMem : s ∈ summaries := (List.mem_filter.mp hsAct).1
            have hleMax : p.1 ≤ tMaxOf s := hf s hsMem p hpMem
            have hmaxLe : tMaxOf s ≤ tEnd :=
              decide_eq_true_eq.mp (List.all_eq_true.mp hall s hsAct)
            exact le_trans hleMax hmaxLe
          have hSkipAll :
              ∀ (f : ChunkSummary → List (ℚ × ℚ)),
                (∀ s ∈ summaries, AllTimestampsLe (f s) (tMaxOf s)) →
                (activeSummaries.flatMap f).all (fun p => decide (p.1 ≤ tEnd)) =
                (summaries.flatMap f).all (fun p => decide (p.1 ≤ tEnd)) := by
            intro f hf
            exact flatMap_all_prune summaries f keep (fun p => decide (p.1 ≤ tEnd)) fun s hs hks p hp => by
              have hlt : tMaxOf s < b1Start := not_le.mp (decide_eq_false_iff_not.mp hks)
              exact decide_eq_true (le_trans (le_trans (hf s hs p hp) (le_of_lt hlt)) h13)
          have hSkipWin :
              ∀ (f : ChunkSummary → List (ℚ × ℚ)),
                (∀ s ∈ summaries, AllTimestampsLe (f s) (tMaxOf s)) →
                (activeSummaries.flatMap f).filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd)) =
                (summaries.flatMap f).filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd)) := by
            intro f hf
            exact flatMap_filter_prune summaries f keep
              (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd)) fun s hs hks p hp => by
              have hlt : tMaxOf s < b1Start := not_le.mp (decide_eq_false_iff_not.mp hks)
              have hnotGe : ¬ (b1Start ≤ p.1) := not_le.mpr (lt_of_le_of_lt (hf s hs p hp) hlt)
              simp [hnotGe]
          have hT2All :
              (allActiveLeEnd || (activeSummaries.flatMap (·.goodT2)).all (fun p => decide (p.1 ≤ tEnd))) =
              (summaries.flatMap (·.goodT2)).all (fun p => decide (p.1 ≤ tEnd)) := by
            rw [← hSkipAll (·.goodT2) (fun s hs => (hbound s hs).1)]
            cases hact : allActiveLeEnd with
            | false => simp
            | true =>
                have hall := List.all_eq_true.mpr fun p hp =>
                  decide_eq_true (hActiveBound (·.goodT2) (fun s hs => (hbound s hs).1) hact p hp)
                simp [hall]
          have hT2Win :
              (if allActiveLeEnd = true then
                (activeSummaries.flatMap (·.goodT2)).filter (fun p => decide (b1Start ≤ p.1))
               else
                (activeSummaries.flatMap (·.goodT2)).filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd))) =
              (summaries.flatMap (·.goodT2)).filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd)) := by
            rw [← hSkipWin (·.goodT2) (fun s hs => (hbound s hs).1)]
            cases hact : allActiveLeEnd with
            | false => simp
            | true =>
                simp only [↓reduceIte]
                apply List.filter_congr
                intro p hp
                have hle := hActiveBound (·.goodT2) (fun s hs => (hbound s hs).1) hact p hp
                simp [hle]
          have hPaEq :
              fastCheckZeroLoadPowerChannelBounded (activeSummaries.flatMap (·.goodPa)) allActiveLeEnd
                b1Start b1End tEnd minBlockSamples maxGap offPowerTol =
              fastCheckZeroLoadPowerChannel (summaries.flatMap (·.goodPa))
                b1Start b1End tEnd minBlockSamples maxGap offPowerTol := by
            rw [fastCheckZeroLoadPowerChannelBounded_eq (activeSummaries.flatMap (·.goodPa)) allActiveLeEnd
                  h12 h23 (hActiveBound (·.goodPa) (fun s hs => (hbound s hs).2.1))]
            rw [← fastCheckZeroLoadPowerChannel_eq (activeSummaries.flatMap (·.goodPa)) h12 h23]
            unfold fastCheckZeroLoadPowerChannel
            simp only [hminNe0, ↓reduceIte]
            rw [hSkipAll (·.goodPa) (fun s hs => (hbound s hs).2.1),
              hSkipWin (·.goodPa) (fun s hs => (hbound s hs).2.1)]
          have hPbEq :
              fastCheckZeroLoadPowerChannelBounded (activeSummaries.flatMap (·.goodPb)) allActiveLeEnd
                b1Start b1End tEnd minBlockSamples maxGap offPowerTol =
              fastCheckZeroLoadPowerChannel (summaries.flatMap (·.goodPb))
                b1Start b1End tEnd minBlockSamples maxGap offPowerTol := by
            rw [fastCheckZeroLoadPowerChannelBounded_eq (activeSummaries.flatMap (·.goodPb)) allActiveLeEnd
                  h12 h23 (hActiveBound (·.goodPb) (fun s hs => (hbound s hs).2.2))]
            rw [← fastCheckZeroLoadPowerChannel_eq (activeSummaries.flatMap (·.goodPb)) h12 h23]
            unfold fastCheckZeroLoadPowerChannel
            simp only [hminNe0, ↓reduceIte]
            rw [hSkipAll (·.goodPb) (fun s hs => (hbound s hs).2.2),
              hSkipWin (·.goodPb) (fun s hs => (hbound s hs).2.2)]
          rw [hT2All, hT2Win, hPaEq, hPbEq]
          set inWin := (summaries.flatMap (·.goodT2)).filter (fun p => decide (b1Start ≤ p.1) && decide (p.1 ≤ tEnd))
          have hpw : List.Pairwise (fun x y : ℚ × ℚ => x.1 ≤ y.1) (fastSortTimed inWin) := by
            rw [fastSortTimed_eq_sortTimed]
            exact sortTimed_pairwise inWin
          have hmemWin : ∀ p ∈ fastSortTimed inWin, b1Start ≤ p.1 ∧ p.1 ≤ tEnd := by
            intro p hp
            rw [fastSortTimed_eq_sortTimed] at hp
            have hpin : p ∈ inWin := (sortTimed_perm inWin).subset hp
            have hf := (List.mem_filter.mp hpin).2
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hf
            exact hf
          have hsplit := splitLtTimed_eq_filters b1Start b1End tEnd (fastSortTimed inWin) hpw hmemWin
          rw [hsplit.1, hsplit.2]
        · simp [hbl]
  · have hfalse :
        (decide (1 ≤ minBlockSamples) && decide (0 < maxGap) && decide (0 ≤ driftTol) &&
         decide (0 < minBlockDur) && decide (minBlockDur ≤ maxBlockDur) && decide (0 ≤ offPowerTol)) = false := by
      cases h : (decide (1 ≤ minBlockSamples) && decide (0 < maxGap) && decide (0 ≤ driftTol) &&
         decide (0 < minBlockDur) && decide (minBlockDur ≤ maxBlockDur) && decide (0 ≤ offPowerTol))
      · rfl
      · exact absurd h hpre
    rw [hfalse]
    simp

/-- `L1.1` chunk-pruned compositional global assembly verifier: identical to `fastCheckChunkAssembly`
    except settlement evidence uses `fastCheckSettlementEvidencePruned` to skip pre-settlement
    chunks before scanning `T2`, `P_a`, and `P_b`. -/
def fastCheckChunkAssemblyPruned
    (summaries : List ChunkSummary)
    (tMaxOf : ChunkSummary → ℚ := fun s => s.last.now)
    (requireFreshStart : Bool := true)
    (requireNominalDescent : Bool := false)
    (requireSettlementEvidence : Bool := false)
    (tColdMax : ℚ := mkRat 9 2)
    (tWarmMin : ℚ := 280)
    (maxAllowedTempGap : ℚ := 5)
    (coolingNoiseTol : ℚ := 1)
    (settleMinBlockSamples : ℕ := 10)
    (settleMaxGap : ℚ := 5)
    (settleDriftTol : ℚ := mkRat 1 200) : Bool :=
  match summaries, lastOption? summaries with
  | s₀ :: _, some sLast =>
      summaries.all (fun s => decide (0 < s.nSteps)) &&
      (!requireFreshStart || decide (s₀.first.priorUniqueCount = 0)) &&
      checkSummarySeams requireNominalDescent summaries &&
      fastNodupIds (summaries.flatMap (·.eventIds)) &&
      (!requireNominalDescent ||
        ((decide (s₀.first.lifecyclePhase = LifecyclePhase.PreEngage) ||
          decide (s₀.first.lifecyclePhase = LifecyclePhase.ActiveContinuousHeating)) &&
         decide (sLast.last.lifecyclePhase = LifecyclePhase.RunComplete) &&
         decide (sLast.last.actuatorMode = ActuatorMode.Track) &&
         decide (sLast.last.powerW = 0) &&
         decide (sLast.last.powerAW = 0) &&
         decide (sLast.last.powerBW = 0) &&
         sLast.last.branchAOffConfirmed &&
         sLast.last.branchBOffConfirmed &&
         sLast.last.settlementVerified &&
         sLast.last.frozenBeforePostHeat &&
         fastHasColdWarmAndInteriorT2SupportFrom
           (summaries.flatMap (·.goodT2)) tColdMax tWarmMin maxAllowedTempGap &&
         fastHasCoolingDirectionFrom
           (summaries.flatMap (·.goodT2)) tColdMax tWarmMin coolingNoiseTol)) &&
      (!requireSettlementEvidence ||
        fastCheckSettlementEvidencePruned summaries tMaxOf
          settleMinBlockSamples settleMaxGap settleDriftTol)
  | _, _ => false

theorem fastCheckChunkAssemblyPruned_eq
    (summaries : List ChunkSummary)
    (tMaxOf : ChunkSummary → ℚ)
    (hbound : ∀ s ∈ summaries, SummaryTimeBounded s (tMaxOf s))
    (requireFreshStart requireNominalDescent requireSettlementEvidence : Bool)
    (tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol : ℚ)
    (settleMinBlockSamples : ℕ) (settleMaxGap settleDriftTol : ℚ) :
    fastCheckChunkAssemblyPruned summaries tMaxOf requireFreshStart requireNominalDescent
      requireSettlementEvidence tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol
      settleMinBlockSamples settleMaxGap settleDriftTol =
    checkChunkAssembly summaries requireFreshStart requireNominalDescent
      requireSettlementEvidence tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol
      settleMinBlockSamples settleMaxGap settleDriftTol := by
  unfold fastCheckChunkAssemblyPruned checkChunkAssembly
  cases summaries with
  | nil => rfl
  | cons s₀ rest =>
      cases hlast : lastOption? (s₀ :: rest) with
      | none => rfl
      | some sLast =>
          dsimp only
          rw [fastNodupIds_eq_nodupIds,
            fastHasColdWarmAndInteriorT2SupportFrom_eq,
            fastHasCoolingDirectionFrom_eq,
            fastCheckSettlementEvidencePruned_eq (s₀ :: rest) sLast tMaxOf hlast hbound]

/-- End-to-End Compositional Soundness Theorem for `L1.1`:
    derives `SummaryTimeBounded s s.last.now` AUTOMATICALLY from `hmap` + `hchunks` (ZERO extra
    chunk kernel work, ZERO trusted bounds!) and proves the exact original `ClosedLoop.lean`
    specifications on `chunks.flatten`! -/
theorem fastCheckChunkAssemblyPruned_implies_global
    (chunks : List (List StepCertificate))
    (summaries : List ChunkSummary)
    (requireFreshStart requireNominalDescent requireSettlementEvidence : Bool)
    (tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol : ℚ)
    (settleMinBlockSamples : ℕ) (settleMaxGap settleDriftTol : ℚ)
    (hmap : summarizeChunks chunks = some summaries)
    (hchunks : ∀ ch ∈ chunks,
      fastCheckTraceChain ch false = true ∧
      (requireNominalDescent = true →
        ch.all nominalStepPhaseOk = true ∧ checkNominalPhaseLinks ch = true))
    (hfast : fastCheckChunkAssemblyPruned summaries (fun s => s.last.now)
      requireFreshStart requireNominalDescent requireSettlementEvidence
      tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol
      settleMinBlockSamples settleMaxGap settleDriftTol = true) :
    checkTraceChain chunks.flatten requireFreshStart = true ∧
    (requireNominalDescent = true →
      checkNominalDescent chunks.flatten = true ∧
      hasColdWarmAndInteriorT2Support chunks.flatten tColdMax tWarmMin maxAllowedTempGap = true ∧
      hasCoolingDirection chunks.flatten tColdMax tWarmMin coolingNoiseTol = true) ∧
    (requireSettlementEvidence = true →
      checkSettlementEvidence chunks.flatten settleMinBlockSamples settleMaxGap settleDriftTol = true) := by
  have hchunksOrig : ∀ ch ∈ chunks,
      checkTraceChain ch false = true ∧
      (requireNominalDescent = true →
        ch.all nominalStepPhaseOk = true ∧ checkNominalPhaseLinks ch = true) := by
    intro ch hmem
    have ⟨hf, hn⟩ := hchunks ch hmem
    rw [fastCheckTraceChain_eq] at hf
    exact ⟨hf, hn⟩
  have hbound : ∀ s ∈ summaries, SummaryTimeBounded s s.last.now :=
    summarizeChunks_timeBounded_of_traceChain chunks summaries hmap fun ch hc => (hchunksOrig ch hc).1
  rw [fastCheckChunkAssemblyPruned_eq summaries (fun s => s.last.now) hbound] at hfast
  exact checkChunkAssembly_implies_global chunks summaries requireFreshStart requireNominalDescent
    requireSettlementEvidence tColdMax tWarmMin maxAllowedTempGap coolingNoiseTol
    settleMinBlockSamples settleMaxGap settleDriftTol hmap hchunksOrig hfast

/-! ## 5. Kernel-Verified Negative & Edge-Case Regressions (Astra #13 §4) -/

/-- Out-of-order late arrival (`cid = 10` then `cid = 5`) is ACCEPTED by `fastNodupIds`
    (falls back from `checkMonoIdsAux` to `fastNodupIdsCore`). -/
theorem l1_outOfOrderLateArrival_accepted :
    fastNodupIds [⟨"T2", 10⟩, ⟨"T2", 5⟩, ⟨"P_a", 3⟩, ⟨"T2", 7⟩] = true := by
  decide +kernel

/-- Unknown channel strings (outside the 8 known channels) are handled losslessly and rejected
    on duplicate while accepted when distinct. -/
theorem l1_unknownChannels_injective :
    fastNodupIds [⟨"Tf_check", 42⟩, ⟨"P_total", 42⟩, ⟨"T2", 42⟩] = true ∧
    fastNodupIds [⟨"Tf_check", 42⟩, ⟨"P_total", 1⟩, ⟨"Tf_check", 42⟩] = false := by
  decide +kernel

/-- Astra #23 §1 linear-bit regression: 32-character unknown channel names (which would blow up
    exponentially to `~1.65 GiB` under recursive `Nat.pair`) reduce instantaneously in `decide +kernel`
    under fixed-radix `unicodeRadix = 2^21` encoding! -/
theorem l1_longUnknownChannel32Chars_linearBits :
    let chA : String := "ext_cryo_sensor_stage2_aux_00001"  -- 32 chars
    let chB : String := "ext_cryo_sensor_stage2_aux_00002"  -- 32 chars (differs only in last char)
    fastNodupIds [⟨chA, 1001⟩, ⟨chB, 1001⟩, ⟨chA, 1002⟩, ⟨"T2", 1001⟩] = true ∧
    fastNodupIds [⟨chA, 1001⟩, ⟨chB, 1001⟩, ⟨chA, 1001⟩] = false := by
  decide +kernel

/-- Equal-timestamp stability regression (Astra #13 §2 & §4):
    `fastSortTimed` preserves exact relative order of equal-timestamp pairs `(10, 50)` before `(10, 20)`
    matching `sortTimed` identically! -/
theorem l1_equalTimestampStability_matches_spec :
    let pts : List (ℚ × ℚ) := [(20, 15), (10, 50), (10, 20), (15, 30)]
    fastSortTimed pts = sortTimed pts ∧
    fastSortTimed pts = [(10, 50), (10, 20), (15, 30), (20, 15)] := by
  decide +kernel

/-- Freshness-trap regression (Astra #13 §2):
    A future `T2` timestamp `tEnd + 100` hidden outside `[b1Start, tEnd]` MUST still be REJECTED
    by `fastCheckSettlementEvidenceFrom` identically to `checkSettlementEvidenceFrom`! -/
theorem l1_futureTimestampTrap_rejected :
    let tOff : ℚ := 100
    let tEnd : ℚ := 220
    let goodT2 : List (ℚ × ℚ) :=
      [(105, 4), (110, 4), (120, 4), (130, 4), (140, 4), (150, 4),
       (165, 4), (170, 4), (180, 4), (190, 4), (200, 4), (218, 4),
       (320, 4)]  -- Future timestamp `320 > tEnd = 220`!
    let goodP : List (ℚ × ℚ) :=
      [(105, 0), (120, 0), (140, 0), (155, 0),
       (165, 0), (180, 0), (200, 0), (218, 0)]
    fastCheckSettlementEvidenceFrom (some tOff) tEnd goodT2 goodP goodP 2 20 (mkRat 1 200) 60 300 (mkRat 1 1000) = false ∧
    checkSettlementEvidenceFrom (some tOff) tEnd goodT2 goodP goodP 2 20 (mkRat 1 200) 60 300 (mkRat 1 1000) = false := by
  decide +kernel

/-- Cross-events/badEvents duplicate regression (Astra #13 §4):
    a duplicate `(channel, cid)` appearing in `events` of chunk 0 and `badEvents` of chunk 1 is
    REJECTED by `fastCheckChunkAssembly`. -/
theorem l1_dupSpanningEventsAndBadEvents_rejected :
    let eDup : InputEvent ℚ :=
      { id := ⟨"T2", 104⟩, sampleTime := 14, availableTime := 14, aperture := 0, value := 0, isGood := false }
    let s0 : ChunkSummary :=
      { first := sampleChainStep0, last := sampleChainStep0, nSteps := 1,
        eventIds := [⟨"T2", 104⟩], goodT2 := [], goodPa := [], goodPb := [], firstOff := none }
    let s1 : ChunkSummary :=
      { first := { sampleChainStep1 with badEvents := [eDup] },
        last := { sampleChainStep1 with badEvents := [eDup] }, nSteps := 1,
        eventIds := [⟨"T2", 105⟩, ⟨"T2", 104⟩], goodT2 := [], goodPa := [], goodPb := [], firstOff := none }
    fastCheckChunkAssembly [s0, s1] true false false = false := by
  decide +kernel

/-- Out-of-order permutation in middle of a chunk + cross-chunk gap/overlap/duplicate regressions. -/
theorem l1_gap_overlap_midperm_regressions :
    let gapStep1 : StepCertificate := { sampleChainStep1 with intervalStart := 612, now := 615 }
    let ovlStep1 : StepCertificate := { sampleChainStep1 with intervalStart := 11, now := 15 }
    let s0 : ChunkSummary :=
      { first := sampleChainStep0, last := sampleChainStep0, nSteps := 1,
        eventIds := [⟨"T2", 101⟩, ⟨"T2", 102⟩], goodT2 := [], goodPa := [], goodPb := [], firstOff := none }
    let sGap : ChunkSummary :=
      { first := gapStep1, last := gapStep1, nSteps := 1,
        eventIds := [⟨"T2", 104⟩, ⟨"T2", 105⟩], goodT2 := [], goodPa := [], goodPb := [], firstOff := none }
    let sOvl : ChunkSummary :=
      { first := ovlStep1, last := ovlStep1, nSteps := 1,
        eventIds := [⟨"T2", 104⟩, ⟨"T2", 105⟩], goodT2 := [], goodPa := [], goodPb := [], firstOff := none }
    let sDupMid : ChunkSummary :=
      { first := sampleChainStep1, last := sampleChainStep1, nSteps := 1,
        eventIds := [⟨"T2", 105⟩, ⟨"T2", 102⟩, ⟨"T2", 104⟩], goodT2 := [], goodPa := [], goodPb := [], firstOff := none }
    fastCheckChunkAssembly [s0, sGap] true false false = false ∧
    fastCheckChunkAssembly [s0, sOvl] true false false = false ∧
    fastCheckChunkAssembly [s0, sDupMid] true false false = false := by
  decide +kernel

/-- `L1.1` pre-settlement freshness-trap regression (`decide +kernel`):
    1. Valid 2-chunk split (`sPre` with `last.now = 50 < b1Start = 100`, `sSettle` with `[100, 220]`)
       PASSES `fastCheckSettlementEvidencePruned` (skipping `sPre`) AND `chunkPointsBoundedBy`;
    2. Injecting hidden future timestamp `tEnd + 100 = 320` into pre-settlement chunk `sPre`
       (in `goodT2`, `goodPa`, OR `goodPb`) FAILS `chunkPointsBoundedBy _ sPre.last.now` (`= false`)
       AND — under any valid upper bound `tMax = 320` — is NOT pruned and FAILS
       `fastCheckSettlementEvidencePruned` (`= false`) identically to `checkSettlementEvidenceFrom`! -/
theorem l1_1_preSettlementFutureTrap_rejected :
    let tOff : ℚ := 100
    let tEnd : ℚ := 220
    let preStep : StepCertificate := { sampleNominalStep1Active with now := 50, intervalStart := 40 }
    let endStep : StepCertificate := { sampleNominalStep5RunComplete with now := tEnd, intervalStart := 210 }
    let goodT2Settle : List (ℚ × ℚ) :=
      [(105, 4), (110, 4), (120, 4), (130, 4), (140, 4), (150, 4),
       (165, 4), (170, 4), (180, 4), (190, 4), (200, 4), (218, 4)]
    let goodPSettle : List (ℚ × ℚ) :=
      [(105, 0), (120, 0), (140, 0), (155, 0),
       (165, 0), (180, 0), (200, 0), (218, 0)]
    let sPre : ChunkSummary :=
      { first := preStep, last := preStep, nSteps := 1, eventIds := [],
        goodT2 := [(10, 120), (30, 90), (48, 70)],
        goodPa := [(10, 2), (30, 2), (48, 2)],
        goodPb := [(10, 1), (30, 1), (48, 1)],
        firstOff := none }
    let sSettle : ChunkSummary :=
      { first := { sampleNominalStep3ZeroSettle with now := tOff, intervalStart := 50 },
        last := endStep, nSteps := 1, eventIds := [],
        goodT2 := goodT2Settle, goodPa := goodPSettle, goodPb := goodPSettle,
        firstOff := some tOff }
    let sPreBadT2 : ChunkSummary := { sPre with goodT2 := sPre.goodT2 ++ [(tEnd + 100, 4)] }
    let sPreBadPa : ChunkSummary := { sPre with goodPa := sPre.goodPa ++ [(tEnd + 100, 0)] }
    let sPreBadPb : ChunkSummary := { sPre with goodPb := sPre.goodPb ++ [(tEnd + 100, 0)] }
    let trueMax : ChunkSummary → ℚ := fun s =>
      if decide (s.last.now = 50) then tEnd + 100 else s.last.now
    chunkPointsBoundedBy sPre sPre.last.now = true ∧
    chunkPointsBoundedBy sSettle sSettle.last.now = true ∧
    fastCheckSettlementEvidencePruned [sPre, sSettle] (fun s => s.last.now) 2 20 (mkRat 1 200) 60 300 (mkRat 1 1000) = true ∧
    chunkPointsBoundedBy sPreBadT2 sPreBadT2.last.now = false ∧
    chunkPointsBoundedBy sPreBadPa sPreBadPa.last.now = false ∧
    chunkPointsBoundedBy sPreBadPb sPreBadPb.last.now = false ∧
    fastCheckSettlementEvidencePruned [sPreBadT2, sSettle] trueMax 2 20 (mkRat 1 200) 60 300 (mkRat 1 1000) = false ∧
    fastCheckSettlementEvidencePruned [sPreBadPa, sSettle] trueMax 2 20 (mkRat 1 200) 60 300 (mkRat 1 1000) = false ∧
    fastCheckSettlementEvidencePruned [sPreBadPb, sSettle] trueMax 2 20 (mkRat 1 200) 60 300 (mkRat 1 1000) = false := by
  decide +kernel

end CVTL.AdaptiveOED.FastClosedLoop
