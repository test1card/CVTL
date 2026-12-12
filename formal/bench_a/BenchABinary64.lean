import Std

/-! A finite-output binary64 roundTiesToEven checker. The integer unit is
`2^(-1074)`. No floating-point instructions or native decision procedures
are used. The magnitude immediately above the maximum finite word decodes
to the virtual endpoint `2^1024`, so overflow is rejected at its midpoint. -/

namespace BenchABinary64

set_option exponentiation.threshold 2100

def width : Nat := 4503599627370496 -- 2^52
def signBit : Nat := 9223372036854775808 -- 2^63
def finiteLimit : Nat := 2047 * width

def negative (w : Nat) : Bool := decide (signBit ≤ w)
def magnitude (w : Nat) : Nat := w % signBit
def finite (w : Nat) : Bool := decide (w < 2 * signBit ∧ magnitude w < finiteLimit)

def digits : Nat → Nat → Nat
  | 0, f => f
  | e + 1, f => (width + f) * 2^e

def units (m : Nat) : Nat := digits (m / width) (m % width)

def evenWord (m : Nat) : Prop := m % 2 = 0

/-- Left median test for an even candidate and strict test for an odd one. -/
def bound (m x y : Nat) : Prop := x < y ∨ x = y ∧ evenWord m

instance (m x y : Nat) : Decidable (bound m x y) :=
  inferInstanceAs (Decidable (x < y ∨ x = y ∧ m % 2 = 0))

/-- The nonnegative exact result is `n/d` in minimum-subnormal units.
Zero has no lower magnitude neighbour. The upper neighbour of the largest
finite word is the virtual endpoint used only to detect overflow. -/
def cell (m n d : Nat) : Prop :=
  0 < d ∧ m < finiteLimit ∧
  (m = 0 ∨ bound m ((units (m-1) + units m) * d) (2*n)) ∧
  bound m (2*n) ((units m + units (m+1)) * d)

instance (m n d : Nat) : Decidable (cell m n d) := by
  unfold cell
  infer_instance

inductive Op | add | sub | mul | div
  deriving DecidableEq, Repr

/-- Sign, absolute numerator, positive denominator (or zero for division by
zero). Together they specify the unrounded operation in minimum-subnormal units. -/
structure Exact where
  neg : Bool
  num : Nat
  den : Nat

def signed (neg : Bool) (x : Nat) : Int := if neg then -(x : Int) else x

def sumExact (sa sb : Bool) (a b : Nat) : Exact :=
  let v := signed sa a + signed sb b
  ⟨if v = 0 then sa && sb else decide (v < 0), v.natAbs, 1⟩

def exact (op : Op) (a b : Nat) : Exact :=
  let x := units (magnitude a)
  let y := units (magnitude b)
  let sa := negative a
  let sb := negative b
  match op with
  | .add => sumExact sa sb x y
  | .sub => sumExact sa (!sb) x y
  | .mul => ⟨sa != sb, x * y, 2^1074⟩
  | .div => ⟨sa != sb, x * 2^1074, y⟩

/-- The signed mathematical value of a finite word, in minimum-subnormal units. -/
def signedUnits (w : Nat) : Int := signed (negative w) (units (magnitude w))

private theorem sumExact_signed (sa sb : Bool) (x y : Nat) :
    signed (sumExact sa sb x y).neg (sumExact sa sb x y).num = signed sa x + signed sb y := by
  let z := signed sa x + signed sb y
  change signed (if z = 0 then sa && sb else decide (z < 0)) z.natAbs = z
  by_cases hz : z = 0
  · simp [hz, signed]
  · by_cases hn : z < 0
    · simp [hz, hn, signed, Int.ofNat_natAbs_of_nonpos (Int.le_of_lt hn)]
    · simp [hz, hn, signed, Int.natAbs_of_nonneg (by omega : 0 ≤ z)]

private theorem signed_flip (s : Bool) (x : Nat) : signed (!s) x = -signed s x := by
  cases s <;> simp [signed]

/-- Exact, unrounded arithmetic on signed binary64 values expressed without
division in the logic. Write K = 2^1074. The value in physical units of an
input word is signedUnits/K, and that of v is signed(v.num)/(v.den*K).
For division the successful midpoint test supplies v.den > 0. -/
theorem exact_arithmetic (op : Op) (a b : Nat) :
    let v := exact op a b
    let z := signed v.neg v.num
    let x := signedUnits a
    let y := signedUnits b
    match op with
    | .add => z = x + y ∧ v.den = 1
    | .sub => z = x - y ∧ v.den = 1
    | .mul => z = x * y ∧ v.den = 2^1074
    | .div => z * y = x * (2^1074 * (v.den : Int)) ∧ v.den = y.natAbs := by
  cases op with
  | add => exact ⟨sumExact_signed _ _ _ _, rfl⟩
  | sub =>
    dsimp only [exact, signedUnits]
    rw [sumExact_signed, signed_flip, Int.sub_eq_add_neg]
    exact ⟨rfl, rfl⟩
  | mul =>
    dsimp only [exact, signedUnits]
    cases negative a <;> cases negative b <;> simp [signed, Int.neg_mul, Int.mul_neg]
  | div =>
    dsimp only [exact, signedUnits]
    cases negative a <;> cases negative b <;>
      simp [signed, Int.mul_assoc, Int.neg_mul, Int.mul_neg]

def opOK (op : Op) (a b out : Nat) : Bool :=
  let v := exact op a b
  finite a && finite b && finite out &&
    (negative out == v.neg) && decide (cell (magnitude out) v.num v.den)

private theorem digits_step (e f : Nat) : digits e f < digits e (f+1) := by
  cases e with
  | zero => simp [digits]
  | succ e => exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))

private theorem digits_carry (e : Nat) : digits e width = digits (e+1) 0 := by
  cases e with
  | zero => simp [digits]
  | succ e => simp [digits, Nat.pow_succ, Nat.add_mul, Nat.mul_two, Nat.mul_add]

/-- Every unsigned magnitude word has a strictly larger successor, including
the transition out of the subnormal range and every normal binade transition. -/
theorem units_succ (m : Nat) : units m < units (m+1) := by
  by_cases carry : m % width + 1 = width
  · have eqE : (m+1) / width = m / width + 1 := by unfold width at *; omega
    have eqF : (m+1) % width = 0 := by unfold width at *; omega
    unfold units
    rw [eqE, eqF, ← digits_carry]
    have h := digits_step (m / width) (m % width)
    rwa [carry] at h
  · have eqE : (m+1) / width = m / width := by unfold width at *; omega
    have eqF : (m+1) % width = m % width + 1 := by unfold width at *; omega
    unfold units
    rw [eqE, eqF]
    exact digits_step _ _

theorem units_mono {a b : Nat} (h : a ≤ b) : units a ≤ units b := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (Nat.le_of_lt (units_succ _))

private theorem bound_left {m x y z : Nat} (h : x ≤ y) (k : bound m y z) : bound m x z := by
  unfold bound at *
  rcases k with k | ⟨eq, parity⟩
  · exact Or.inl (by omega)
  · by_cases x = z <;> simp_all <;> omega

private theorem bound_right {m x y z : Nat} (h : bound m x y) (k : y ≤ z) : bound m x z := by
  unfold bound at *
  rcases h with h | ⟨eq, parity⟩
  · exact Or.inl (by omega)
  · by_cases x = z <;> simp_all <;> omega

/-- The adjacent tests imply the midpoint criterion against *every* competing
binary64 magnitude. A strict win is required unless the candidate is even.
Two-sided midpoint comparison is equivalent to minimizing absolute error. -/
theorem cell_global {m n d : Nat} (h : cell m n d) :
    (∀ j < m, bound m ((units j + units m) * d) (2*n)) ∧
    (∀ j, m < j → bound m (2*n) ((units m + units j) * d)) := by
  obtain ⟨_, _, hlow, hhigh⟩ := h
  constructor
  · intro j hj
    have hprev : units j ≤ units (m-1) := units_mono (by omega)
    exact bound_left (Nat.mul_le_mul_right d (Nat.add_le_add_right hprev _))
      (hlow.resolve_left (by omega))
  · intro j hj
    have hnext : units (m+1) ≤ units j := units_mono (by omega)
    exact bound_right hhigh (Nat.mul_le_mul_right d (Nat.add_le_add_left hnext _))

/-- Absolute error multiplied by the common positive denominator, measured
in minimum-subnormal units. Its comparison uses integers only. -/
def distance (m n d : Nat) : Nat :=
  let v := units m * d
  if n ≤ v then v - n else n - v

private theorem units_strict {a b : Nat} (h : a < b) : units a < units b :=
  Nat.lt_of_lt_of_le (units_succ a) (units_mono h)

/-- Every distinct representable magnitude is farther away, or it ties with
an even candidate. Multiplication by the common scale cancels in comparisons. -/
theorem nearest {m n d : Nat} (h : cell m n d) {j : Nat} (hj : j ≠ m) :
    distance m n d < distance j n d ∨
    distance m n d = distance j n d ∧ evenWord m := by
  obtain ⟨hl, hr⟩ := cell_global h
  rcases Nat.lt_or_gt_of_ne hj with hj | hj
  · have hs := Nat.mul_lt_mul_of_pos_right (units_strict hj) h.1
    have hm := hl j hj
    rw [Nat.add_mul] at hm
    unfold bound at hm
    dsimp only [distance]
    rcases hm with hm | ⟨hm, he⟩
    · left; split <;> split <;> omega
    · right; exact ⟨by split <;> split <;> omega, he⟩
  · have hs := Nat.mul_lt_mul_of_pos_right (units_strict hj) h.1
    have hm := hr j hj
    rw [Nat.add_mul] at hm
    unfold bound at hm
    dsimp only [distance]
    rcases hm with hm | ⟨hm, he⟩
    · left; split <;> split <;> omega
    · right; exact ⟨by split <;> split <;> omega, he⟩

/-- A successful opcode certificate checks finite input/output encodings,
correct sign (including exact zero) and global nearest/even magnitude. -/
theorem opOK_sound {op : Op} {a b out : Nat} (h : opOK op a b out = true) :
    let v := exact op a b
    finite a = true ∧ finite b = true ∧ finite out = true ∧
    negative out = v.neg ∧ 0 < v.den ∧
    ∀ j, j ≠ magnitude out →
      distance (magnitude out) v.num v.den < distance j v.num v.den ∨
      distance (magnitude out) v.num v.den = distance j v.num v.den ∧ evenWord (magnitude out) := by
  simp only [opOK, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨ha, hb⟩, hout⟩, hsign⟩, hc⟩ := h
  exact ⟨ha, hb, hout, hsign, hc.1, fun _ hj => nearest hc hj⟩

end BenchABinary64
