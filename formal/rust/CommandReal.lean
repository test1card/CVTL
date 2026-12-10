import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace CVTL.CommandReal

/-- Local specification for a finite nearest-rounded result. The application
uses the finite binary64 values as candidates. Ties may go either way. -/
def Nearest (finite : ℝ → Prop) (exact rounded : ℝ) : Prop :=
  ∀ c, finite c → |exact - rounded| ≤ |exact - c|

/-- If the finite successor is u, the upper edge of the rounding cell is at
most the midpoint between the rounded result and u. More distant candidates
above the result also give a valid (weaker) bound. -/
theorem upper_midpoint {finite : ℝ → Prop} {x r u : ℝ}
    (near : Nearest finite x r) (fu : finite u) (order : r < u) :
    x ≤ (r + u) / 2 := by
  have h := near u fu
  have l := le_abs_self (x - r)
  rcases le_total x u with hx | hx
  · rw [abs_of_nonpos (sub_nonpos.mpr hx)] at h
    linarith
  · rw [abs_of_nonneg (sub_nonneg.mpr hx)] at h
    linarith

/-- A rounded sum of two nonnegative representable inputs is at least either
operand. This also handles the least positive subnormal and signed zeros
without assuming a relative error estimate near zero. -/
theorem operands_le_rounded {finite : ℝ → Prop} {a b r : ℝ}
    (fa : finite a) (fb : finite b) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (near : Nearest finite (a + b) r) : a ≤ r ∧ b ≤ r := by
  have left := near a fa
  have right := near b fb
  simp only [add_sub_cancel_left, abs_of_nonneg hb] at left
  simp only [add_sub_cancel_right, abs_of_nonneg ha] at right
  have l := le_abs_self (a + b - r)
  constructor <;> linarith

/-- The source guard for a finite rounded sum, after negating the fault
condition. None represents a successor equal to positive infinity. The rounded
sum itself may overflow to infinity; such a sum fails the source guard for
every finite cap and has no finite branch in this real-valued model. -/
def PassFiniteSum (rounded cap : ℝ) (successor : Option ℝ) : Prop :=
  rounded ≤ 0 ∨ ∃ u, successor = some u ∧ u ≤ cap

theorem accepted_sum {finite : ℝ → Prop} {a b r cap : ℝ} {successor : Option ℝ}
    (fa : finite a) (fb : finite b) (fc : finite cap) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (near : Nearest finite (a + b) r)
    (successor_gt : ∀ u, successor = some u → r < u)
    (accepted : PassFiniteSum r cap successor) :
    a + b = 0 ∨ a + b < cap := by
  rcases accepted with hz | ⟨u, hu, hc⟩
  · have ⟨la, lb⟩ := operands_le_rounded fa fb ha hb near
    left
    linarith
  · have hr := lt_of_lt_of_le (successor_gt u hu) hc
    have h := upper_midpoint near fc hr
    right
    linarith

theorem exact_cap {finite : ℝ → Prop} {a b r cap : ℝ} {successor : Option ℝ}
    (fa : finite a) (fb : finite b) (fc : finite cap)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ cap)
    (near : Nearest finite (a + b) r)
    (successor_gt : ∀ u, successor = some u → r < u)
    (accepted : PassFiniteSum r cap successor) : a + b ≤ cap := by
  rcases accepted_sum fa fb fc ha hb near successor_gt accepted with hz | hl
  · simpa only [hz] using hc
  · exact hl.le

/-- Compose the sum check with upper bounds on the heating of each branch. -/
theorem heat_cap {finite : ℝ → Prop} {heatA heatB a b r cap : ℝ} {successor : Option ℝ}
    (fa : finite a) (fb : finite b) (fc : finite cap) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hc : 0 ≤ cap) (powerA : heatA ≤ a) (powerB : heatB ≤ b)
    (near : Nearest finite (a + b) r)
    (successor_gt : ∀ u, successor = some u → r < u)
    (accepted : PassFiniteSum r cap successor) : heatA + heatB ≤ cap :=
  (add_le_add powerA powerB).trans (exact_cap fa fb fc ha hb hc near successor_gt accepted)

/-- Strict comparison of the rounded voltage against a representable cap gives
an exact-real margin. Equality requires a separate rounding-cell bound. -/
theorem voltage_under_strict_margin {finite : ℝ → Prop} {actual rounded cap : ℝ}
    (near : Nearest finite actual rounded) (fc : finite cap) (strict : rounded < cap) :
    actual < cap := by
  have h := upper_midpoint near fc strict
  linarith

/-- The two successive rounded multiplications and outward steps used on the
finite, nonzero path of Controller::upper_power. -/
theorem heater_power_upper {finite : ℝ → Prop} {i resistance r₁ u₁ r₂ u₂ : ℝ}
    (hi : 0 ≤ i) (first : Nearest finite (i * resistance) r₁)
    (f₁ : finite u₁) (s₁ : r₁ < u₁)
    (second : Nearest finite (i * u₁) r₂)
    (f₂ : finite u₂) (s₂ : r₂ < u₂) : i * (i * resistance) ≤ u₂ := by
  have h₁ := upper_midpoint first f₁ s₁
  have h₂ := upper_midpoint second f₂ s₂
  apply le_trans (mul_le_mul_of_nonneg_left (show i * resistance ≤ u₁ by linarith) hi)
  linarith

/-- In the synthetic voltage example v is the f64 computed by the plain
product and u is its binary64 successor. The theorem checks the exact
arithmetic and placement strictly inside v's upper half-cell. -/
theorem sense_voltage_witness :
    let d := 1 / (2 : ℝ)^53
    let i := 1 / 2 + d
    let v := 11 / 2 + 8*d
    let u := v + 8*d
    i * 11 - v = 3*d ∧ v < i * 11 ∧ i * 11 < (v + u) / 2 := by
  norm_num

/-- Both power operands are representable. The exact sum is below cap 1,
but at the midpoint between its predecessor and 1. Binary64 ties-to-even
selects 1, so stepping outward rejects this sum. -/
theorem below_cap_midpoint :
    let a := (1 : ℝ) / 2
    let b := a - 1 / (2 : ℝ)^54
    let pred := 1 - 1 / (2 : ℝ)^53
    a + b = (pred + 1) / 2 ∧ a + b < 1 := by
  norm_num

end CVTL.CommandReal
