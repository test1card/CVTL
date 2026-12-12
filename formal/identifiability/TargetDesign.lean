import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Sufficient design contrasts for excluding the two target-changing
four-node RHS transformations in TargetGauges. Equalities are tested on rates
at two design points sharing nuisance coordinates. Neither equality nor
closeness of retained temperature readings implies the hypotheses on rates. -/
namespace CVTL.Identifiability.TargetDesign

noncomputable def smoothFloor (f h x : ℝ) : ℝ :=
  f + h * Real.log (1 + Real.exp ((x-f)/h))

theorem smoothFloorInjective (f : ℝ) {h : ℝ} (hh : 0 < h) :
    Function.Injective (smoothFloor f h) := by
  intro x y he
  unfold smoothFloor at he
  have eqLog := (mul_right_inj' hh.ne').mp (add_left_cancel he)
  have heq := congrArg Real.exp eqLog
  rw [Real.exp_log (by positivity), Real.exp_log (by positivity)] at heq
  have e := Real.exp_injective (add_left_cancel heq)
  exact sub_left_injective (div_left_inj' hh.ne' |>.mp e)

private theorem increment (f T u v h : ℝ) :
    smoothFloor f h (T+v) - smoothFloor f h (T+u) =
      h * Real.log ((1 + Real.exp ((T-f)/h) * Real.exp (v/h)) /
                    (1 + Real.exp ((T-f)/h) * Real.exp (u/h))) := by
  have factor (s : ℝ) : Real.exp ((T+s-f)/h) = Real.exp ((T-f)/h) * Real.exp (s/h) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [Real.log_div (by positivity) (by positivity)]
  simp only [smoothFloor, factor]
  ring

/-- Two distinct measured T₂ values distinguish any two fixed raw offsets by
the difference of their effective-temperature increments in exact arithmetic.
This uses the curvature of the smooth floor even on its nearly linear tail. -/
theorem boundaryIncrementSeparates (f : ℝ) {T₁ T₂ h u v : ℝ}
    (hh : 0 < h) (distinct : T₁ ≠ T₂)
    (same : smoothFloor f h (T₁+v) - smoothFloor f h (T₁+u) =
      smoothFloor f h (T₂+v) - smoothFloor f h (T₂+u)) : v = u := by
  rw [increment f T₁ u v h, increment f T₂ u v h] at same
  have logs := (mul_right_inj' hh.ne').mp same
  have ratios := congrArg Real.exp logs
  rw [Real.exp_log (by positivity), Real.exp_log (by positivity)] at ratios
  have cross := (div_eq_div_iff (by positivity) (by positivity)).mp ratios
  have product : (Real.exp ((T₁-f)/h) - Real.exp ((T₂-f)/h)) *
      (Real.exp (v/h) - Real.exp (u/h)) = 0 := by linarith only [cross]
  rcases mul_eq_zero.mp product with zero | zero
  · have e := Real.exp_injective (sub_eq_zero.mp zero)
    exact (distinct (sub_left_injective ((div_left_inj' hh.ne').mp e))).elim
  · exact (div_left_inj' hh.ne').mp (Real.exp_injective (sub_eq_zero.mp zero))

private theorem tailFormula (f x : ℝ) {h : ℝ} (hh : 0 < h) :
    smoothFloor f h x = x + h * Real.log (1 + Real.exp (-((x-f)/h))) := by
  let z := (x-f)/h
  have split : 1 + Real.exp z = Real.exp z * (1 + Real.exp (-z)) := by
    rw [mul_add, mul_one, ← Real.exp_add, add_neg_cancel, Real.exp_zero, add_comm]
  change f + h * Real.log (1 + Real.exp z) = _
  rw [split, Real.log_mul (by positivity) (by positivity), Real.log_exp]
  dsimp [z]
  field_simp
  ring

/-- At a positive offset increment d, the effective increment falls short of
the linear increment by at most h exp(-(x-f)/h). Thus the exact contrast can
be exponentially small on the warm tail although it is nonzero. -/
theorem warmTailBound (f x : ℝ) {h d : ℝ} (hh : 0 < h) (hd : 0 ≤ d) :
    0 ≤ d - (smoothFloor f h (x+d) - smoothFloor f h x) ∧
    d - (smoothFloor f h (x+d) - smoothFloor f h x) ≤ h * Real.exp (-((x-f)/h)) := by
  rw [tailFormula f (x+d) hh, tailFormula f x hh]
  have ord : -((x+d-f)/h) ≤ -((x-f)/h) :=
    neg_le_neg ((div_le_div_iff_of_pos_right hh).mpr (by linarith))
  have logs := Real.log_le_log (by positivity : 0 < 1 + Real.exp (-((x+d-f)/h)))
    (add_le_add_right (Real.exp_le_exp.mpr ord) 1)
  have nonneg := Real.log_nonneg (le_add_of_nonneg_right (Real.exp_pos (-((x+d-f)/h))).le : 1 ≤ 1 + Real.exp (-((x+d-f)/h)))
  have upper := Real.log_le_sub_one_of_pos (by positivity : 0 < 1 + Real.exp (-((x-f)/h)))
  constructor
  · linarith only [mul_le_mul_of_nonneg_left logs hh.le]
  · nlinarith only [mul_nonneg hh.le nonneg, mul_le_mul_of_nonneg_left upper hh.le]

/-- Shared additive background and boundary calibration, fixed positive
constant contact gain, and both effective stage temperatures in the interior
where the contact primitive has that gain. The sampled positions may belong to
one experiment or distinct experiments with shared B0, offset and gain. -/
theorem excludeContact (f : ℝ) {h T₁ T₂ u v gain b : ℝ} (hh : 0 < h)
    (hg : 0 < gain) (distinct : T₁ ≠ T₂)
    (first : b + gain * (smoothFloor f h (T₁+v) - smoothFloor f h (T₁+u)) = 0)
    (second : b + gain * (smoothFloor f h (T₂+v) - smoothFloor f h (T₂+u)) = 0) :
    v = u ∧ b = 0 := by
  have e := boundaryIncrementSeparates f hh distinct (u := u) (v := v)
    ((mul_right_inj' hg.ne').mp (by linarith only [first, second]))
  subst v
  exact ⟨rfl, by simpa using first⟩

/-- If the additive wire increment is common at two distinct nominal powers,
the allowed power-scale discrepancy is bounded by the residual uncertainty in
the heater RHS at those powers. Both residuals must refer to the same units. -/
theorem powerResidualBound {p q s wire ε : ℝ} (distinct : p ≠ q)
    (first : |p*s + wire| ≤ ε) (second : |q*s + wire| ≤ ε) :
    |s| ≤ 2*ε/|p-q| ∧ |wire| ≤ ε + |p| * (2*ε/|p-q|) := by
  have pos := abs_pos.mpr (sub_ne_zero.mpr distinct)
  have diff : |(p-q)*s| ≤ ε+ε := by
    rw [show (p-q)*s = (p*s+wire) + (-(q*s+wire)) by ring]
    exact (abs_add_le ..).trans (add_le_add first (by rw [abs_neg]; exact second))
  have hs : |s| ≤ 2*ε/|p-q| := by
    apply (le_div_iff₀ pos).mpr
    rw [mul_comm, ← abs_mul]
    linarith only [diff]
  refine ⟨hs, ?_⟩
  calc |wire| = |(p*s+wire) + (-(p*s))| := by ring_nf
       _ ≤ |p*s+wire| + |-(p*s)| := abs_add_le ..
       _ ≤ ε + |p| * (2*ε/|p-q|) := by
         rw [abs_neg, abs_mul]
         exact add_le_add first (mul_le_mul_of_nonneg_left hs (abs_nonneg _))

/-- At fixed nominal intercept, nonzero wire conductance, and distinct powers,
exact heater RHS invariance forces both the fitted raw power fraction and the
intercept offset to agree. No varying cold-lead heat is included. -/
theorem excludeWire (f intercept : ℝ) {h hp g p q a b u v : ℝ} (hh : 0 < h)
    (hpow : 0 < hp) (hg : 0 < g) (distinct : p ≠ q)
    (first : p*(smoothFloor 0 hp (1+b) - smoothFloor 0 hp (1+a)) +
      g*(smoothFloor f h (intercept+v) - smoothFloor f h (intercept+u)) = 0)
    (second : q*(smoothFloor 0 hp (1+b) - smoothFloor 0 hp (1+a)) +
      g*(smoothFloor f h (intercept+v) - smoothFloor f h (intercept+u)) = 0) :
    b = a ∧ v = u := by
  have hprod : (p-q)*(smoothFloor 0 hp (1+b) - smoothFloor 0 hp (1+a)) = 0 := by
    linarith only [first, second]
  have hs := (mul_eq_zero.mp hprod).resolve_left (sub_ne_zero.mpr distinct)
  have hw : smoothFloor f h (intercept+v) - smoothFloor f h (intercept+u) = 0 := by
    rw [hs, mul_zero, zero_add] at first
    exact (mul_eq_zero.mp first).resolve_left hg.ne'
  exact ⟨add_left_cancel (smoothFloorInjective 0 hpow (sub_eq_zero.mp hs)),
    add_left_cancel (smoothFloorInjective f hh (sub_eq_zero.mp hw))⟩

/-- Contrasting one constant T₂ per run cannot remove a common offset move
when each run has a separately adjustable background. -/
theorem perRunBackground {D : Type*} (T : D → ℝ) (f h gain u v : ℝ) :
    ∃ b : D → ℝ, ∀ i, b i +
      gain * (smoothFloor f h (T i+v) - smoothFloor f h (T i+u)) = 0 := by
  refine ⟨fun i => -(gain * (smoothFloor f h (T i+v) - smoothFloor f h (T i+u))), ?_⟩
  intro i
  exact neg_add_cancel _

/-- At one nonzero power per run, a separate scale move in each run can
compensate one common wire change. For raw realizability the *new* scale must
stay positive (TargetGauges.powerScaleAttainable). -/
theorem perRunPower {D : Type*} (P : D → ℝ) (hp : ∀ i, P i ≠ 0) (wire : ℝ) :
    ∃ s : D → ℝ, ∀ i, P i * s i + wire = 0 := by
  refine ⟨fun i => -wire / P i, ?_⟩
  intro i
  field_simp [hp i]
  ring

end CVTL.Identifiability.TargetDesign
