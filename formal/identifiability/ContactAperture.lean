import ThermalWindow
import ContactSlope
import ContactMeanDiameter
import Mathlib.MeasureTheory.Function.LocallyIntegrable

/-! Bias from averaging temperatures over a finite physical time aperture. -/
namespace CVTL.Identifiability.ContactAperture
noncomputable section
open Set MeasureTheory ContactMeanDiameter
open scoped NNReal

/-- Times are physical seconds. The actual aperture weight has unit total mass and
is concentrated on the certified interval. Its mean absolute displacement from its
reference time is bounded separately from the reference-to-nominal timing error. -/
structure Aperture (lo hi nominal : ℝ) where
  weight : Measure ℝ
  probability : IsProbabilityMeasure weight
  reference : ℝ
  meanOffset : ℝ
  clockError : ℝ
  support : ∀ᵐ t ∂weight, t ∈ Icc lo hi
  nominal_mem : nominal ∈ Icc lo hi
  offset_bound : (∫ t, |t-reference| ∂weight) ≤ meanOffset
  clock_bound : |reference-nominal| ≤ clockError

/-- A calibrated full support width bounds the mean absolute time offset
without an assumption about the shape of the weights within that support. -/
theorem centeredSupportOffset (μ : Measure ℝ) [IsProbabilityMeasure μ] {reference width : ℝ}
    (support : ∀ᵐ t ∂μ, t ∈ Icc (reference-width/2) (reference+width/2)) :
    (∫ t, |t-reference| ∂μ) ≤ width/2 := by
  have cont : Continuous (fun t : ℝ => |t-reference|) := by fun_prop
  have intg := cont.continuousOn.integrableOn_Icc (μ := μ)
    (a := reference-width/2) (b := reference+width/2)
  rw [IntegrableOn, Measure.restrict_eq_self_of_ae_mem support] at intg
  have bound := integral_mono_ae intg (integrable_const (width/2))
    (support.mono (fun _ ht => abs_le.mpr ⟨by linarith [ht.1], by linarith [ht.2]⟩))
  simpa only [integral_const,probReal_univ,one_smul] using bound

/-- The aperture mean encloses the nominal reading under a Lipschitz bound
    restricted to the calibrated time interval. -/
theorem readingLipschitz {l u t : ℝ} (A : Aperture l u t) {T : ℝ → ℝ} {r : ℝ≥0}
    (rate : LipschitzOnWith r T (Icc l u)) :
    |(∫ s, T s ∂A.weight)-T t| ≤ r*(A.meanOffset+A.clockError) := by
  let _ := A.probability
  have intg {f : ℝ → ℝ} (hf : ContinuousOn f (Icc l u)) : Integrable f A.weight := by
    have h := hf.integrableOn_Icc (μ := A.weight)
    rwa [IntegrableOn,Measure.restrict_eq_self_of_ae_mem A.support] at h
  have ti := intg rate.continuousOn
  have ai : Integrable (fun s => |s-A.reference|) A.weight := intg (by fun_prop)
  have ni : Integrable (fun s => |s-t|) A.weight := intg (by fun_prop)
  have time : (∫ s, |s-t| ∂A.weight) ≤ A.meanOffset+A.clockError := calc
    _ ≤ ∫ s, (|s-A.reference|+|A.reference-t|) ∂A.weight :=
      integral_mono ni (ai.add (integrable_const _)) (fun s => abs_sub_le s A.reference t)
    _ = (∫ s, |s-A.reference| ∂A.weight)+|A.reference-t| := by
      rw [integral_add ai (integrable_const _)]; simp
    _ ≤ _ := add_le_add A.offset_bound A.clock_bound
  calc
    _ = |∫ s, (T s-T t) ∂A.weight| := by rw [integral_sub ti (integrable_const _)]; simp
    _ ≤ ∫ s, |T s-T t| ∂A.weight := abs_integral_le_integral_abs
    _ ≤ ∫ s, r*|s-t| ∂A.weight := integral_mono_ae
      (ti.sub (integrable_const _)).abs (ni.const_mul r)
      (A.support.mono (fun x hx => by
        simpa only [Real.dist_eq] using rate.dist_le_mul x hx t A.nominal_mem))
    _ = r*(∫ s, |s-t| ∂A.weight) := integral_const_mul _ _
    _ ≤ _ := mul_le_mul_of_nonneg_left time r.coe_nonneg

/-- Single mean reading, with no regularity needed outside the certified interval. -/
theorem reading {l u t r : ℝ} (A : Aperture l u t) {T d : ℝ → ℝ} (hr : 0 ≤ r)
    (cont : ContinuousOn T (Icc l u)) (der : ∀ s ∈ Ioo l u, HasDerivAt T (d s) s)
    (speed : ∀ s ∈ Ioo l u, |d s| ≤ r) :
    |(∫ s, T s ∂A.weight)-T t| ≤ r*(A.meanOffset+A.clockError) := by
  apply readingLipschitz A (r := ⟨r,hr⟩)
  apply LipschitzOnWith.of_dist_le_mul
  intro x hx y hy
  change |T x-T y| ≤ r*|x-y|
  exact
    ThermalWindow.rate_of_derivative cont der speed x hx y hy

/-- With unit weights the budget is in kelvins. With heat capacities Cⱼ in J/K
it is in joules. Signed channel offsets cancel between early and late readings. -/
def budget (C : Bool → ℝ) (e : Bool → Bool → ℝ) : ℝ :=
  C true*(e true true+e true false)+C false*(e false true+e false false)

theorem four_readings (C : Bool → ℝ) (m ideal e : Bool → Bool → ℝ) (bias : Bool → ℝ)
    (hC : ∀ j, 0 ≤ C j) (err : ∀ j k, |(m j k-bias j)-ideal j k| ≤ e j k) :
    |contrast C m-contrast C ideal| ≤ budget C e := by
  apply incrementBudget C m ideal (fun j => e j true+e j false) hC
  intro j
  let δ k := m j k-bias j-ideal j k
  have eq : m j true-m j false-(ideal j true-ideal j false)=δ true-δ false := by dsimp [δ]; ring
  rw [eq]
  exact (abs_sub ..).trans (add_le_add (err j true) (err j false))

/-- Composition for one physical world. Aperture weights and timing budgets
may differ at every endpoint; the offset may differ between the two programs. -/
theorem mixed_mean {T d : Bool → ℝ → ℝ} (C lo hi rate : Bool → ℝ) (time : Bool → ℝ)
    (A : ∀ j k, Aperture (lo j) (hi j) (time k)) (m : Bool → Bool → ℝ) (bias : Bool → ℝ)
    (hC : ∀ j, 0 ≤ C j) (hr : ∀ j, 0 ≤ rate j)
    (cont : ∀ j, ContinuousOn (T j) (Icc (lo j) (hi j)))
    (der : ∀ j t, t ∈ Ioo (lo j) (hi j) → HasDerivAt (T j) (d j t) t)
    (speed : ∀ j t, t ∈ Ioo (lo j) (hi j) → |d j t| ≤ rate j)
    (mean : ∀ j k, m j k=(∫ t, T j t ∂(A j k).weight)+bias j) :
    |contrast C m-contrast C (fun j k => T j (time k))| ≤
      budget C (fun j k => rate j*((A j k).meanOffset+(A j k).clockError)) := by
  apply four_readings _ _ _ _ bias hC
  intro j k
  rw [mean,add_sub_cancel_right]
  exact reading (A j k) (hr j) (cont j) (der j) (speed j)

/-- Direct bias premise of ContactMeanDiameter.gainDiameter, in joules when
C carries J/K. Each world can have different calibrated aperture weights. -/
theorem diameter_bias (C : Bool → ℝ) (T₁ T₂ : Bool → ℝ → ℝ) (m₁ m₂ : Bool → Bool → ℝ)
    {h B₁ B₂ : ℝ} (one : |contrast C m₁-contrast C (endpoints T₁ h)| ≤ B₁)
    (two : |contrast C m₂-contrast C (endpoints T₂ h)| ≤ B₂) :
    |contrast C (endpoints (fun j t => T₁ j t-T₂ j t) h)-
      (contrast C m₁-contrast C m₂)| ≤ B₁+B₂ := by
  have eq : contrast C (endpoints (fun j t => T₁ j t-T₂ j t) h)-(contrast C m₁-contrast C m₂)=
      (contrast C (endpoints T₁ h)-contrast C m₁)-(contrast C (endpoints T₂ h)-contrast C m₂) := by
    unfold contrast endpoints
    ring
  rw [eq]
  rw [abs_sub_comm] at one two
  exact (abs_sub ..).trans (add_le_add one two)

open ContactSlope

/-- Uniform stage rate on the full [0,1/8] s support of the two-program fixture.
The initial calibration and slope drift are precisely those of ContactSource. -/
def fixtureRate (j : Bool) : ℝ := initialBound j/8+curvature j/8

theorem fixture_speed (j a : Bool) {c : ℝ} (close : |c-target j| ≤ 1/1024)
    {d : ℝ → ℝ} (drift : ∀ t ∈ Ioo (0:ℝ) (1/8), |d t-stage0 a c/8| ≤ curvature j*t)
    {t : ℝ} (ht : t ∈ Ioo (0:ℝ) (1/8)) : |d t| ≤ fixtureRate j := by
  have p : 0 ≤ curvature j := by cases j <;> norm_num [curvature]
  have s := (initial_rates j a close).2
  have tri := abs_add_le (d t-stage0 a c/8) (stage0 a c/8)
  rw [sub_add_cancel,abs_div,abs_of_pos (by norm_num : (0:ℝ)<8)] at tri
  unfold fixtureRate
  linarith only [tri,s,drift t ht,mul_le_mul_of_nonneg_left ht.2.le p]

/-- If every sum of mean aperture displacement and clock error is at most ε
seconds, the single-world mixed-temperature bias is at most (121/256) ε kelvins. -/
theorem fixture_uniform (ε : ℝ) (δ : Bool → Bool → ℝ) (cal : ∀ j k, δ j k ≤ ε) :
    budget (fun _ => 1) (fun j k => fixtureRate j*δ j k) ≤ (121/256)*ε := by
  simp only [budget,fixtureRate,initialBound,curvature,ite_true,Bool.false_eq_true,ite_false,one_mul]
  linarith only [cal true true,cal true false,cal false true,cal false false]

end
end CVTL.Identifiability.ContactAperture
