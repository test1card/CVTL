import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Mass and background in the object enthalpy balance of coupled_stage2.
The unknown mass is allocated with fractions fᵢ. The background uses the
same fractions in the ambiguity result. Other flows, including the stage
equation, may depend on the common temperature path and the known controls.
-/

namespace CVTL.Identifiability.NetRemovalMass

open Set

noncomputable section

/-- Each path is the specific enthalpy hᵢ(Tᵢ(t)), in J/kg. The remaining
flux includes heater, contact, internal conduction and calibrated paths. -/
def ObjectSolves {ι : Type*} (fixed fraction : ι → ℝ) (path flux : ι → ℝ → ℝ)
    (times : Set ℝ) (mass background : ℝ) : Prop :=
  ∀ i t, t ∈ times → HasDerivAt
    (fun s => (fixed i + fraction i * mass) * path i s)
    (flux i t + fraction i * background) t

/-- The ambiguity uses constant rates of specific enthalpy, rather than
constant rates of temperature. It allows a temperature-dependent heat capacity
whenever the path in specific enthalpy satisfies these hypotheses. -/
theorem shiftObject {ι : Type*} (fixed fraction : ι → ℝ) (path flux : ι → ℝ → ℝ)
    (times : Set ℝ) (mass background rise shift : ℝ)
    (rates : ∀ i t, t ∈ times → fraction i ≠ 0 → HasDerivAt (path i) rise t)
    (solves : ObjectSolves fixed fraction path flux times mass background) :
    ObjectSolves fixed fraction path flux times (mass + shift) (background + shift * rise) := by
  intro i t ht
  by_cases absent : fraction i = 0
  · simpa only [absent, zero_mul, add_zero] using solves i t ht
  · have rate := rates i t ht absent
    refine (rate.const_mul _).congr_deriv ?_
    have key := (rate.const_mul (fixed i + fraction i * mass)).unique (solves i t ht)
    linear_combination key

/-- Mean heater power minus the known contribution to the rate of stored
energy, minus mass times the weighted specific-enthalpy rise (W/kg). -/
def netForMass (known mass rise : ℝ) : ℝ := known - mass * rise

theorem netShift (known mass rise shift : ℝ) :
    netForMass known (mass + shift) rise - netForMass known mass rise = -shift * rise := by
  unfold netForMass
  ring

/-- Two shared calibrations that satisfy the same two object balances have
the same mass and background whenever the known mean rises differ. -/
theorem twoWindowSeparation {mass mass' background background' x₁ x₂ y₁ y₂ : ℝ}
    (contrast : x₁ ≠ x₂)
    (first : mass * x₁ - background = y₁) (second : mass * x₂ - background = y₂)
    (first' : mass' * x₁ - background' = y₁) (second' : mass' * x₂ - background' = y₂) :
    mass' = mass ∧ background' = background := by
  have zero : (mass' - mass) * (x₁ - x₂) = 0 := by
    linear_combination first' - first - second' + second
  have same := sub_eq_zero.mp ((mul_eq_zero.mp zero).resolve_right (sub_ne_zero.mpr contrast))
  rw [same] at first'
  exact ⟨same, by linarith⟩

/-- Disagreement of two candidate object balances in W bounds the difference
in mass in kg. Both candidates use the same enthalpy rises x₁ and x₂ in W/kg. -/
theorem twoWindowMassBound {mass mass' background background' x₁ x₂ e₁ e₂ : ℝ}
    (contrast : x₁ ≠ x₂)
    (first : |(mass' * x₁ - background') - (mass * x₁ - background)| ≤ e₁)
    (second : |(mass' * x₂ - background') - (mass * x₂ - background)| ≤ e₂) :
    |mass' - mass| ≤ (e₁ + e₂) / |x₁ - x₂| := by
  apply (le_div_iff₀ (abs_pos.mpr (sub_ne_zero.mpr contrast))).2
  rw [← abs_mul, show (mass' - mass) * (x₁ - x₂) =
    ((mass' * x₁ - background') - (mass * x₁ - background)) -
      ((mass' * x₂ - background') - (mass * x₂ - background)) by ring]
  exact (abs_sub ..).trans (add_le_add first second)

/-- A contrast of supported windows can eliminate both an unknown common
background and an unknown common contact gain. The temperature-dependent
contact shape and its integrated gap must be common to both candidates. -/
theorem contrastMassBound {ι : Type*} [Fintype ι] (weight rise gap error : ι → ℝ)
    (dm dg db : ℝ) (constant : ∑ i, weight i = 0)
    (contact : ∑ i, weight i * gap i = 0)
    (contrast : ∑ i, weight i * rise i ≠ 0)
    (residual : ∀ i, |dm * rise i + dg * gap i - db| ≤ error i) :
    |dm| ≤ (∑ i, |weight i| * error i) / |∑ i, weight i * rise i| := by
  classical
  have linear : (∑ i, weight i * (dm * rise i + dg * gap i - db)) =
      dm * (∑ i, weight i * rise i) := by
    calc
      _ = ∑ i, (dm * (weight i * rise i) + dg * (weight i * gap i) - db * weight i) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by
        simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
          contact, constant, mul_zero, add_zero, sub_zero]
  apply (le_div_iff₀ (abs_pos.mpr contrast)).2
  rw [← abs_mul, ← linear]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
  intro i _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (residual i) (abs_nonneg _)

theorem netMassBound {known mass mass' rise bound : ℝ}
    (massBound : |mass' - mass| ≤ bound) :
    |netForMass known mass' rise - netForMass known mass rise| ≤ bound * |rise| := by
  rw [show netForMass known mass' rise - netForMass known mass rise =
    -(mass' - mass) * rise by unfold netForMass; ring, abs_mul, abs_neg]
  exact mul_le_mul_of_nonneg_right massBound (abs_nonneg _)

section TwoExperiments

-- Constant heat capacities 8 J/(kg K), stage mass and contact gain both 1.
def stage (t : ℝ) : ℝ := 8 + t / 64
def object (gap t : ℝ) : ℝ := stage t + gap
def warm (gap t : ℝ) : ℝ := 48 + 16 * (gap - 1) - t / 16
def heater (gap : ℝ) : ℝ := gap - 1 / 8
def lift (t₁ t₂ : ℝ) : ℝ := (t₂ - 4) / 4 + (t₁ - 48) / 16

private theorem rampDerivative (constant t : ℝ) :
    HasDerivAt (fun s : ℝ => constant + s / 64) (1 / 64) t := by
  simpa only [id_eq] using ((hasDerivAt_id t).div_const 64).const_add constant

/-- Gap 3/2 or 2 K gives distinct right-held heater inputs on [0,8] s.
Both parameter vectors generate the same nonconstant temperature paths.
The example assumes zero UDE output and calibrated lift and stage background. -/
theorem rampPair (gap t : ℝ) :
    object gap t - stage t = gap ∧ lift (warm gap t) (stage t) = gap ∧
    HasDerivAt (fun s => 8 * stage s)
      ((object gap t - stage t) + 1 / 8 - lift (warm gap t) (stage t)) t ∧
    HasDerivAt (fun s => (1 : ℝ) * (8 * object gap s))
      (heater gap + 1 / 4 - (object gap t - stage t)) t ∧
    HasDerivAt (fun s => (5 / 4 : ℝ) * (8 * object gap s))
      (heater gap + 9 / 32 - (object gap t - stage t)) t := by
  have contact : object gap t - stage t = gap := by simp [object]
  have cooling : lift (warm gap t) (stage t) = gap := by unfold lift warm stage; ring
  have objectRate : HasDerivAt (object gap) (1 / 64) t := by
    convert rampDerivative (8 + gap) t using 1
    funext s
    unfold object stage
    ring
  refine ⟨contact, cooling, ?_, ?_, ?_⟩
  · rw [contact, cooling]
    exact ((rampDerivative 8 t).const_mul 8).congr_deriv (by ring)
  · rw [contact]
    exact ((objectRate.const_mul 8).const_mul 1).congr_deriv (by unfold heater; ring)
  · rw [contact]
    exact ((objectRate.const_mul 8).const_mul (5 / 4)).congr_deriv (by unfold heater; ring)

/-- Window formula implemented by window_balance for the common ramps. -/
theorem rampWindow (gap mass : ℝ) {a b : ℝ} (ordered : a < b) :
    (heater gap * (b-a) - (mass * (8 * object gap b) - mass * (8 * object gap a)) -
      (8 * stage b - 8 * stage a)) / (b-a) =
      netForMass (heater gap - 1 / 8) mass (1 / 8) := by
  rw [div_eq_iff (sub_ne_zero.mpr ordered.ne')]
  unfold netForMass object stage
  ring

theorem rampNetShift (gap : ℝ) :
    netForMass (heater gap - 1 / 8) (5 / 4) (1 / 8) -
      netForMass (heater gap - 1 / 8) 1 (1 / 8) = -(1 / 32) := by
  norm_num [netForMass]

end TwoExperiments
end
end CVTL.Identifiability.NetRemovalMass
