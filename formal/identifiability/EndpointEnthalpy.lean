import ThermalWindow

/-! Metrology for the stored-energy term supplied to `TargetBudget.pairwiseBounds`.
`H` is the body's physical enthalpy in joules, including its mass. Temperatures
are in kelvin. The entire segment between each pair must lie in the declared
calibration range. Bounds are deterministic on the stated joint event. -/
namespace CVTL.Identifiability.EndpointEnthalpy
open Set ThermalWindow

/-- The measured increment uses the calibrated enthalpy curve `Hhat` at the
observed endpoints. Its increment error relative to the true `H` at those
same observed endpoints can be certified independently. An arbitrary constant
in either enthalpy datum cancels. The endpoint bounds need no independence. -/
theorem storedEnergy {H Hhat C : ℝ → ℝ} {a b cMax : ℝ}
    {t₀ t₁ y₀ y₁ e₀ e₁ eMaterial : ℝ}
    (continuous : ContinuousOn H (Icc a b))
    (derivative : ∀ t ∈ Ioo a b, HasDerivAt H (C t) t)
    (capacity : ∀ t ∈ Ioo a b, |C t| ≤ cMax) (nonneg : 0 ≤ cMax)
    (tStart : t₀ ∈ Icc a b) (tEnd : t₁ ∈ Icc a b)
    (yStart : y₀ ∈ Icc a b) (yEnd : y₁ ∈ Icc a b)
    (start : |y₀-t₀| ≤ e₀) (finish : |y₁-t₁| ≤ e₁)
    (material : |(Hhat y₁-Hhat y₀)-(H y₁-H y₀)| ≤ eMaterial) :
    |(Hhat y₁-Hhat y₀)-(H t₁-H t₀)| ≤ eMaterial+cMax*(e₀+e₁) := by
  have lip := rate_of_derivative continuous derivative capacity
  have early := (lip y₀ yStart t₀ tStart).trans (mul_le_mul_of_nonneg_left start nonneg)
  have late := (lip y₁ yEnd t₁ tEnd).trans (mul_le_mul_of_nonneg_left finish nonneg)
  have telescope : (H y₁-H y₀)-(H t₁-H t₀) = (H y₁-H t₁)-(H y₀-H t₀) := by ring
  have temps := abs_sub (H y₁-H t₁) (H y₀-H t₀)
  have both := abs_sub_le (Hhat y₁-Hhat y₀) (H y₁-H y₀) (H t₁-H t₀)
  rw [telescope] at both
  linarith only [both, temps, material, early, late]

/-- A calibrated *difference* of heat capacities in J/K bounds the material
term in joules using the observed span. No absolute origin for H is required. -/
theorem materialIncrement {H Hhat C Chat : ℝ → ℝ} {a b y₀ y₁ eC : ℝ}
    (contH : ContinuousOn H (Icc a b)) (contHat : ContinuousOn Hhat (Icc a b))
    (dH : ∀ t ∈ Ioo a b, HasDerivAt H (C t) t)
    (dHat : ∀ t ∈ Ioo a b, HasDerivAt Hhat (Chat t) t)
    (calibrated : ∀ t ∈ Ioo a b, |Chat t-C t| ≤ eC)
    (yStart : y₀ ∈ Icc a b) (yEnd : y₁ ∈ Icc a b) :
    |(Hhat y₁-Hhat y₀)-(H y₁-H y₀)| ≤ eC*|y₁-y₀| := by
  have delta := rate_of_derivative (contHat.sub contH)
    (fun t ht => (dHat t ht).sub (dH t ht)) calibrated y₁ yEnd y₀ yStart
  change |(Hhat y₁-H y₁)-(Hhat y₀-H y₀)| ≤ _ at delta
  rwa [show (Hhat y₁-Hhat y₀)-(H y₁-H y₀)=(Hhat y₁-H y₁)-(Hhat y₀-H y₀) by ring]

/-- Combine curve calibration and endpoint thermometry for the same body. -/
theorem calibratedStoredEnergy {H Hhat C Chat : ℝ → ℝ}
    {a b cMax t₀ t₁ y₀ y₁ e₀ e₁ eC : ℝ}
    (contH : ContinuousOn H (Icc a b)) (contHat : ContinuousOn Hhat (Icc a b))
    (dH : ∀ t ∈ Ioo a b, HasDerivAt H (C t) t)
    (dHat : ∀ t ∈ Ioo a b, HasDerivAt Hhat (Chat t) t)
    (capacity : ∀ t ∈ Ioo a b, |C t| ≤ cMax) (nonneg : 0 ≤ cMax)
    (calibrated : ∀ t ∈ Ioo a b, |Chat t-C t| ≤ eC)
    (tStart : t₀ ∈ Icc a b) (tEnd : t₁ ∈ Icc a b)
    (yStart : y₀ ∈ Icc a b) (yEnd : y₁ ∈ Icc a b)
    (start : |y₀-t₀| ≤ e₀) (finish : |y₁-t₁| ≤ e₁) :
    |(Hhat y₁-Hhat y₀)-(H t₁-H t₀)| ≤ eC*|y₁-y₀|+cMax*(e₀+e₁) :=
  storedEnergy contH dH capacity nonneg tStart tEnd yStart yEnd start finish
    (materialIncrement contH contHat dH dHat calibrated yStart yEnd)

/-- Invert the conservative watt budget for a common absolute temperature
error at both endpoints. `other` is all remaining joule uncertainty, including
material increment uncertainty. This equivalence concerns the allocated
budget; an observation can have a smaller realised error. -/
theorem commonEndpointTolerance {cMax eT other duration requested : ℝ}
    (positiveCapacity : 0 < cMax) (positiveDuration : 0 < duration) :
    (other+cMax*(eT+eT))/duration ≤ requested ↔
      eT ≤ (requested*duration-other)/(2*cMax) := by
  rw [div_le_iff₀ positiveDuration, le_div_iff₀ (mul_pos (by norm_num : (0:ℝ) < 2) positiveCapacity)]
  constructor <;> intro bound <;> linarith only [bound]

end CVTL.Identifiability.EndpointEnthalpy
