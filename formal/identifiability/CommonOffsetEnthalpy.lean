import EndpointEnthalpy
import Mathlib.Analysis.Calculus.Deriv.Shift

namespace CVTL.Identifiability.EndpointEnthalpy
open Set ThermalWindow

/-- A common additive offset on both temperature readings changes the stored
energy according to the variation of capacity across the temperature span.
The four temperatures bound the entire swept interval for either offset sign. -/
theorem commonOffset {H C : ℝ → ℝ} {lo hi a b δ K : ℝ}
    (contH : ContinuousOn H (Icc lo hi))
    (dH : ∀ t ∈ Ioo lo hi, HasDerivAt H (C t) t)
    (capacityLip : ∀ x ∈ Ioo lo hi, ∀ y ∈ Ioo lo hi, |C x - C y| ≤ K * |x - y|)
    (start : a ∈ Icc lo hi) (finish : b ∈ Icc lo hi)
    (shiftStart : a + δ ∈ Icc lo hi) (shiftEnd : b + δ ∈ Icc lo hi) :
    |(H (b + δ) - H (a + δ)) - (H b - H a)| ≤ K * |b - a| * |δ| := by
  have limits {x : ℝ} (hx : x ∈ Icc lo hi) (hxδ : x + δ ∈ Icc lo hi) :
      lo ≤ x + min 0 δ ∧ x + max 0 δ ≤ hi := by
    rcases le_total 0 δ with h | h
    · simpa [min_eq_left h, max_eq_right h] using And.intro hx.1 hxδ.2
    · simpa [min_eq_right h, max_eq_left h] using And.intro hxδ.1 hx.2
  have shiftedCont {x : ℝ} (hx : x ∈ Icc lo hi) (hxδ : x + δ ∈ Icc lo hi) :
      ContinuousOn (fun u => H (x + u)) (uIcc 0 δ) :=
    contH.comp (continuous_const.add continuous_id).continuousOn fun _ hu =>
      ⟨(limits hx hxδ).1.trans (add_le_add_right hu.1 _),
       (add_le_add_right hu.2 _).trans (limits hx hxδ).2⟩
  have inner {x u : ℝ} (hx : x ∈ Icc lo hi) (hxδ : x + δ ∈ Icc lo hi)
      (hu : u ∈ uIoo 0 δ) : x + u ∈ Ioo lo hi :=
    ⟨(limits hx hxδ).1.trans_lt (add_lt_add_right hu.1 _),
     (add_lt_add_right hu.2 _).trans_le (limits hx hxδ).2⟩
  have shiftedDeriv {x u : ℝ} (ht : x + u ∈ Ioo lo hi) :
      HasDerivAt (fun v => H (x + v)) (C (x + u)) u := by
    exact (dH _ ht).comp_const_add x u
  have bound := rate_of_derivative ((shiftedCont finish shiftEnd).sub (shiftedCont start shiftStart))
    (fun u hu => (shiftedDeriv (inner finish shiftEnd hu)).sub (shiftedDeriv (inner start shiftStart hu)))
    (r := K * |b - a|) (fun u hu => by
      simpa only [add_sub_add_right_eq_sub] using
        capacityLip _ (inner finish shiftEnd hu) _ (inner start shiftStart hu))
    δ (right_mem_uIcc : δ ∈ uIcc 0 δ) 0 (left_mem_uIcc : (0 : ℝ) ∈ uIcc 0 δ)
  simpa using bound

/-- Split the observed thermometer errors into a shared offset and bounded
endpoint residuals. The calibrated increment error is evaluated at the actual
observations. Every term in the result has units of joules. -/
theorem commonOffsetStoredEnergy {H Hhat C : ℝ → ℝ} {lo hi a b δ K cMax y₀ y₁ e₀ e₁ eMaterial : ℝ}
    (contH : ContinuousOn H (Icc lo hi))
    (dH : ∀ t ∈ Ioo lo hi, HasDerivAt H (C t) t)
    (capacityLip : ∀ x ∈ Ioo lo hi, ∀ y ∈ Ioo lo hi, |C x - C y| ≤ K * |x - y|)
    (capacity : ∀ t ∈ Ioo lo hi, |C t| ≤ cMax) (nonneg : 0 ≤ cMax)
    (start : a ∈ Icc lo hi) (finish : b ∈ Icc lo hi)
    (shiftStart : a + δ ∈ Icc lo hi) (shiftEnd : b + δ ∈ Icc lo hi)
    (yStart : y₀ ∈ Icc lo hi) (yEnd : y₁ ∈ Icc lo hi)
    (resStart : |y₀ - (a + δ)| ≤ e₀) (resEnd : |y₁ - (b + δ)| ≤ e₁)
    (material : |(Hhat y₁ - Hhat y₀) - (H y₁ - H y₀)| ≤ eMaterial) :
    |(Hhat y₁ - Hhat y₀) - (H b - H a)| ≤ eMaterial + cMax * (e₀ + e₁) + K * |b - a| * |δ| :=
  (abs_sub_le _ (H (b + δ) - H (a + δ)) _).trans (add_le_add
    (storedEnergy contH dH capacity nonneg shiftStart shiftEnd yStart yEnd resStart resEnd material)
    (commonOffset contH dH capacityLip start finish shiftStart shiftEnd))

end CVTL.Identifiability.EndpointEnthalpy
