import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.Linarith

/-!
Sufficient criterion for global identification on a specified convex domain.
The map μ may stack predictions for several fixed experiments. θ ranges over
the chosen reduced coordinates; A is one fixed continuous linear map for all
θ. The uniform operator-norm bound is a hypothesis, including on the boundary.
Applying the result to CVTL requires identifying μ and its derivative for the
actual design and certifying that bound throughout the proposed domain.
-/
namespace CVTL.Identifiability.GlobalJacobian

open Set

section Derivative
variable {Θ Y : Type*} [NormedAddCommGroup Θ] [NormedSpace ℝ Θ]
  [NormedAddCommGroup Y] [NormedSpace ℝ Y]
  {D : Set Θ} {μ : Θ → Y} {J : Θ → Θ →L[ℝ] Y} {A : Y →L[ℝ] Θ} {κ : ℝ}

/-- Quantitative separation of any two parameters in the same convex domain. -/
theorem correctedSeparation (convex : Convex ℝ D)
    (derivative : ∀ θ ∈ D, HasFDerivWithinAt μ (J θ) D θ)
    (bound : ∀ θ ∈ D, ‖A.comp (J θ) - ContinuousLinearMap.id ℝ Θ‖ ≤ κ)
    {x y : Θ} (hx : x ∈ D) (hy : y ∈ D) :
    (1 - κ) * ‖y - x‖ ≤ ‖A (μ y - μ x)‖ := by
  have corrected : ∀ θ ∈ D, HasFDerivWithinAt (A ∘ μ) (A.comp (J θ)) D θ :=
    fun θ hθ => A.hasFDerivAt.comp_hasFDerivWithinAt θ (derivative θ hθ)
  have remainder := convex.norm_image_sub_le_of_norm_hasFDerivWithin_le' corrected bound hx hy
  change ‖A (μ y) - A (μ x) - (y - x)‖ ≤ κ * ‖y - x‖ at remainder
  rw [← map_sub] at remainder
  have reverse := norm_sub_norm_le (y - x) (A (μ y - μ x))
  rw [norm_sub_rev (y - x) (A (μ y - μ x))] at reverse
  linarith

/-- κ < 1 rules out a distinct parameter with the same joint prediction. -/
theorem injectiveOn (convex : Convex ℝ D)
    (derivative : ∀ θ ∈ D, HasFDerivWithinAt μ (J θ) D θ)
    (bound : ∀ θ ∈ D, ‖A.comp (J θ) - ContinuousLinearMap.id ℝ Θ‖ ≤ κ)
    (margin : κ < 1) : InjOn μ D := by
  intro x hx y hy same
  have sep := correctedSeparation convex derivative bound hx hy
  rw [same, sub_self, map_zero, norm_zero] at sep
  by_contra different
  have pos := mul_pos (sub_pos.mpr margin) (norm_pos_iff.mpr (sub_ne_zero.mpr (Ne.symm different)))
  exact (not_lt_of_ge sep) pos

end Derivative

/-- Any observation law whose expectation (or other fixed functional) recovers
    μ is also injective on the same domain. This is a population-law statement. -/
theorem lawInjectiveOn {Θ Y Law : Type*} {D : Set Θ} {μ : Θ → Y} (law : Θ → Law) (recover : Law → Y)
    (recovers : ∀ θ ∈ D, recover (law θ) = μ θ) (inj : InjOn μ D) :
    InjOn law D := by
  intro x hx y hy same
  apply inj hx hy
  rw [← recovers x hx, ← recovers y hy, same]

end CVTL.Identifiability.GlobalJacobian
