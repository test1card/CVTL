import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.MeasureTheory.Measure.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CVTL.Identifiability.IntervalPower
open MeasureTheory

variable {Y : Type*} [MeasurableSpace Y]

/-- Neyman–Pearson for arbitrary randomized tests. L is the alternate density
relative to the null law. The comparator rejects exactly on L > cut, with ties
immaterial in this proof. Integrability is explicit. -/
theorem likelihoodRatioDominates (null : Measure Y) (L φ ψ : Y → ℝ) (cut : ℝ)
    (hc : 0 ≤ cut) (range : ∀ y, 0 ≤ φ y ∧ φ y ≤ 1)
    (threshold : ∀ y, ψ y = if cut < L y then 1 else 0)
    (hφ : Integrable φ null) (hψ : Integrable ψ null)
    (hφL : Integrable (fun y => φ y * L y) null)
    (hψL : Integrable (fun y => ψ y * L y) null)
    (size : (∫ y, φ y ∂null) ≤ ∫ y, ψ y ∂null) :
    (∫ y, φ y * L y ∂null) ≤ ∫ y, ψ y * L y ∂null := by
  have point (y : Y) : φ y * L y - cut * φ y ≤ ψ y * L y - cut * ψ y := by
    rw [threshold]
    split_ifs with h
    · nlinarith only [mul_nonneg (sub_nonneg.mpr (range y).2) (sub_nonneg.mpr h.le)]
    · nlinarith only [mul_nonneg (range y).1 (sub_nonneg.mpr (le_of_not_gt h))]
  have m := integral_mono (hφL.sub (hφ.const_mul cut)) (hψL.sub (hψ.const_mul cut)) point
  simp only [Pi.sub_apply] at m
  rw [integral_sub hφL (hφ.const_mul cut), integral_sub hψL (hψ.const_mul cut),
      integral_const_mul, integral_const_mul] at m
  linarith only [m, mul_le_mul_of_nonneg_left size hc]

/-- Equal nonsingular covariance after whitening: let x be the whitened
observation minus null mean and δ the whitened displacement. Common Gaussian
normalizing constants cancel, leaving only this scalar log likelihood ratio. -/
theorem gaussianLogRatio {n : ℕ} (x δ : Fin n → ℝ) :
    -(∑ i, (x i - δ i)^2)/2 + (∑ i, (x i)^2)/2 =
      (∑ i, x i * δ i) - (∑ i, (δ i)^2)/2 := by
  have squares : (∑ i, (x i - δ i)^2) =
      (∑ i, (x i)^2) - 2*(∑ i, x i*δ i) + (∑ i, (δ i)^2) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [squares]
  ring

omit [MeasurableSpace Y] in
private theorem weightedIndicator (E : Set Y) (L : Y → ℝ) :
    (fun y => E.indicator (1 : Y → ℝ) y * L y) = E.indicator L := by
  classical
  funext y
  by_cases h : y ∈ E <;> simp [h]

/-- At positive Mahalanobis distance the Gaussian likelihood ratio is increasing
in the standardized projection, exp(d S - d²/2). The projection represents
the entire likelihood ratio, so tests may still use all observed coordinates.
The two tail probabilities and density relation are explicit bridge premises. -/
theorem gaussianScorePower (P Q : Measure Y) [IsProbabilityMeasure P]
    (S : Y → ℝ) (hm : Measurable S) {d threshold α β : ℝ} (hd : 0 < d)
    (hL : Integrable (fun y => Real.exp (d * S y - d^2/2)) P)
    (density : ∀ E, MeasurableSet E → Q.real E = ∫ y in E, Real.exp (d*S y - d^2/2) ∂P)
    (nullTail : P.real {y | threshold < S y} = α)
    (altTail : Q.real {y | threshold < S y} = β) :
    ∀ E, MeasurableSet E → P.real E ≤ α → Q.real E ≤ β := by
  classical
  let L : Y → ℝ := fun y => Real.exp (d * S y - d^2/2)
  let A := {y | threshold < S y}
  have ma : MeasurableSet A := measurableSet_lt measurable_const hm
  intro E me size
  have cmp (y : Y) : A.indicator (1 : Y → ℝ) y =
      if Real.exp (d*threshold - d^2/2) < L y then 1 else 0 := by
    have test : Real.exp (d*threshold - d^2/2) < L y ↔ threshold < S y := by
      simp only [L, Real.exp_lt_exp, sub_lt_sub_iff_right, mul_lt_mul_iff_right₀ hd]
    by_cases h : threshold < S y <;> simp [A, test, h]
  have range (y : Y) : 0 ≤ E.indicator (1 : Y → ℝ) y ∧ E.indicator (1 : Y → ℝ) y ≤ 1 := by
    by_cases h : y ∈ E <;> simp [h]
  have one : Integrable (1 : Y → ℝ) P := integrable_const 1
  have sized : (∫ y, E.indicator (1 : Y → ℝ) y ∂P) ≤ ∫ y, A.indicator (1 : Y → ℝ) y ∂P := by
    simpa only [integral_indicator_one me, integral_indicator_one ma, ← nullTail] using
      (show P.real E ≤ P.real A from size.trans_eq nullTail.symm)
  have bound := likelihoodRatioDominates P L _ _ _ (Real.exp_pos _).le range cmp
    (one.indicator me) (one.indicator ma)
    (by rw [weightedIndicator]; exact hL.indicator me)
    (by rw [weightedIndicator]; exact hL.indicator ma) sized
  simp only [weightedIndicator, integral_indicator me, integral_indicator ma] at bound
  rw [← altTail, density E me, density A ma]
  exact bound

def covers (lo hi : Y → ℝ) (t : ℝ) : Set Y := {y | lo y ≤ t ∧ t ≤ hi y}

private theorem measurableCovers {lo hi : Y → ℝ} (hl : Measurable lo) (hh : Measurable hi)
    (t : ℝ) : MeasurableSet (covers lo hi t) :=
  (measurableSet_le hl measurable_const).inter (measurableSet_le measurable_const hh)

/-- If both parameter points have their stated fixed-parameter coverage and
the most powerful test of P₁ against P₀ at size α₁ has power ≤ β, an interval
at P₀ must span the target separation with at least the displayed probability.
The identical conclusion under P₁ follows by swapping points and size bounds. -/
theorem widthFloor (P₀ P₁ : Measure Y) [IsProbabilityMeasure P₀] [IsProbabilityMeasure P₁]
    (lo hi : Y → ℝ) (hl : Measurable lo) (hh : Measurable hi)
    (a b α₀ α₁ β : ℝ) (ca : 1-α₀ ≤ P₀.real (covers lo hi a))
    (cb : 1-α₁ ≤ P₁.real (covers lo hi b))
    (power : ∀ E, MeasurableSet E → P₁.real E ≤ α₁ → P₀.real E ≤ β) :
    1-α₀-β ≤ P₀.real {y | |a-b| ≤ hi y-lo y} := by
  let A := covers lo hi a
  let B := covers lo hi b
  have ma : MeasurableSet A := measurableCovers hl hh a
  have mb : MeasurableSet B := measurableCovers hl hh b
  have ca' : P₀.real Aᶜ ≤ α₀ := by
    rw [measureReal_compl ma]
    simpa [A] using (show 1-P₀.real (covers lo hi a) ≤ α₀ by linarith)
  have cb' : P₁.real Bᶜ ≤ α₁ := by
    rw [measureReal_compl mb]
    simpa [B] using (show 1-P₁.real (covers lo hi b) ≤ α₁ by linarith)
  have union := (measureReal_union_le (μ := P₀) Aᶜ Bᶜ).trans
    (add_le_add ca' (power _ mb.compl cb'))
  rw [← Set.compl_inter, measureReal_compl (ma.inter mb)] at union
  have sub : A ∩ B ⊆ {y | |a-b| ≤ hi y-lo y} := by
    intro y hy
    obtain ⟨⟨hal, hau⟩, hbl, hbu⟩ := hy
    change |a-b| ≤ hi y - lo y
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have mono := measureReal_mono (μ := P₀) sub
  simp at union
  linarith only [union, mono]

/-- A direct application of the score result to interval width. Here the null
for the test is P₁ and the alternative is P₀. In the equal-covariance Gaussian
model S under P₁ is standard normal and S under P₀ is normal with mean d and
unit variance, hence the two tails are α₁ and Φ(Φ⁻¹(α₁)+d). Swapping worlds
gives the reverse bound. No claim about fixed-parameter coverage is inferred
from population SBC. -/
theorem gaussianWidthFloor (P₀ P₁ : Measure Y)
    [IsProbabilityMeasure P₀] [IsProbabilityMeasure P₁]
    (lo hi S : Y → ℝ) (hl : Measurable lo) (hh : Measurable hi) (hm : Measurable S)
    {d threshold a b α₀ α₁ β : ℝ} (hd : 0 < d)
    (hL : Integrable (fun y => Real.exp (d * S y - d^2/2)) P₁)
    (density : ∀ E, MeasurableSet E → P₀.real E = ∫ y in E, Real.exp (d*S y - d^2/2) ∂P₁)
    (nullTail : P₁.real {y | threshold < S y} = α₁)
    (altTail : P₀.real {y | threshold < S y} = β)
    (ca : 1-α₀ ≤ P₀.real (covers lo hi a))
    (cb : 1-α₁ ≤ P₁.real (covers lo hi b)) :
    1-α₀-β ≤ P₀.real {y | |a-b| ≤ hi y-lo y} :=
  widthFloor P₀ P₁ lo hi hl hh a b α₀ α₁ β ca cb
    (gaussianScorePower P₁ P₀ S hm hd hL density nullTail altTail)

/-- Population calibration for a continuous or discrete target. The law of
(Y, target) must disintegrate as the marginal law of Y times the reported exact
conditional law. A measurable, data-dependent interval is a joint event C.
Lower bounds on its posterior mass almost surely imply prior-predictive (or
local-posterior predictive) coverage. Finite weighted IS accuracy and the
effect of a validity gate are separate hypotheses in any application. -/
theorem posteriorPopulationCoverage {Θ : Type*} [MeasurableSpace Θ]
    (marginal : Measure Y) [IsProbabilityMeasure marginal] (joint : Measure (Y × Θ))
    (posterior : Y → Measure Θ)
    (disintegration : ∀ E, MeasurableSet E →
        joint E = ∫⁻ y, posterior y (Prod.mk y ⁻¹' E) ∂marginal)
    (C : Set (Y × Θ)) (hc : MeasurableSet C) (γ : ENNReal)
    (credible : ∀ᵐ y ∂marginal, γ ≤ posterior y (Prod.mk y ⁻¹' C)) : γ ≤ joint C := by
  rw [disintegration C hc]
  simpa using lintegral_mono_ae credible

/-- If a group has population mass π, joint average coverage only bounds its
conditional error by α/π. For a point of zero mass the argument gives no bound. -/
theorem subgroupError {π missIn missOut α : ℝ} (hp : 0 < π) (hp1 : π ≤ 1)
    (other : 0 ≤ missOut) (average : π*missIn + (1-π)*missOut ≤ α) : missIn ≤ α/π := by
  apply (le_div_iff₀ hp).mpr
  linarith only [average, mul_nonneg (sub_nonneg.mpr hp1) other]

end CVTL.Identifiability.IntervalPower
