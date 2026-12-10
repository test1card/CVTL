import ReferenceAnchors
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability

/-! Temperature uncertainty on calibration anchors and normalized dwell-time
averaging of reference-relative backgrounds. Units: kelvins, watts, watts/K. -/
namespace CVTL.Identifiability.ReferenceWindow
noncomputable section
open Set MeasureTheory

/-- Sharp maximum separation of two uncertain coordinates in known intervals;
the actual anchor temperature s may be candidate-dependent. -/
theorem bandDistance {t s tl tu al au : ℝ} (ht : t ∈ Icc tl tu) (hs : s ∈ Icc al au) :
    |t-s| ≤ max (tu-al) (au-tl) := by
  apply abs_le.mpr
  constructor
  · linarith only [ht.1,hs.2,le_max_right (tu-al) (au-tl)]
  · linarith only [ht.2,hs.1,le_max_left (tu-al) (au-tl)]

/-- Uncertain temperature trace t and anchor s about their nominal positions. -/
theorem nominalDistance {t s tHat aHat eT eA : ℝ} (trace : |t-tHat| ≤ eT) (anchor : |s-aHat| ≤ eA) :
    |t-s| ≤ eT+|tHat-aHat|+eA := by
  rw [show t-s=((t-tHat)+(tHat-aHat))-(s-aHat) by ring]
  exact (abs_sub ..).trans (add_le_add ((abs_add_le ..).trans (add_le_add trace le_rfl)) anchor)

/-- Apply per candidate with its own true anchor and rate. At an exact nominal
anchor T̂, a measured watt interval at the uncertain true temperature is padded
by L eA on each side and can then enter ReferenceAnchors.targetInterval. -/
theorem transportAnchor (f : ℝ → ℝ) {t s l u L r : ℝ}
    (sample : f s ∈ Icc l u) (lip : |f t-f s| ≤ L*|t-s|) (hL : 0 ≤ L) (dist : |t-s| ≤ r) :
    f t ∈ Icc (l-L*r) (u+L*r) := by
  have bounds := abs_le.mp (lip.trans (mul_le_mul_of_nonneg_left dist hL))
  exact ⟨by linarith only [bounds.1,sample.1],by linarith only [bounds.2,sample.2]⟩

/-- Nominal grid temperatures a,b can be used after transporting both uncertain
calibration readings to that grid. The true calibration temperatures s₀,s₁
need not even be ordered; the supplied Lipschitz bounds must cover them. -/
theorem resolvedCones (f : ℝ → ℝ) {a b t s₀ s₁ L e₀ e₁ l₀ u₀ l₁ u₁ n nLo nHi : ℝ}
    (ht : t ∈ Icc a b) (net : n ∈ Icc nLo nHi) (hL : 0 ≤ L)
    (rate : ∀ x ∈ Icc a b, ∀ y ∈ Icc a b, |f x-f y| ≤ L*|x-y|)
    (start : f s₀ ∈ Icc l₀ u₀) (finish : f s₁ ∈ Icc l₁ u₁)
    (loc₀ : |a-s₀| ≤ e₀) (loc₁ : |b-s₁| ≤ e₁)
    (cal₀ : |f a-f s₀| ≤ L*|a-s₀|) (cal₁ : |f b-f s₁| ≤ L*|b-s₁|) :
    n+f t ∈ Icc (nLo+ReferenceAnchors.coneLo a b t L (l₀-L*e₀) (l₁-L*e₁))
                 (nHi+ReferenceAnchors.coneHi a b t L (u₀+L*e₀) (u₁+L*e₁)) :=
  ReferenceAnchors.targetInterval f ht net rate (transportAnchor f start cal₀ hL loc₀)
    (transportAnchor f finish cal₁ hL loc₁)

/-- Integrate a simultaneous pointwise cone envelope before adding an
independently established window-net band. The weight is normalized dwell time. -/
theorem averageEnvelope {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (background lo hi : Ω → ℝ) {n nLo nHi : ℝ} (net : n ∈ Icc nLo nHi)
    (ib : Integrable background μ) (il : Integrable lo μ) (iu : Integrable hi μ)
    (band : ∀ᵐ ω ∂μ, background ω ∈ Icc (lo ω) (hi ω)) :
    n+(∫ ω, background ω ∂μ) ∈ Icc (nLo+∫ ω, lo ω ∂μ) (nHi+∫ ω, hi ω ∂μ) :=
  ⟨add_le_add net.1 (integral_mono_ae il ib (band.mono (fun _ hw => hw.1))),
   add_le_add net.2 (integral_mono_ae ib iu (band.mono (fun _ hw => hw.2)))⟩

/-- An uncertain single anchor bounds the *mean background* in watts, with a
mean absolute temperature-distance allowance. Multiple anchors can instead
supply pointwise intersections to averageEnvelope. -/
theorem windowFromAnchor {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : ℝ → ℝ) (T radius : Ω → ℝ) {s l u L n nLo nHi : ℝ}
    (net : n ∈ Icc nLo nHi) (anchor : f s ∈ Icc l u) (hL : 0 ≤ L)
    (ib : Integrable (fun ω => f (T ω)) μ) (ir : Integrable radius μ)
    (lip : ∀ᵐ ω ∂μ, |f (T ω)-f s| ≤ L*|T ω-s|)
    (distance : ∀ᵐ ω ∂μ, |T ω-s| ≤ radius ω) :
    n+(∫ ω, f (T ω) ∂μ) ∈ Icc (nLo+l-L*(∫ ω, radius ω ∂μ)) (nHi+u+L*(∫ ω, radius ω ∂μ)) := by
  have limits := averageEnvelope μ (fun ω => f (T ω)) (fun ω => l-L*radius ω)
    (fun ω => u+L*radius ω) net ib ((integrable_const l).sub (ir.const_mul L))
    ((integrable_const u).add (ir.const_mul L)) ((lip.and distance).mono
      (fun _ h => transportAnchor f anchor h.1 hL h.2))
  simp only [integral_sub (integrable_const l) (ir.const_mul L),
    integral_add (integrable_const u) (ir.const_mul L),integral_const_mul,integral_const,
    probReal_univ,one_smul] at limits
  rcases limits with ⟨lower,upper⟩
  exact ⟨by linarith only [lower],by linarith only [upper]⟩

/-- Candidate-specific temperature trajectories, true anchor temperatures and
even normalized dwell laws can be bounded separately. r₁ and r₂ are the two
already integrated padding terms Lᵢ Eᵢ[radius], in watts. -/
theorem windowDiameter {b₁ b₂ l u r₁ r₂ n₁ n₂ dN : ℝ}
    (net : |n₁-n₂| ≤ dN) (a : b₁ ∈ Icc (l-r₁) (u+r₁)) (b : b₂ ∈ Icc (l-r₂) (u+r₂)) :
    |(n₁+b₁)-(n₂+b₂)| ≤ dN+(u-l)+r₁+r₂ := by
  have db : |b₁-b₂| ≤ (u-l)+r₁+r₂ := abs_le.mpr
    ⟨by linarith only [a.1,b.2],by linarith only [a.2,b.1]⟩
  rw [show (n₁+b₁)-(n₂+b₂)=(n₁-n₂)+(b₁-b₂) by ring]
  exact ((abs_add_le ..).trans (add_le_add net db)).trans (le_of_eq (by ring))

/-- Replacing the average of a nonlinear background by its value at a single
temperature costs at most L times the *mean absolute* distance to that
temperature, including when center is the true time-mean temperature. -/
theorem averagingCost {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : ℝ → ℝ) (T : Ω → ℝ) {center L : ℝ} (hL : 0 ≤ L)
    (ib : Integrable (fun ω => f (T ω)) μ) (ir : Integrable (fun ω => |T ω-center|) μ)
    (lip : ∀ᵐ ω ∂μ, |f (T ω)-f center| ≤ L*|T ω-center|) :
    |(∫ ω, f (T ω) ∂μ)-f center| ≤ L*(∫ ω, |T ω-center| ∂μ) := by
  obtain ⟨hl,hu⟩ := windowFromAnchor μ f T (fun ω => |T ω-center|)
    (n := 0) (nLo := 0) (nHi := 0) ⟨le_rfl,le_rfl⟩ ⟨le_rfl,le_rfl⟩ hL ib ir lip
    (Filter.Eventually.of_forall (fun _ => le_rfl))
  exact abs_le.mpr ⟨by linarith only [hl],by linarith only [hu]⟩

/-- Ordinary Lipschitz backgrounds can have nonzero averaging error even
with exact mean temperature. The two dwell points have equal weight. -/
theorem twoPointAveraging {center a : ℝ} (ha : 0 < a) :
    let b := fun t : ℝ => |t-center|
    (b (center-a)+b (center+a))/2-b ((center-a+(center+a))/2)=a := by
  dsimp only
  rw [show center-a-center = -a by ring, show center+a-center = a by ring,
    show (center-a+(center+a))/2-center=0 by ring,abs_neg,abs_of_pos ha,abs_zero]
  ring

end
end CVTL.Identifiability.ReferenceWindow
