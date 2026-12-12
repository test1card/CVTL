import WindowTiming
import NetRemovalFeatures
import ReferenceWindow

namespace CVTL.Identifiability.WindowTiming
open Set MeasureTheory NetRemovalMass
noncomputable section

/-- The measured net balance uses [a,b]. The anchor is integrated over
the requested target [c,d], represented by its normalized dwell measure μ.
The caller identifies the target temperature and dwell measure with that window. -/
theorem timedReference {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (E : ℝ → ℝ) {a b c d lo hi m mHat M x xHat ex K KHat dK dm : ℝ}
    (ab : a < b) (cd : c < d)
    (left : RateBand E (Icc a b) lo hi) (right : RateBand E (Icc c d) lo hi)
    (balance : netForMass K m x = (E b-E a)/(b-a))
    (mass : |mHat-m| ≤ dm) (cap : |m| ≤ M) (rise : |x-xHat| ≤ ex) (known : |KHat-K| ≤ dK)
    (f : ℝ → ℝ) (T radius : Ω → ℝ) {s l u L : ℝ}
    (anchor : f s ∈ Icc l u) (hL : 0 ≤ L)
    (ib : Integrable (fun ω => f (T ω)) μ) (ir : Integrable radius μ)
    (lip : ∀ᵐ ω ∂μ, |f (T ω)-f s| ≤ L*|T ω-s|)
    (distance : ∀ᵐ ω ∂μ, |T ω-s| ≤ radius ω) :
    let nHat := netForMass KHat mHat xHat
    let allowance := dK+dm*|xHat|+M*ex +
      (hi-lo)*(1-max 0 (min b d-max a c)/max (b-a) (d-c))
    (E d-E c)/(d-c) + (∫ ω, f (T ω) ∂μ) ∈
      Icc (nHat-allowance+l-L*(∫ ω, radius ω ∂μ))
          (nHat+allowance+u+L*(∫ ω, radius ω ∂μ)) := by
  dsimp only
  have hn := NetRemovalFeatures.estimatorNet mass cap rise known
  rw [balance] at hn
  have ht := timing E ab cd left right
  have bound := (abs_sub_le (netForMass KHat mHat xHat) ((E b-E a)/(b-a))
    ((E d-E c)/(d-c))).trans (add_le_add hn ht)
  apply ReferenceWindow.windowFromAnchor μ f T radius _ anchor hL ib ir lip distance
  exact ⟨by linarith [(abs_le.mp bound).2],by linarith [(abs_le.mp bound).1]⟩

end
end CVTL.Identifiability.WindowTiming
