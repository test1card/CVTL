import CapacityEnvelope
import OffsetCellExtrema
import Mathlib.Analysis.Calculus.Deriv.Shift

/-! Signed accumulation for a group of distinct nodes whose endpoints all
translate by one additive offset. The lower and upper envelopes may use different
partitions and different capacity primitives. The rational checker supplies the
partition coverage, affine coefficients and candidate evaluations from the
calibration files. The theorems below take those facts as hypotheses. -/

namespace CVTL.Holdout.JointOffsetStorage

open Set CVTL.Identifiability CVTL.Holdout.OffsetCellExtrema
noncomputable section

/-- Signed storage between two co-moving temperatures. -/
def gain (H : ℝ → ℝ) (a b δ : ℝ) : ℝ := H (b + δ) - H (a + δ)

/-- The derivative of the sum of signed corner energies is the sum of the
    signed capacity differences, all evaluated at the same offset. -/
theorem sumGainDerivative {ι : Type*} (nodes : Finset ι) (H C : ι → ℝ → ℝ)
    (a b : ι → ℝ) (δ : ℝ)
    (diff : ∀ i ∈ nodes, HasDerivAt (H i) (C i (a i+δ)) (a i+δ) ∧
      HasDerivAt (H i) (C i (b i+δ)) (b i+δ)) :
    HasDerivAt (fun t => ∑ i ∈ nodes, gain (H i) (a i) (b i) t)
      (∑ i ∈ nodes, gain (C i) (a i) (b i) δ) δ :=
  HasDerivAt.fun_sum fun i hi =>
    ((diff i hi).2.comp_const_add (b i) δ).sub ((diff i hi).1.comp_const_add (a i) δ)

/-- On an offset cell, each moving endpoint stays on one affine branch of
    its node's capacity curve. Distinct branches may have different slopes. -/
theorem affineCapacitySum {ι : Type*} (nodes : Finset ι) (C : ι → ℝ → ℝ)
    (a b ma mb qa qb : ι → ℝ) (δ : ℝ)
    (branches : ∀ i ∈ nodes,
      C i (a i+δ) = ma i*(a i+δ)+qa i ∧ C i (b i+δ) = mb i*(b i+δ)+qb i) :
    ∑ i ∈ nodes, gain (C i) (a i) (b i) δ =
      (∑ i ∈ nodes, (mb i-ma i))*δ + ∑ i ∈ nodes, (mb i*b i+qb i-(ma i*a i+qa i)) := by
  rw [Finset.sum_mul, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  rw [gain, (branches i hi).1, (branches i hi).2]
  ring

/-- For the lower and upper cell containing the true shared offset, bounds
    checked on the finite candidates enclose the total physical energy.
    Intersect with the ordinary subtotal for these same nodes. Local corner
    validity, including the orientation of a cooling interval, is a premise. -/
theorem sharedSubtotal {ι : Type*} (nodes : Finset ι) (energy lo hi : ι → ℝ)
    (lower upper : ι → ℝ → ℝ) {δ a b x y p q r s jointLo jointHi : ℝ}
    (legacy : ∀ i ∈ nodes, energy i ∈ Icc (lo i) (hi i))
    (corners : ∀ i ∈ nodes, energy i ∈ Icc (lower i δ) (upper i δ))
    (offsetLo : δ ∈ Icc a b) (offsetHi : δ ∈ Icc x y)
    (contLo : ContinuousOn (fun t => ∑ i ∈ nodes, lower i t) (Icc a b))
    (contHi : ContinuousOn (fun t => ∑ i ∈ nodes, upper i t) (Icc x y))
    (diffLo : ∀ t ∈ Ioo a b, HasDerivAt (fun t => ∑ i ∈ nodes, lower i t) (p*t+q) t)
    (diffHi : ∀ t ∈ Ioo x y, HasDerivAt (fun t => ∑ i ∈ nodes, upper i t) (r*t+s) t)
    (checkedLo : ∀ t ∈ candidates a b p q, jointLo ≤ ∑ i ∈ nodes, lower i t)
    (checkedHi : ∀ t ∈ candidates x y r s, (∑ i ∈ nodes, upper i t) ≤ jointHi) :
    ∑ i ∈ nodes, energy i ∈ Icc (max (∑ i ∈ nodes, lo i) jointLo)
      (min (∑ i ∈ nodes, hi i) jointHi) := by
  obtain ⟨c, hc, _, _, low⟩ := cellExtrema (offsetLo.1.trans offsetLo.2) contLo diffLo
  obtain ⟨_, _, d, hd, high⟩ := cellExtrema (offsetHi.1.trans offsetHi.2) contHi diffHi
  have atOffset := SignedStorage.sumStorage nodes energy (fun i => lower i δ) (fun i => upper i δ) corners
  exact CapacityEnvelope.storageIntersection (SignedStorage.sumStorage nodes energy lo hi legacy)
    ⟨(checkedLo c hc).trans ((low δ offsetLo).1.trans atOffset.1),
      atOffset.2.trans ((high δ offsetHi).2.trans (checkedHi d hd))⟩

/-- For C(T)=T, the two 1 K changes have total 3 J at every shared offset.
    Allowing separate offsets in [-1,1] gives exactly [1,5] J. -/
theorem cancellationWitness (δ v : ℝ) :
    let H := fun t : ℝ => t^2/2
    gain H 8 9 δ + gain H 6 5 δ = 3 ∧
    ((∃ u ∈ Icc (-1 : ℝ) 1, ∃ w ∈ Icc (-1 : ℝ) 1, gain H 8 9 u + gain H 6 5 w = v) ↔
      v ∈ Icc 1 5) := by
  let H := fun t : ℝ => t^2/2
  have total (u w : ℝ) : gain H 8 9 u + gain H 6 5 w = 3 + u - w := by unfold gain H; ring
  refine ⟨(total δ δ).trans (by ring), ?_⟩
  constructor
  · rintro ⟨u, ⟨ulo, uhi⟩, w, ⟨wlo, whi⟩, eq⟩
    change gain H 8 9 u + gain H 6 5 w = v at eq
    rw [total] at eq
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨vl, vh⟩
    refine ⟨(v-3)/2, ⟨by linarith, by linarith⟩, (3-v)/2, ⟨by linarith, by linarith⟩, ?_⟩
    exact (total _ _).trans (by ring)

end
end CVTL.Holdout.JointOffsetStorage
