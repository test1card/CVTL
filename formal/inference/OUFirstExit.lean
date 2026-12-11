import Mathlib.Topology.UnitInterval
import Mathlib.Topology.Connected.Clopen
import Mathlib.Tactic.Linarith

namespace CVTL

/-- A conditional error estimate strictly smaller than both trial-to-face
distances keeps a continuous path of stage enthalpies in its material box. -/
theorem stage_enthalpy_continuation {ι : Type*} [Finite ι]
    (x : ι → unitInterval → ℝ) (trial lo hi err : ι → ℝ)
    (hc : ∀ i, Continuous (x i)) (hstart : ∀ i, x i 0 = trial i)
    (herr : ∀ i, 0 ≤ err i)
    (hlo : ∀ i, lo i < trial i - err i)
    (hhi : ∀ i, trial i + err i < hi i)
    (hbound : ∀ s, (∀ i, x i s ∈ Set.Icc (lo i) (hi i)) →
      ∀ i, |x i s - trial i| ≤ err i) :
    ∀ s i, x i s ∈ Set.Ioo (lo i) (hi i) := by
  let C := ⋂ i, (x i) ⁻¹' Set.Icc (lo i) (hi i)
  let U := ⋂ i, (x i) ⁻¹' Set.Ioo (lo i) (hi i)
  have heq : C = U := by
    ext s
    simp only [C, U, Set.mem_iInter, Set.mem_preimage]
    constructor
    · intro hs i
      obtain ⟨hl, hu⟩ := abs_le.mp (hbound s hs i)
      exact ⟨by linarith [hlo i], by linarith [hhi i]⟩
    · intro hs i
      exact ⟨(hs i).1.le, (hs i).2.le⟩
  have hcC : IsClosed C := isClosed_iInter fun i => isClosed_Icc.preimage (hc i)
  have hoU : IsOpen U := isOpen_iInter_of_finite fun i => isOpen_Ioo.preimage (hc i)
  have hzero : (0 : unitInterval) ∈ C := by
    apply Set.mem_iInter.mpr
    intro i
    change lo i ≤ x i 0 ∧ x i 0 ≤ hi i
    rw [hstart]
    exact ⟨by linarith [herr i, hlo i], by linarith [herr i, hhi i]⟩
  have hall := IsClopen.eq_univ ⟨hcC, heq ▸ hoU⟩ ⟨0, hzero⟩
  intro s i
  have hs : s ∈ U := by rw [← heq, hall]; trivial
  exact Set.mem_iInter.mp hs i

end CVTL
