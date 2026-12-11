import VisitedTemperature
import PathFeasible

namespace CVTL.Holdout.PathFeasible
open Set ThermometerSupport
open scoped NNReal

/-- Supply the exact clamped-anchor extrema to the corridor test independently
of whether the universally visited interval is empty. -/
theorem windowCorridor {ι : Type*} (rows : Finset ι) (present : rows.Nonempty)
    (s lo hi : ι → ℝ) (r : ℝ≥0) (consistent : Compatible rows s lo hi r)
    {a b : ℝ} (ab : a ≤ b) (A B width : ℝ) (nonneg : 0 ≤ width) :
    let d := fun i => dist (projIcc a b ab (s i) : ℝ) (s i)
    let upperMin := rows.inf' present (fun i => hi i+r*d i)
    let lowerMax := rows.sup' present (fun i => lo i-r*d i)
    (∃ (T : ℝ → ℝ) (c : ℝ), Fits rows s lo hi r T ∧ A ≤ c ∧ c+width ≤ B ∧
       ∀ t ∈ Icc a b, T t ∈ Icc c (c+width)) ↔ max A (lowerMax-width) ≤ min (B-width) upperMin := by
  obtain ⟨hu,hl,ua,lb⟩ := clampedExtrema rows present s lo hi r ab
  exact corridor rows present s lo hi r consistent _ A B width _ _ nonneg hu hl ua lb

end CVTL.Holdout.PathFeasible
