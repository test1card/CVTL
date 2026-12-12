import BenchAEndpoint

/-! Analytic quantities compared with the archived CPU windows. The solutions
use the very same clipped profile and parameters as the differential-equation
proof. The generated numerical claims use exact dyadic archive values. -/

namespace CVTL.BenchAArchive

open Set MeasureTheory CVTL.BenchAWindow CVTL.BenchAEndpoint

noncomputable def temperatureAt (time : ℝ) (start : 0 ≤ time) : ℝ :=
  (evaluate 15 10 conductance background 22 (prefixAt time start)).finalTemperature

noncomputable def heaterEnergy (a b : ℝ) : ℝ := 2 * max 0 (min b 29 - max a 11)

noncomputable def enthalpyChange (ta tb : ℝ) : ℝ := 10 * (tb - ta)

noncomputable def contactEnergy (a b ta tb : ℝ) : ℝ :=
  heaterEnergy a b + background * (b - a) - enthalpyChange ta tb

theorem exactWindow {f : ℝ → ℝ} (initial : f 0 = 22)
    (profile : Follows 15 10 conductance background f 0 benchProfile)
    {a b : ℝ} (start : 0 ≤ a) (ordered : a ≤ b) (stop : b ≤ 48) :
    temperatureAt a start = f a ∧
      temperatureAt b (start.trans ordered) = f b ∧
      contactEnergy a b (temperatureAt a start) (temperatureAt b (start.trans ordered)) =
        ∫ t in a..b, conductance * (f t - 15) := by
  have hg : 0 < conductance := by norm_num [conductance]
  have ta : temperatureAt a start = f a := by
    rw [temperatureAt, ← initial]
    exact benchA_temperatureAt hg profile start (ordered.trans stop)
  have tb : temperatureAt b (start.trans ordered) = f b := by
    rw [temperatureAt, ← initial]
    exact benchA_temperatureAt hg profile (start.trans ordered) stop
  have balance := benchA_anyWindow hg f profile start ordered stop
  exact ⟨ta, tb, by rw [ta, tb]; unfold contactEnergy heaterEnergy enthalpyChange; linarith⟩

end CVTL.BenchAArchive
