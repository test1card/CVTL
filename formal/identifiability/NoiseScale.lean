import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Real.Sqrt

/-!
Scalar algebra of the fitted ln_eta in cvtl_v2.sciml.model. The bound applies
to a population marginal variance of a retained channel, before conditioning on
other observations. The two baseline standard deviations and the floor are fixed.
The floor width is any fixed positive real (0.05 in production).
-/

namespace CVTL.NoiseScale

noncomputable def clippedLog (u : ℝ) : ℝ := min 5 (max (-5) u)

noncomputable def softFloor (floor width x : ℝ) : ℝ :=
  floor + width * Real.log (1 + Real.exp ((x - floor) / width))

/-- The inferred-noise branch. With fitting disabled the implementation fixes eta=1. -/
noncomputable def effectiveEta (floor width u : ℝ) : ℝ :=
  let raw := Real.exp (clippedLog u)
  if 0 < floor then softFloor floor width raw else raw

theorem admissible_iff (u : ℝ) : |u| < 5 ↔ u ∈ Set.Ioo (-5 : ℝ) 5 := abs_lt

theorem clip_on_domain {u : ℝ} (hu : |u| < 5) : clippedLog u = u := by
  obtain ⟨hl, hh⟩ := abs_lt.mp hu
  simp [clippedLog, max_eq_right hl.le, min_eq_right hh.le]

theorem softFloor_strictMono (floor : ℝ) {width : ℝ} (hw : 0 < width) :
    StrictMono (softFloor floor width) := by
  intro x y hxy
  have inside := Real.exp_strictMono (div_lt_div_of_pos_right (sub_lt_sub_right hxy floor) hw)
  have both := Real.log_lt_log (by positivity : 0 < 1 + Real.exp ((x - floor) / width))
    (add_lt_add_right inside 1)
  exact add_lt_add_right (mul_lt_mul_of_pos_left both hw) floor

theorem eta_positive (floor u : ℝ) {width : ℝ} (hw : 0 < width) :
    0 < effectiveEta floor width u := by
  unfold effectiveEta
  split
  · unfold softFloor
    have := Real.log_pos (by linarith [Real.exp_pos ((Real.exp (clippedLog u) - floor) / width)] :
      1 < 1 + Real.exp ((Real.exp (clippedLog u) - floor) / width))
    positivity
  · exact Real.exp_pos _

theorem eta_strictMonoOn (floor : ℝ) {width : ℝ} (hw : 0 < width) :
    StrictMonoOn (effectiveEta floor width) (Set.Ioo (-5 : ℝ) 5) := by
  intro x hx y hy hxy
  simp only [effectiveEta, clip_on_domain ((admissible_iff x).mpr hx),
    clip_on_domain ((admissible_iff y).mpr hy)]
  split
  · exact softFloor_strictMono floor hw (Real.exp_strictMono hxy)
  · exact Real.exp_strictMono hxy

/-- A stationary OU prior of variance c² retains c² across a time gap when the
independent innovation has variance (1−phi²)c². This is the generative marginal. -/
theorem stationaryOUstep (c phi : ℝ) : phi ^ 2 * c ^ 2 + (1 - phi ^ 2) * c ^ 2 = c^2 := by ring

/-- For one sensor the equicorrelation matrix has diagonal one. Independent
white and stationary OU contributions therefore yield this marginal variance. -/
theorem sensorVariance (white corr eta rho : ℝ) :
    (white * eta) ^ 2 * ((1 - rho) * 1 + rho * 1) + (corr * eta) ^ 2 * ((1 - rho) * 1 + rho * 1) =
      eta ^ 2 * (white ^ 2 + corr ^ 2) := by ring

theorem baseVariance_pos {white corr : ℝ} (present : 0 < white + corr) :
    0 < white ^ 2 + corr ^ 2 := by
  nlinarith [sq_pos_of_pos present, sq_nonneg (white - corr)]

/-- Constructive recovery for any known, positive unscaled marginal variance. -/
theorem recover_eta {variance base eta : ℝ} (basePositive : 0 < base) (scaleNonneg : 0 ≤ eta)
    (moment : variance = eta ^ 2 * base) : Real.sqrt (variance / base) = eta := by
  rw [moment, mul_div_cancel_right₀ _ basePositive.ne', Real.sqrt_sq scaleNonneg]

/-- Equality of one retained population variance identifies the raw ln_eta when
the effective floor and the unscaled variance are shared and fixed. -/
theorem identify_logEta {floor width base u v variance : ℝ} (hw : 0 < width)
    (basePositive : 0 < base) (hu : |u| < 5) (hv : |v| < 5)
    (left : variance = (effectiveEta floor width u) ^ 2 * base)
    (right : variance = (effectiveEta floor width v) ^ 2 * base) : u = v := by
  have e1 := recover_eta basePositive (eta_positive floor u hw).le left
  have e2 := recover_eta basePositive (eta_positive floor v hw).le right
  exact (eta_strictMonoOn floor hw).injOn ((admissible_iff u).mp hu) ((admissible_iff v).mp hv)
    (e1.symm.trans e2)

end CVTL.NoiseScale
