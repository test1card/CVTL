import ContactCalibration
import ReferenceMidpoint

namespace CVTL.Identifiability.HeaterEnergy
open Set MeasureTheory
open scoped NNReal

/-- The drop and current may both cross zero. The amplitude caps and rates
only cover the times in the cell. -/
theorem powerRate {U I : ℝ → ℝ} {S : Set ℝ} {rU rI MU MI : ℝ≥0}
    (voltageRate : LipschitzOnWith rU U S) (currentRate : LipschitzOnWith rI I S)
    (voltageCap : ∀ t ∈ S, |U t| ≤ MU) (currentCap : ∀ t ∈ S, |I t| ≤ MI) :
    LipschitzOnWith (rU*MI+rI*MU) (fun t => U t*I t) S := by
  apply LipschitzOnWith.of_dist_le_mul
  intro x hx y hy
  have du := voltageRate.dist_le_mul x hx y hy
  have di := currentRate.dist_le_mul x hx y hy
  simp only [Real.dist_eq] at du di
  have product := ContactCalibration.product_error (voltageCap x hx) (currentCap y hy) du di
  simp only [Real.dist_eq, NNReal.coe_add, NNReal.coe_mul]
  exact product.trans_eq (by ring)

/-- Multiply an interval by a fixed scalar, including a reversed channel orientation. -/
theorem scaleBand {x l u : ℝ} (hx : x ∈ Icc l u) (k : ℝ) :
    k*x ∈ Icc (min (k*l) (k*u)) (max (k*l) (k*u)) := by
  rcases le_total 0 k with hk|hk
  · exact ⟨(min_le_left ..).trans (mul_le_mul_of_nonneg_left hx.1 hk),
      (mul_le_mul_of_nonneg_left hx.2 hk).trans (le_max_right ..)⟩
  · exact ⟨(min_le_right ..).trans (mul_le_mul_of_nonpos_left hx.2 hk),
      (mul_le_mul_of_nonpos_left hx.1 hk).trans (le_max_left ..)⟩

/-- Four corner products enclose the simultaneous signed voltage-current product. -/
theorem powerBand {v i vl vu il iu : ℝ} (voltage : v ∈ Icc vl vu) (current : i ∈ Icc il iu) :
    v*i ∈ Icc (min (min (il*vl) (il*vu)) (min (iu*vl) (iu*vu)))
      (max (max (il*vl) (il*vu)) (max (iu*vl) (iu*vu))) := by
  have a := scaleBand voltage il
  have b := scaleBand voltage iu
  have c := scaleBand current v
  rw [mul_comm v il, mul_comm v iu] at c
  exact ⟨(min_le_min a.1 b.1).trans c.1, c.2.trans (max_le_max a.2 b.2)⟩

/-- With fixed terminal orientation σ=±1, a calibrated midpoint watt band
and the cell rate enclose the signed electrical energy in joules. -/
theorem midpointEnergy {U I : ℝ → ℝ} {a b σ l u : ℝ} {rU rI MU MI : ℝ≥0}
    (ordered : a ≤ b) (orientation : |σ| = 1)
    (voltageRate : LipschitzOnWith rU U (Icc a b)) (currentRate : LipschitzOnWith rI I (Icc a b))
    (voltageCap : ∀ t ∈ Icc a b, |U t| ≤ MU) (currentCap : ∀ t ∈ Icc a b, |I t| ≤ MI)
    (mid : σ*(U ((a+b)/2)*I ((a+b)/2)) ∈ Icc l u) :
    (∫ t in a..b, σ*(U t*I t)) ∈
      Icc ((b-a)*l - ((rU:ℝ)*MI+(rI:ℝ)*MU)*(b-a)^2/4)
          ((b-a)*u + ((rU:ℝ)*MI+(rI:ℝ)*MU)*(b-a)^2/4) := by
  have raw := powerRate voltageRate currentRate voltageCap currentCap
  have signed : LipschitzOnWith (rU*MI+rI*MU) (fun t => σ*(U t*I t)) (Icc a b) := by
    apply LipschitzOnWith.of_dist_le_mul
    intro x hx y hy
    change |σ*(U x*I x)-σ*(U y*I y)| ≤ _
    rw [← mul_sub, abs_mul, orientation, one_mul]
    exact raw.dist_le_mul x hx y hy
  have deviation := abs_le.mp (ReferenceCells.midpointRemainder ordered signed)
  simp only [NNReal.coe_add, NNReal.coe_mul] at deviation
  have hl := mul_le_mul_of_nonneg_left mid.1 (sub_nonneg.mpr ordered)
  have hu := mul_le_mul_of_nonneg_left mid.2 (sub_nonneg.mpr ordered)
  exact ⟨by linarith only [deviation.1, hl], by linarith only [deviation.2, hu]⟩

/-- Two ideal one-ohm traces give identical one-second uniform aperture means
for each channel, yet dissipate different energies. -/
theorem oneOhmAperture :
    (∫ _ : ℝ in 0..1, (3/2:ℝ)) = 3/2 ∧
    (∫ t : ℝ in 0..1, 1+t) = 3/2 ∧
    (∫ _ : ℝ in 0..1, (3/2:ℝ)*(3/2)) = 9/4 ∧
    (∫ t : ℝ in 0..1, (1+t)*(1+t)) = 7/3 := by
  refine ⟨by norm_num, ?_, by norm_num, ?_⟩
  · rw [intervalIntegral.integral_add (f := fun _ : ℝ => 1) (g := fun t : ℝ => t)
      intervalIntegrable_const (continuous_id.intervalIntegrable 0 1), integral_id]
    norm_num
  · have identity (t : ℝ) : (1+t)*(1+t)=(1+t)^2 := by ring
    simp_rw [identity]
    rw [show (fun t : ℝ => (1+t)^2) = (fun t => (t+1)^2) by ext; rw [add_comm 1]]
    rw [intervalIntegral.integral_comp_add_right (fun t : ℝ => t^2), integral_pow]
    norm_num

end CVTL.Identifiability.HeaterEnergy
