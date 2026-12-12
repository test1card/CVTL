import ThermalStability
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

namespace CVTL.PrimitiveCorrection

open Set CVTL.ThermalStability

/-- Subtract the chord from an antiderivative of the signed residual.
    The correction has energy units and vanishes at both dense-step endpoints. -/
noncomputable def centered (primitive : ℝ → ℝ) (a b t : ℝ) : ℝ :=
  primitive t - primitive a - (t-a) * ((primitive b-primitive a)/(b-a))

theorem centeredEndpoints (primitive : ℝ → ℝ) {a b : ℝ} (hab : a < b) :
    centered primitive a b a = 0 ∧ centered primitive a b b = 0 := by
  simp [centered, sub_ne_zero.mpr hab.ne', mul_div_cancel₀]

theorem centeredDerivative {primitive : ℝ → ℝ} {a b t rate : ℝ}
    (derivative : HasDerivWithinAt primitive rate (Ici t) t) :
    HasDerivWithinAt (centered primitive a b)
      (rate - (primitive b-primitive a)/(b-a)) (Ici t) t := by
  have linear := ((((hasDerivAt_id t).sub_const a).mul_const
      ((primitive b-primitive a)/(b-a))).hasDerivWithinAt (s := Ici t))
  unfold centered
  simpa only [one_mul, id_eq] using (derivative.sub_const (primitive a)).fun_sub linear

open MeasureTheory in
/-- Integrating the signed residual uses the enthalpy at the two boundaries.
    No enclosure of a heat-capacity derivative is needed for this mean. -/
theorem residualFromIntegral {enthalpy body rate : ℝ → ℝ} {a b : ℝ}
    (ordered : a ≤ b) (cont : ContinuousOn enthalpy (Icc a b))
    (derivative : ∀ t ∈ Ioo a b, HasDerivAt enthalpy (rate t) t)
    (rateIntegrable : IntervalIntegrable rate volume a b)
    (bodyIntegrable : IntervalIntegrable body volume a b) :
    (∫ t in a..b, rate t - body t) =
      enthalpy b - enthalpy a - ∫ t in a..b, body t := by
  rw [intervalIntegral.integral_sub rateIntegrable bodyIntegrable,
    intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le ordered cont derivative rateIntegrable]

/-- The scalar comparison approaches its equilibrium monotonically.
    Its two endpoint bounds enclose it throughout the step. -/
theorem scalarPeak {initial equilibrium damping elapsed duration : ℝ}
    (dampingNonneg : 0 ≤ damping) (elapsedNonneg : 0 ≤ elapsed)
    (elapsedBound : elapsed ≤ duration) :
    equilibrium + (initial-equilibrium)*Real.exp (-damping*elapsed) ≤
      max initial (equilibrium + (initial-equilibrium)*Real.exp (-damping*duration)) := by
  by_cases ordering : equilibrium ≤ initial
  · have decay := Real.exp_le_one_iff.mpr
      (mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr dampingNonneg) elapsedNonneg)
    have h := mul_le_mul_of_nonneg_left decay (sub_nonneg.mpr ordering)
    exact (by linarith only [h] : equilibrium + (initial-equilibrium)*Real.exp (-damping*elapsed) ≤ initial).trans
      (le_max_left _ _)
  · have decay := Real.exp_le_exp.mpr
      (mul_le_mul_of_nonpos_left elapsedBound (neg_nonpos.mpr dampingNonneg))
    have h := mul_le_mul_of_nonpos_left decay (sub_nonpos.mpr (le_of_not_ge ordering))
    exact (by linarith only [h] :
      equilibrium + (initial-equilibrium)*Real.exp (-damping*elapsed) ≤
        equilibrium + (initial-equilibrium)*Real.exp (-damping*duration)).trans
      (le_max_right _ _)

variable {ι κ : Type*}

/-- The antiderivative with its chord removed is small even when each
    signed residual is known only through a joint uniform absolute rate.
    Prefix and suffix are signed integrated residuals on the two subintervals. -/
theorem centeredNorm [Fintype ι] (before suffix : ι → ℝ)
    {θ h R : ℝ} (fraction : θ ∈ Icc (0:ℝ) 1) (duration : 0 ≤ h) (rate : 0 ≤ R)
    (left : (∑ i, |before i|) ≤ θ*h*R)
    (right : (∑ i, |suffix i|) ≤ (1-θ)*h*R) :
    (∑ i, |before i - θ*(before i+suffix i)|) ≤ 2*θ*(1-θ)*h*R ∧
    2*θ*(1-θ)*h*R ≤ h*R/2 := by
  have term i : |before i - θ*(before i+suffix i)| ≤
      (1-θ)*|before i| + θ*|suffix i| := by
    rw [show before i - θ*(before i+suffix i) = (1-θ)*before i-θ*suffix i by ring]
    simpa [abs_mul, abs_of_nonneg fraction.1, abs_of_nonneg (sub_nonneg.mpr fraction.2)]
      using abs_sub ((1-θ)*before i) (θ*suffix i)
  have total := Finset.sum_le_sum (s := Finset.univ) (fun i _ => term i)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at total
  constructor
  · linarith only [total, mul_le_mul_of_nonneg_left left (sub_nonneg.mpr fraction.2),
      mul_le_mul_of_nonneg_left right fraction.1]
  · have quad : 2*θ*(1-θ) ≤ 1/2 := by nlinarith only [sq_nonneg (2*θ-1)]
    linarith only [mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right quad duration) rate]

open MeasureTheory in
/-- Uniform joint residual rates control the joint norm of signed cell
    integrals, retaining cancellation separately in every coordinate. -/
theorem integralNorm [Fintype ι] (r : ℝ → ι → ℝ) {a b R : ℝ} (hab : a ≤ b)
    (cont : ∀ i, ContinuousOn (fun t => r t i) (Icc a b))
    (bound : ∀ t ∈ Icc a b, (∑ i, |r t i|) ≤ R) :
    (∑ i, |∫ t in a..b, r t i|) ≤ (b-a)*R := by
  have sumCont : ContinuousOn (fun t => ∑ i, |r t i|) (Icc a b) :=
    continuousOn_finsetSum _ (fun i _ => (cont i).abs)
  calc
    _ ≤ ∑ i, ∫ t in a..b, |r t i| := Finset.sum_le_sum (fun _ _ =>
      intervalIntegral.abs_integral_le_integral_abs hab)
    _ = ∫ t in a..b, ∑ i, |r t i| := (intervalIntegral.integral_finsetSum
      (fun i _ => (cont i).abs.intervalIntegrable_of_Icc hab)).symm
    _ ≤ ∫ _ in a..b, R := intervalIntegral.integral_mono_on hab
      (sumCont.intervalIntegrable_of_Icc hab) intervalIntegrable_const bound
    _ = _ := by rw [intervalIntegral.integral_const, smul_eq_mul]

/-- Supply the derivative of the corrected reconstruction to a stability
    theorem. Only the residual left after removing p' and the field displacement
    between the original and corrected states appear in the new defect. -/
theorem correctedDerivative [Fintype κ] [DecidableEq ι] (model : ℝ → Network ι κ) (y p : ℝ → ι → ℝ)
    {t r dp : ℝ} {i : ι}
    (reconstruction : HasDerivWithinAt (fun u => y u i)
      ((model t).rhs (y t) i + r) (Ici t) t)
    (correction : HasDerivWithinAt (fun u => p u i) dp (Ici t) t) :
    HasDerivWithinAt (fun u => y u i-p u i)
      ((model t).rhs (y t-p t) i +
        ((r-dp) + ((model t).rhs (y t) i - (model t).rhs (y t-p t) i))) (Ici t) t := by
  apply (reconstruction.fun_sub correction).congr_deriv
  ring

/-- Charge the flux difference between the corrected and original readouts
    once per unit time. This uses the same dissipative loss as reconstructionWithLoss. -/
theorem originalReadout {exact corrected original margin : ℝ}
    (transfer : |corrected-original| ≤ margin) :
    |exact-original| - margin ≤ |exact-corrected| := by
  linarith only [abs_sub_le exact corrected original, transfer]

/-- Restores the original enthalpy and the accumulated original contact error
    on a whole or partial cell. At a full step p is zero at the right endpoint. -/
theorem restoreBudget [Fintype ι] (x y p : ι → ℝ) {loss initial defect readout duration : ℝ}
    (corrected : (∑ i, |x i-(y i-p i)|) + (loss-readout*duration)
      ≤ initial + defect*duration) :
    (∑ i, |x i-y i|) + loss ≤ initial + (defect+readout)*duration + ∑ i, |p i| := by
  have coordinate (i : ι) : |x i-y i| ≤ |x i-(y i-p i)| + |p i| := by
    simpa using abs_sub_le (x i) (y i-p i) (y i)
  have total := Finset.sum_le_sum (s := Finset.univ) (fun i _ => coordinate i)
  rw [Finset.sum_add_distrib] at total
  linarith only [total, corrected]

/-- The dissipative reconstruction estimate for the original reported sink
    and original dense states. At a cut through a dense step the final term
    is the enthalpy correction at that cut. -/
theorem segment [Fintype ι] [Fintype κ] [DecidableEq ι]
    (model : ℝ → Network ι κ) (x y p r dp : ℝ → ι → ℝ)
    (accum rate : ℝ → ℝ) {a b initial defect transfer : ℝ}
    (send : ∀ t e, Monotone ((model t).fromPotential e))
    (receive : ∀ t e, Monotone ((model t).toPotential e))
    (loss : ∀ t i, Antitone ((model t).exterior i))
    (xc : ∀ i, ContinuousOn (fun t => x t i) (Icc a b))
    (yc : ∀ i, ContinuousOn (fun t => y t i-p t i) (Icc a b))
    (xd : ∀ t ∈ Ico a b, ∀ i,
      HasDerivWithinAt (fun u => x u i) ((model t).rhs (x t) i) (Ici t) t)
    (yd : ∀ t ∈ Ico a b, ∀ i,
      HasDerivWithinAt (fun u => y u i) ((model t).rhs (y t) i+r t i) (Ici t) t)
    (pd : ∀ t ∈ Ico a b, ∀ i, HasDerivWithinAt (fun u => p u i) (dp t i) (Ici t) t)
    (ac : ContinuousOn accum (Icc a b))
    (ad : ∀ t ∈ Ico a b, HasDerivWithinAt accum (rate t) (Ici t) t)
    (sink : ∀ t ∈ Ico a b, rate t - transfer ≤
      ∑ i, |(model t).exterior i (x t i) - (model t).exterior i (y t i-p t i)|)
    (zero : accum a ≤ 0) (start : (∑ i, |x a i-(y a i-p a i)|) ≤ initial)
    (budget : ∀ t ∈ Ico a b, (∑ i, |(r t i-dp t i) +
      ((model t).rhs (y t) i - (model t).rhs (y t-p t) i)|) ≤ defect) :
    ∀ t ∈ Icc a b, (∑ i, |x t i-y t i|) + accum t ≤
      initial + (defect+transfer)*(t-a) + ∑ i, |p t i| := by
  let L t := accum t-transfer*(t-a)
  have hc : ContinuousOn L (Icc a b) := ac.sub (by fun_prop)
  have hd (t) (ht : t ∈ Ico a b) : HasDerivWithinAt L (rate t-transfer) (Ici t) t := by
    have slope := (((hasDerivAt_id t).sub_const a).const_mul transfer).hasDerivWithinAt (s := Ici t)
    simpa only [mul_one, id_eq] using (ad t ht).fun_sub slope
  have estimates := reconstructionWithLoss model x (fun t => y t-p t)
    (fun t i => (r t i-dp t i) + ((model t).rhs (y t) i-(model t).rhs (y t-p t) i))
    L (fun t => rate t-transfer) send receive loss xc yc xd
    (fun t ht i => correctedDerivative model y p (yd t ht i) (pd t ht i))
    hc hd sink (by simpa [L] using zero) start budget
  exact fun t ht => restoreBudget (x t) (y t) (p t) (estimates t ht)

end CVTL.PrimitiveCorrection
