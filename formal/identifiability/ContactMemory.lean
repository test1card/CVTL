import ThermalStability
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! Scalar memory residual for a prescribed equilibrium history on a continuous
preparation segment. All constants are hypotheses in real arithmetic. -/
namespace CVTL.Identifiability.ContactMemory

open Set CVTL.ThermalStability

/-- Uniform in any constant positive time scale up to the supplied cap.
Setting cap = τ yields the sharp scalar envelope. -/
theorem tracking {z q v : ℝ → ℝ} {a b τ cap slope initial : ℝ}
    (htau : 0 < τ) (hcap : τ ≤ cap)
    (cz : ContinuousOn z (Icc a b)) (cq : ContinuousOn q (Icc a b))
    (memory : ∀ t ∈ Ico a b, HasDerivWithinAt z ((q t-z t)/τ) (Ici t) t)
    (equilibrium : ∀ t ∈ Ico a b, HasDerivWithinAt q (v t) (Ici t) t)
    (drift : ∀ t ∈ Ico a b, |v t| ≤ slope)
    (start : |z a-q a| ≤ initial) :
    ∀ t ∈ Icc a b, |z t-q t| ≤
      initial * Real.exp (-(t-a)/cap) +
      (cap*slope)*(1-Real.exp (-(t-a)/cap)) := by
  let e (t : ℝ) := z t-q t
  let vel (t : ℝ) := (q t-z t)/τ-v t
  have hc : 0 < cap := htau.trans_le hcap
  have signs (t) (ht : t ∈ Ico a b) := exists_abs_rightDerivative
    (f := e) (d := vel t) ((memory t ht).sub (equilibrium t ht))
  choose s unit support signed using signs
  let d t := if ht : t ∈ Ico a b then s t ht*vel t else 0
  have rd t (ht : t ∈ Ico a b) :
      HasDerivWithinAt (fun x => |e x|) (d t) (Ici t) t := by
    simpa only [d, dite_eq_left ht] using signed t ht
  have rate t (ht : t ∈ Ico a b) : d t ≤ -cap⁻¹*|e t|+slope := by
    have damp := mul_le_mul_of_nonneg_right (one_div_le_one_div_of_le htau hcap)
      (abs_nonneg (e t))
    have disturbance : -(s t ht*v t) ≤ slope := calc
      _ ≤ |s t ht*v t| := neg_le_abs _
      _ = |s t ht| * |v t| := abs_mul _ _
      _ ≤ 1*|v t| := mul_le_mul_of_nonneg_right (unit t ht) (abs_nonneg _)
      _ ≤ slope := by simpa using drift t ht
    have sign := support t ht
    have eq : d t = -(s t ht*e t)/τ - s t ht*v t := by
      simp only [d, dite_eq_left ht, vel, e]
      ring
    rw [eq, sign]
    simp only [one_div] at damp
    rw [div_eq_mul_inv]
    linarith only [damp, disturbance]
  have bound := le_gronwallBound_of_liminf_deriv_right_le ((cz.sub cq).abs)
    (fun t ht _ hr => (rd t ht).liminf_right_slope_le hr) start rate
  intro t ht
  have result := bound t ht
  rw [gronwallBound_of_K_ne_0 (neg_ne_zero.mpr (inv_ne_zero hc.ne'))] at result
  change |z t-q t| ≤ _ at result
  convert result using 1
  simp [div_eq_mul_inv]
  ring_nf

/-- For two preparations with a common constant τ, only the derivative of the
difference between their equilibrium histories enters the contrast. Identical
histories cancel their common drift even when neither history is stationary. -/
theorem contrastTracking {zA zB qA qB vA vB : ℝ → ℝ} {a b τ cap slope initial : ℝ}
    (htau : 0 < τ) (hcap : τ ≤ cap)
    (czA : ContinuousOn zA (Icc a b)) (czB : ContinuousOn zB (Icc a b))
    (cqA : ContinuousOn qA (Icc a b)) (cqB : ContinuousOn qB (Icc a b))
    (memA : ∀ t ∈ Ico a b, HasDerivWithinAt zA ((qA t-zA t)/τ) (Ici t) t)
    (memB : ∀ t ∈ Ico a b, HasDerivWithinAt zB ((qB t-zB t)/τ) (Ici t) t)
    (derA : ∀ t ∈ Ico a b, HasDerivWithinAt qA (vA t) (Ici t) t)
    (derB : ∀ t ∈ Ico a b, HasDerivWithinAt qB (vB t) (Ici t) t)
    (drift : ∀ t ∈ Ico a b, |vA t-vB t| ≤ slope)
    (start : |(zA a-qA a)-(zB a-qB a)| ≤ initial) :
    ∀ t ∈ Icc a b, |(zA t-qA t)-(zB t-qB t)| ≤
      initial * Real.exp (-(t-a)/cap) +
      (cap*slope)*(1-Real.exp (-(t-a)/cap)) := by
  have regroup t : (zA t-qA t)-(zB t-qB t)=(zA t-zB t)-(qA t-qB t) := by ring
  simp_rw [regroup] at start ⊢
  apply tracking htau hcap (czA.sub czB) (cqA.sub cqB) ?_
    (fun t ht => (derA t ht).sub (derB t ht)) drift start
  intro t ht
  convert (memA t ht).sub (memB t ht) using 1
  dsimp
  ring

/-- For initial error above the desired budget and a drift floor below it,
this is the exact time threshold for the worst-case envelope (not a fitted quantile). -/
theorem duration_iff {h cap slope initial budget : ℝ} (hc : 0 < cap)
    (floor : cap*slope < budget) (excess : budget < initial) :
    initial*Real.exp (-h/cap)+(cap*slope)*(1-Real.exp (-h/cap)) ≤ budget ↔
      cap*Real.log ((initial-cap*slope)/(budget-cap*slope)) ≤ h := by
  have a : 0 < initial-cap*slope := by linarith
  have b : 0 < budget-cap*slope := by linarith
  rw [neg_div, Real.exp_neg]
  have eq : initial*(Real.exp (h/cap))⁻¹ + cap*slope*(1-(Real.exp (h/cap))⁻¹)
      = (initial-cap*slope)/Real.exp (h/cap)+cap*slope := by ring
  rw [eq, ← le_sub_iff_add_le, div_le_iff₀ (Real.exp_pos _), mul_comm (budget-cap*slope),
    ← div_le_iff₀ b, ← Real.log_le_iff_le_exp (div_pos a b), le_div_iff₀ hc, mul_comm (Real.log _)]

/-- The uniform cap envelope is attainable in the affine scalar ODE. Choose
q(t) = -slope*t, τ = cap and positive initial error. Its signed residual has
the same differential equation and initial value as this nonnegative curve. -/
theorem envelopeODE {cap slope initial : ℝ} (hc : 0 < cap) (t : ℝ) :
    let E := fun u : ℝ => cap*slope+(initial-cap*slope)*Real.exp (-u/cap)
    HasDerivAt E (-E t/cap+slope) t := by
  dsimp only
  have lin : HasDerivAt (fun x : ℝ => -x/cap) (-1/cap) t := (hasDerivAt_id t).neg.div_const cap
  have de := lin.exp
  have deriv := ((de.const_mul (initial-cap*slope)).const_add (cap*slope))
  convert deriv using 1
  field_simp
  ring

/-- At or below the drift floor, an initially larger error can remain strictly
above budget at every finite preparation duration in the extremal history. -/
theorem noFiniteAtFloor {h cap slope initial budget : ℝ}
    (time : 0 ≤ h) (hc : 0 < cap)
    (initially : budget < initial) (floor : budget ≤ cap*slope) :
    budget < initial*Real.exp (-h/cap)+(cap*slope)*(1-Real.exp (-h/cap)) := by
  have neg : -h/cap ≤ 0 := div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr time) hc.le
  have weight := Real.exp_le_one_iff.mpr neg
  calc
    budget = budget*Real.exp (-h/cap)+budget*(1-Real.exp (-h/cap)) := by ring
    _ < _ := add_lt_add_of_lt_of_le
      (mul_lt_mul_of_pos_right initially (Real.exp_pos _))
      (mul_le_mul_of_nonneg_right floor (sub_nonneg.mpr weight))

/-- Any duration works when both the initial residual and its drift floor are
already inside the desired bound. -/
theorem alreadyWithin {h cap slope initial budget : ℝ} (time : 0 ≤ h) (hc : 0 < cap)
    (start : initial ≤ budget) (floor : cap*slope ≤ budget) :
    initial*Real.exp (-h/cap)+(cap*slope)*(1-Real.exp (-h/cap)) ≤ budget := by
  have neg : -h/cap ≤ 0 := div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr time) hc.le
  have weight := Real.exp_le_one_iff.mpr neg
  have a := mul_le_mul_of_nonneg_right start (Real.exp_pos (-h/cap)).le
  have b := mul_le_mul_of_nonneg_right floor (sub_nonneg.mpr weight)
  linarith only [a,b]

/-- At a prescribed jump z is continuous, but the equilibrium can change. -/
theorem atJump {z qBefore qAfter bound jump : ℝ} (before : |z-qBefore| ≤ bound)
    (size : |qBefore-qAfter| ≤ jump) : |z-qAfter| ≤ bound+jump := by
  calc
    _ = |(z-qBefore)+(qBefore-qAfter)| := by rw [sub_add_sub_cancel]
    _ ≤ _ := (abs_add_le ..).trans (add_le_add before size)

/-- Converting a dimensionless lag to watts for the actual scalar linear_lag. -/
theorem linearWatts {scale phi residual gain radius : ℝ}
    (hf : |scale*phi| ≤ gain) (hr : |residual| ≤ radius) :
    |scale*(residual*phi)| ≤ gain*radius := by
  rw [show scale*(residual*phi)=(scale*phi)*residual by ring, abs_mul]
  exact mul_le_mul hf hr (abs_nonneg _) ((abs_nonneg _).trans hf)

/-- Total additive start mismatch for a pair of runs, with the signed dynamic
correction subtracted from the static/background stage input. -/
theorem pairedStart {staticA staticB dynA dynB mismatch wa wb : ℝ}
    (h : |staticA-staticB| ≤ mismatch) (a : |dynA| ≤ wa) (b : |dynB| ≤ wb) :
    |(staticA-dynA)-(staticB-dynB)| ≤ mismatch+wa+wb := by
  rw [show (staticA-dynA)-(staticB-dynB)=((staticA-staticB)-dynA)+dynB by ring]
  exact (abs_add_le ..).trans (add_le_add ((abs_sub ..).trans (add_le_add h a)) b)

end CVTL.Identifiability.ContactMemory
