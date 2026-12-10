import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

namespace CVTL.BenchAODE

open MeasureTheory Set

/-- A constant-power segment. Supply is heater power plus object background in watts. -/
noncomputable def temperature (bath capacity conductance supply initial t : ℝ) : ℝ :=
  let equilibrium := bath + supply / conductance
  equilibrium + (initial - equilibrium) * Real.exp ((-conductance / capacity) * t)

/-- Analytic integral of contact heat flow from the start of the segment. -/
noncomputable def contactEnergy (bath capacity conductance supply initial t : ℝ) : ℝ :=
  let equilibrium := bath + supply / conductance
  supply * t + capacity * (initial - equilibrium) * (1 - Real.exp ((-conductance / capacity) * t))

private theorem derivExpMul (k t : ℝ) :
    HasDerivAt (fun s => Real.exp (k*s)) (Real.exp (k*t) * k) t := by
  simpa using ((hasDerivAt_id t).const_mul k).exp

theorem initialValue (bath capacity conductance supply initial : ℝ) :
    temperature bath capacity conductance supply initial 0 = initial := by
  simp [temperature]

variable {bath capacity conductance supply initial : ℝ}

theorem segmentODE (hc : 0 < capacity) (hg : 0 < conductance) (t : ℝ) :
    let temp := temperature bath capacity conductance supply initial
    HasDerivAt temp ((supply - conductance*(temp t-bath))/capacity) t := by
  dsimp only
  unfold temperature
  apply ((derivExpMul (-conductance/capacity) t).const_mul
    (initial - (bath + supply/conductance)) |>.const_add (bath + supply/conductance)).congr_deriv
  field_simp [hc.ne', hg.ne']
  ring

private theorem energyAsBalance (t : ℝ) :
    contactEnergy bath capacity conductance supply initial t =
      supply*t - capacity*(temperature bath capacity conductance supply initial t - initial) := by
  unfold contactEnergy temperature
  ring

private theorem energyDerivative (hc : 0 < capacity) (hg : 0 < conductance) (t : ℝ) :
    HasDerivAt (contactEnergy bath capacity conductance supply initial)
      (conductance*(temperature bath capacity conductance supply initial t - bath)) t := by
  simp_rw [funext energyAsBalance]
  apply (((hasDerivAt_id t).const_mul supply).sub (((segmentODE hc hg t).sub_const initial).const_mul capacity)).congr_deriv
  field_simp [hc.ne']
  ring

/-- The state increment produced by the checker equals the actual interval integral. -/
theorem contactIntegral (hc : 0 < capacity) (hg : 0 < conductance) (t : ℝ) :
    (∫ s in 0..t, conductance*(temperature bath capacity conductance supply initial s-bath)) =
      contactEnergy bath capacity conductance supply initial t := by
  have continuousRate : Continuous (fun s => conductance*(temperature bath capacity conductance supply initial s-bath)) := by
    unfold temperature
    fun_prop
  have ftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (a := 0) (b := t) (fun s _ => energyDerivative (bath := bath) (supply := supply) (initial := initial) hc hg s)
    (continuousRate.intervalIntegrable 0 t)
  simpa [contactEnergy] using ftc

/-- Uniqueness up to a segment endpoint requires the ODE only in its open interior;
a held-power jump at an endpoint need not have a two-sided derivative. -/
theorem segmentUnique (hc : 0 < capacity) (hg : 0 < conductance)
    {t : ℝ} (ht : 0 ≤ t) (f : ℝ → ℝ) (start : f 0 = initial)
    (cont : ContinuousOn f (Icc 0 t))
    (ode : ∀ s ∈ Ioo 0 t, HasDerivAt f ((supply-conductance*(f s-bath))/capacity) s) :
    f t = temperature bath capacity conductance supply initial t := by
  let temp := temperature bath capacity conductance supply initial
  let weighted (s : ℝ) := (f s - temp s) * Real.exp ((conductance/capacity)*s)
  have tempCont : Continuous temp := by unfold temp temperature; fun_prop
  have continuousWeight : ContinuousOn weighted (Icc 0 t) := by
    exact (cont.sub tempCont.continuousOn).mul (by fun_prop)
  have derivativeZero (s : ℝ) (hs : s ∈ Ioo 0 t) : HasDerivAt weighted 0 s := by
    apply (((ode s hs).sub (segmentODE (bath := bath) (supply := supply) (initial := initial) hc hg s)).mul
      (derivExpMul (conductance/capacity) s)).congr_deriv
    simp only [Pi.sub_apply]
    ring
  have eq := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le
    ht continuousWeight derivativeZero (intervalIntegrable_const (c := (0 : ℝ)))
  have zero : weighted 0 = 0 := by simp [weighted, temp, initialValue, start]
  have zeroEnd : weighted t = 0 := by simpa [zero] using eq.symm
  exact sub_eq_zero.mp ((mul_eq_zero.mp zeroEnd).resolve_right (Real.exp_ne_zero _))

end CVTL.BenchAODE
