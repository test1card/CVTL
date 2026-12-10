import NetRemovalMass
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FinCases

/-!
Three object nodes with tabulated piecewise-linear cp(T)=T and k(T)=T,
and a coupled stage. Squared temperatures are affine; the temperature
curves and the state-to-flow laws are nonlinear. All numerical constants
are expressed in the base units K, s, kg and W.
-/

namespace CVTL.Identifiability.NetRemovalNonlinear

open CVTL.Identifiability.NetRemovalMass (ObjectSolves shiftObject netForMass netShift)

noncomputable section

def stageSquare : ℝ := 64
def coldSquare (flow : ℝ) : ℝ := stageSquare + 16 * flow
def middleSquare (flow : ℝ) : ℝ := coldSquare flow + 16 * (flow - 1 / 32)
def hotSquare (flow : ℝ) : ℝ := middleSquare flow + 16 * (flow - 3 / 32)

def fraction (i : Fin 3) : ℝ := ![(1 / 4 : ℝ), 1 / 2, 1 / 4] i
def objectSquare (flow : ℝ) (i : Fin 3) : ℝ := ![hotSquare flow, middleSquare flow, coldSquare flow] i

def temperature (square t : ℝ) : ℝ := Real.sqrt (square + t / 4)

/-- Anchor the primitive of cp=k=T at 4 K. -/
def primitive (T : ℝ) : ℝ := (T ^ 2 - 16) / 2
def specific (square t : ℝ) : ℝ := (square + t / 4 - 16) / 2
def conduction (fromT toT : ℝ) : ℝ := (primitive fromT - primitive toT) / 8
def contact (fromT toT : ℝ) : ℝ := ((fromT + toT) / 2) / 8 * (fromT - toT)
def heater (flow : ℝ) : ℝ := flow - 1 / 8
def warm (flow t : ℝ) : ℝ := 48 + 16 * flow - t / 4
def cooling (T₁ T₂ : ℝ) : ℝ := (T₂ ^ 2 - 64) / 16 + (T₁ - 48) / 16

theorem primitive_temperature {square t : ℝ} (nonneg : 0 ≤ square + t / 4) :
    primitive (temperature square t) = specific square t := by
  unfold primitive temperature specific
  rw [Real.sq_sqrt nonneg]

theorem temperature_support {square t : ℝ} (lo : 16 ≤ square + t / 4)
    (hi : square + t / 4 ≤ 256) : temperature square t ∈ Set.Icc (4 : ℝ) 16 := by
  have rootNonneg := Real.sqrt_nonneg (square + t / 4)
  have rootSquared := Real.sq_sqrt (show 0 ≤ square + t / 4 by linarith)
  have lower : (4 : ℝ) ≤ Real.sqrt (square + t / 4) := by
    by_contra! h
    nlinarith only [lo, rootSquared, mul_pos (sub_pos.mpr h) (by linarith : 0 < 4 + Real.sqrt (square + t / 4))]
  have upper : Real.sqrt (square + t / 4) ≤ 16 := by
    by_contra! h
    nlinarith only [hi, rootSquared, mul_pos (sub_pos.mpr h) (by linarith : 0 < Real.sqrt (square + t / 4) + 16)]
  exact ⟨lower, upper⟩

theorem stage_support {t : ℝ} (time : t ∈ Set.Icc (0 : ℝ) 8) :
    temperature stageSquare t ∈ Set.Icc (4 : ℝ) 16 := by
  apply temperature_support <;> unfold stageSquare <;> linarith [time.1, time.2]

theorem object_support {flow t : ℝ} (range : flow ∈ Set.Icc (3 / 2 : ℝ) 2)
    (time : t ∈ Set.Icc (0 : ℝ) 8) (i : Fin 3) :
    temperature (objectSquare flow i) t ∈ Set.Icc (4 : ℝ) 16 := by
  apply temperature_support <;> fin_cases i <;>
    norm_num [objectSquare, hotSquare, middleSquare, coldSquare, stageSquare] <;>
    linarith [time.1, time.2, range.1, range.2]

theorem fluxes {flow t : ℝ} (hflow : 1 ≤ flow) (ht : 0 ≤ t) :
    let Th := temperature (hotSquare flow) t
    let Tm := temperature (middleSquare flow) t
    let Tc := temperature (coldSquare flow) t
    let Ts := temperature stageSquare t
    conduction Th Tm = flow - 3 / 32 ∧ conduction Tm Tc = flow - 1 / 32 ∧
      contact Tc Ts = flow ∧ cooling (warm flow t) Ts = flow := by
  have hot : 0 ≤ hotSquare flow + t / 4 := by unfold hotSquare middleSquare coldSquare stageSquare; linarith
  have mid : 0 ≤ middleSquare flow + t / 4 := by unfold middleSquare coldSquare stageSquare; linarith
  have cold : 0 ≤ coldSquare flow + t / 4 := by unfold coldSquare stageSquare; linarith
  have stage : 0 ≤ stageSquare + t / 4 := by unfold stageSquare; linarith
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [conduction, primitive_temperature hot, primitive_temperature mid]
    unfold specific hotSquare
    ring
  · rw [conduction, primitive_temperature mid, primitive_temperature cold]
    unfold specific middleSquare
    ring
  · unfold contact
    rw [show (temperature (coldSquare flow) t + temperature stageSquare t) / 2 / 8 *
        (temperature (coldSquare flow) t - temperature stageSquare t) =
        (temperature (coldSquare flow) t ^ 2 - temperature stageSquare t ^ 2) / 16 by ring]
    unfold temperature
    rw [Real.sq_sqrt cold, Real.sq_sqrt stage]
    unfold coldSquare
    ring
  · unfold cooling warm temperature
    rw [Real.sq_sqrt stage]
    unfold stageSquare
    ring

private theorem specificRate (square t : ℝ) : HasDerivAt (specific square) (1 / 8) t := by
  change HasDerivAt (fun s : ℝ => (square + s / 4 - 16) / 2) (1 / 8) t
  convert ((((hasDerivAt_id t).div_const 4).const_add square).sub_const 16).div_const 2 using 1 <;>
    first | rfl | norm_num

def objectPath (flow : ℝ) (i : Fin 3) : ℝ → ℝ := specific (objectSquare flow i)

def objectFlux (flow : ℝ) (i : Fin 3) (t : ℝ) : ℝ :=
  let Th := temperature (hotSquare flow) t
  let Tm := temperature (middleSquare flow) t
  let Tc := temperature (coldSquare flow) t
  let Ts := temperature stageSquare t
  ![heater flow - conduction Th Tm, conduction Th Tm - conduction Tm Tc,
    conduction Tm Tc - contact Tc Ts] i

/-- In both worlds the object equations agree along one nonlinear temperature path.
The two positive heater levels can be chosen independently from the stated range. -/
theorem objectPairs {flow : ℝ} (hflow : 1 ≤ flow) :
    ObjectSolves 0 fraction (objectPath flow) (objectFlux flow) (Set.Ici 0) 1 (1 / 4) ∧
    ObjectSolves 0 fraction (objectPath flow) (objectFlux flow) (Set.Ici 0) (5 / 4) (9 / 32) := by
  have base : ObjectSolves 0 fraction (objectPath flow) (objectFlux flow) (Set.Ici 0) 1 (1 / 4) := by
    intro i t ht
    obtain ⟨head, middle, exit, _⟩ := fluxes hflow ht
    refine ((specificRate (objectSquare flow i) t).const_mul _).congr_deriv ?_
    simp only [objectFlux, head, middle, exit, Pi.zero_apply]
    unfold heater
    fin_cases i <;> norm_num [fraction]
  refine ⟨base, ?_⟩
  have shifted := shiftObject 0 fraction (objectPath flow) (objectFlux flow) (Set.Ici 0)
    1 (1 / 4) (1 / 8) (1 / 4) (fun i t _ _ => specificRate (objectSquare flow i) t) base
  norm_num at shifted ⊢
  exact shifted

theorem stageEquation {flow t : ℝ} (hflow : 1 ≤ flow) (ht : 0 ≤ t) :
    HasDerivAt (specific stageSquare)
      (contact (temperature (coldSquare flow) t) (temperature stageSquare t) + 1 / 8 -
        cooling (warm flow t) (temperature stageSquare t)) t := by
  obtain ⟨_, _, hc, hq⟩ := fluxes hflow ht
  rw [hc, hq]
  exact (specificRate stageSquare t).congr_deriv (by ring)

theorem window (flow mass : ℝ) {a b : ℝ} (ordered : a < b) :
    (heater flow * (b-a) - (∑ i : Fin 3, mass * fraction i * (objectPath flow i b - objectPath flow i a)) -
      (specific stageSquare b - specific stageSquare a)) / (b-a) =
      netForMass (heater flow - 1 / 8) mass (1 / 8) := by
  rw [div_eq_iff (sub_ne_zero.mpr ordered.ne'), Fin.sum_univ_three]
  norm_num [fraction, netForMass, objectPath, specific]
  ring

theorem nonlinearNetShift (flow : ℝ) :
    netForMass (heater flow - 1 / 8) (5 / 4) (1 / 8) -
      netForMass (heater flow - 1 / 8) 1 (1 / 8) = -(1 / 32) := by
  norm_num [netForMass]

end
end CVTL.Identifiability.NetRemovalNonlinear
