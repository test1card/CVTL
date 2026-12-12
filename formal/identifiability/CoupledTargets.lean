import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Coupled enthalpy dynamics in thermal.py:200–240 and ude.py:181–202, in real
arithmetic. The stage equation uses *effective* cooling: mechanical static lift
plus the fitted static term plus the memory correction. Its interpretation as
reference Q₂ requires the same specified stage boundary and background convention.
The two indistinguishability results below have different parameter domains.
-/

namespace CVTL.Identifiability.CoupledTargets

noncomputable section

/-- The complete stage-dependent part of the enthalpy RHS. This identity
is independent of the number of object nodes and memory coordinates. All
other physical and memory derivatives use only the common state and inputs. -/
theorem stage_calibration_gauge (contact correction base static memory c : ℝ) :
    contact + (correction+c) - ((base+c)+static+memory) =
      contact + correction - (base+static+memory) := by ring

/-- Two physical enthalpies (J) and one dimensionless memory coordinate. -/
abbrev State := ℝ × ℝ × ℝ

/-- Coordinates actually available in the UDE fit. The object has one node,
unit contact shape and no auxiliary background paths. -/
structure Fit where
  conductance : ℝ
  background : ℝ
  staticCoeff : ℝ

structure Model where
  power : ℝ
  stageBackground : ℝ
  gap : State → ℝ
  baseLift : State → ℝ
  feature : State → ℝ
  memoryLift : State → ℝ
  equilibrium : State → ℝ
  tau : ℝ

def lift (m : Model) (p : Fit) (s : State) : ℝ :=
  m.baseLift s + m.feature s * p.staticCoeff + m.memoryLift s

def rhs (m : Model) (p : Fit) (s : State) : State :=
  let qc := p.conductance * m.gap s
  (m.power + p.background - qc, qc + m.stageBackground - lift m p s,
   (m.equilibrium s - s.2.2) / m.tau)

/-- Across two calibrations: add c watts to both the mechanical cooling law
and stage-background correction. This is a shift of fixed Model inputs. -/
def shiftCalibration (m : Model) (c : ℝ) : Model :=
  {m with stageBackground := m.stageBackground+c, baseLift := fun s => m.baseLift s+c}

theorem calibration_gauge (m : Model) (p : Fit) (c : ℝ) (s : State) :
    rhs (shiftCalibration m c) p s = rhs m p s ∧
    lift (shiftCalibration m c) p s = lift m p s + c := by
  simp only [rhs, shiftCalibration, lift, Prod.mk.injEq]
  exact ⟨⟨trivial, by ring, trivial⟩, by ring⟩

/-- Applies separately to E_B2, E_Qeff, and E_static in the UDE ledger. -/
theorem shifted_ledger {e : ℝ → ℝ} {rate t : ℝ} (he : HasDerivAt e rate t) (start c : ℝ) :
    HasDerivAt (fun u => e u + c*(u-start)) (rate+c) t := by
  simpa only [Pi.add_def, id_eq, mul_one] using he.add (((hasDerivAt_id t).sub_const start).const_mul c)

/-- Common differentiable solution on each smooth forcing interval, including time-varying
forcing/calibrations. Initial state, any forcing jumps and their reset laws
must be the same in both runs. -/
def Solves (m : ℝ → Model) (p : Fit) (path : ℝ → State) (times : Set ℝ) : Prop :=
  ∀ t ∈ times, HasDerivAt path (rhs (m t) p (path t)) t

theorem calibration_solves (m : ℝ → Model) (p : Fit) (path : ℝ → State)
    (times : Set ℝ) (c : ℝ) :
    Solves (fun t => shiftCalibration (m t) c) p path times ↔ Solves m p path times := by
  simp only [Solves, (calibration_gauge ..).1]

/-- At one constant operating point the fitting parameters required for
equilibrium can be written in terms of any allowed contact conductance g.
The first static feature in run_ude_study.py is Q_base(T₁,T₂)/3. -/
def plateauFit (m : Model) (s : State) (g : ℝ) : Fit :=
  ⟨g, g*m.gap s-m.power, (g*m.gap s+m.stageBackground-m.baseLift s)/m.feature s⟩

theorem plateau_equilibrium {m : Model} {s : State} (feature : m.feature s ≠ 0)
    (memory : m.memoryLift s = 0) (eq : m.equilibrium s = s.2.2) (g : ℝ) :
    lift m (plateauFit m s g) s = g*m.gap s + m.stageBackground ∧
    rhs m (plateauFit m s g) s = 0 := by
  have lifting : lift m (plateauFit m s g) s = g*m.gap s + m.stageBackground := by
    unfold lift plateauFit
    rw [memory, add_zero, mul_comm (m.feature s), div_mul_cancel₀ _ feature]
    ring
  refine ⟨lifting, ?_⟩
  unfold rhs
  rw [lifting]
  simp [plateauFit, eq]

/-- Within one fixed calibration, two admissible nonnegative conductances
have the same constant state trajectory on any time support. Their cooling
powers differ by a prescribed positive number of watts. -/
theorem plateau_pair {m : Model} {s : State} {g c : ℝ}
    (feature : m.feature s ≠ 0) (memory : m.memoryLift s = 0)
    (eq : m.equilibrium s = s.2.2) (gap : 0 < m.gap s) (hg : 0 ≤ g) (hc : 0 < c)
    (times : Set ℝ) :
    let p := plateauFit m s g
    let p' := plateauFit m s (g+c/m.gap s)
    0 ≤ p.conductance ∧ 0 ≤ p'.conductance ∧
    Solves (fun _ => m) p (fun _ => s) times ∧
    Solves (fun _ => m) p' (fun _ => s) times ∧
    lift m p' s = lift m p s + c := by
  have base := plateau_equilibrium feature memory eq g
  have shifted := plateau_equilibrium feature memory eq (g+c/m.gap s)
  refine ⟨hg, add_nonneg hg (div_nonneg hc.le gap.le), ?_, ?_, ?_⟩
  · intro t _
    rw [base.2]
    exact hasDerivAt_const t s
  · intro t _
    rw [shifted.2]
    exact hasDerivAt_const t s
  · rw [shifted.1, base.1, add_mul, div_mul_cancel₀ _ gap.ne']
    ring

/-- A common exact path and uniqueness at the common initial condition give
the same sensor output for any shared noise realization and selection mask. -/
theorem same_observations {Ω Obs : Type*} {m m' : ℝ → Model} {p p' : Fit}
    {path run run' : ℝ → State} {times : Set ℝ} (t₀ : ℝ)
    (h : Solves m p path times) (h' : Solves m' p' path times)
    (unique : ∀ u, u t₀ = path t₀ → Solves m p u times → ∀ t ∈ times, run t = u t)
    (unique' : ∀ u, u t₀ = path t₀ → Solves m' p' u times → ∀ t ∈ times, run' t = u t)
    (observe : (times → State) → Ω → Obs) :
    observe (fun t => run t.val) = observe (fun t => run' t.val) := by
  apply congrArg observe
  funext t
  exact (unique path rfl h t t.property).trans (unique' path rfl h' t t.property).symm

/-- Measured right-held heater energy and total endpoint enthalpy change
determine N on a supported window of length L seconds. -/
def net (heater deltaH duration : ℝ) : ℝ := (heater-deltaH)/duration

/-- Equal-duration windows. Errors here are differences of two energies in J,
including any uncertainty in masses and in unobserved endpoint enthalpies. -/
theorem net_error {heater heater' deltaH deltaH' L eP eH : ℝ} (hL : 0 < L)
    (hP : |heater'-heater| ≤ eP) (hH : |deltaH'-deltaH| ≤ eH) :
    |net heater' deltaH' L - net heater deltaH L| ≤ (eP+eH)/L := by
  unfold net
  rw [← sub_div, show heater'-deltaH'-(heater-deltaH) =
      (heater'-heater)-(deltaH'-deltaH) by ring, abs_div, abs_of_pos hL]
  exact div_le_div_of_nonneg_right ((abs_sub _ _).trans (add_le_add hP hH)) hL.le

/-- At equal identified N, the sum of the two background corrections in watts
is precisely the extra information needed to identify the window's Qeff. -/
theorem cooling_iff_background {q q' n object stage object' stage' : ℝ}
    (h : q = n + object + stage) (h' : q' = n + object' + stage') :
    q' = q ↔ object'+stage' = object+stage := by
  constructor <;> intro he <;> linarith

/-- Quantitative positive result. With the window duration fixed, identifying
the total background correction up to eB watts adds exactly this error budget
to the bound from the heater and enthalpy increments. -/
theorem cooling_error {q q' heater heater' deltaH deltaH' L bg bg' eP eH eB : ℝ}
    (hL : 0 < L) (hp : |heater'-heater| ≤ eP) (hh : |deltaH'-deltaH| ≤ eH)
    (background : |bg'-bg| ≤ eB) (balance : q = net heater deltaH L + bg)
    (balance' : q' = net heater' deltaH' L + bg') :
    |q'-q| ≤ (eP+eH)/L + eB := by
  rw [balance, balance', show net heater' deltaH' L + bg' - (net heater deltaH L + bg) =
        (net heater' deltaH' L - net heater deltaH L) + (bg'-bg) by ring]
  exact (abs_add_le ..).trans (add_le_add (net_error hL hp hh) background)

end
end CVTL.Identifiability.CoupledTargets
