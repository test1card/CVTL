import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-!
# Thermal State & Energy Invariants (OED2 M5)

Separates the physical fixture/stage heat capacity (`RealFixtureState`, `C_real > 0`) from
the emulated virtual body (`VirtualBodyState`, `C_virt(T) = max (m * cp(T)) C_min`).
Establishes:
1. Positivity of virtual heat capacity whenever `C_min > 0` or `m > 0 ∧ cp(T) > 0`;
2. Signed energy conservation across single steps and composed step sequences;
3. Bounded heater actuator envelope (`0 ≤ P_h ≤ P_env`);
4. Unipolar cooling speed bound: nonnegative heater power can only slow cooling
   relative to free cooldown under identical cryocooler/background load `Q_2 - B`.
-/

namespace CVTL.AdaptiveOED.ThermalState

noncomputable section

/-- Real physical fixture/stage thermal state (distinct from the virtual body). -/
structure RealFixtureState where
  tempK : ℝ
  enthalpyJ : ℝ
  capacityJPerK : ℝ

/-- Emulated virtual body configuration & state with floor capacity `C_min`. -/
structure VirtualBodyState where
  tempK : ℝ
  enthalpyJ : ℝ
  massKg : ℝ
  cMinJPerK : ℝ

/-- Effective virtual body heat capacity `C_virt(T) = max (m * c_p(T)) C_min`. -/
def virtualCapacity (m : ℝ) (cp : ℝ → ℝ) (cMin : ℝ) (T : ℝ) : ℝ :=
  max (m * cp T) cMin

theorem virtualCapacity_ge_cMin (m : ℝ) (cp : ℝ → ℝ) (cMin T : ℝ) :
    cMin ≤ virtualCapacity m cp cMin T :=
  le_max_right _ _

theorem virtualCapacity_ge_mass_cp (m : ℝ) (cp : ℝ → ℝ) (cMin T : ℝ) :
    m * cp T ≤ virtualCapacity m cp cMin T :=
  le_max_left _ _

/-- Positivity of virtual heat capacity when the floor `C_min` is strictly positive. -/
theorem virtualCapacity_pos_of_cMin {m : ℝ} {cp : ℝ → ℝ} {cMin T : ℝ}
    (hcMin : 0 < cMin) : 0 < virtualCapacity m cp cMin T :=
  lt_of_lt_of_le hcMin (le_max_right _ _)

/-- Positivity of virtual heat capacity when mass and specific heat are strictly positive. -/
theorem virtualCapacity_pos_of_mass_cp {m : ℝ} {cp : ℝ → ℝ} {cMin T : ℝ}
    (hm : 0 < m) (hcp : 0 < cp T) : 0 < virtualCapacity m cp cMin T :=
  lt_of_lt_of_le (mul_pos hm hcp) (le_max_left _ _)

/-- Combined positivity criterion for `C_virt(T)`. -/
theorem virtualCapacity_pos {m : ℝ} {cp : ℝ → ℝ} {cMin T : ℝ}
    (h : 0 < cMin ∨ (0 < m ∧ 0 < cp T)) :
    0 < virtualCapacity m cp cMin T := by
  rcases h with hcMin | ⟨hm, hcp⟩
  · exact virtualCapacity_pos_of_cMin hcMin
  · exact virtualCapacity_pos_of_mass_cp hm hcp

/-- One signed energy-accounting step on the real fixture. -/
structure RealEnergyStep where
  enthalpyBeforeJ : ℝ
  enthalpyAfterJ : ℝ
  energyInJ : ℝ
  energyOutJ : ℝ
  conserved : enthalpyAfterJ - enthalpyBeforeJ = energyInJ - energyOutJ

/-- Single-step signed energy conservation invariant: `ΔH_real = E_in - E_out`. -/
theorem realStep_energy_conservation (s : RealEnergyStep) :
    s.enthalpyAfterJ - s.enthalpyBeforeJ = s.energyInJ - s.energyOutJ :=
  s.conserved

/-- Predicate that a finite trace of real energy steps is contiguous in enthalpy. -/
def ContiguousTrace : List RealEnergyStep → Prop
  | [] => True
  | [_] => True
  | s₁ :: s₂ :: rest => s₁.enthalpyAfterJ = s₂.enthalpyBeforeJ ∧ ContiguousTrace (s₂ :: rest)

/-- Total energy input summed over a list of steps. -/
def totalEnergyIn (steps : List RealEnergyStep) : ℝ :=
  (steps.map (·.energyInJ)).sum

/-- Total energy output summed over a list of steps. -/
def totalEnergyOut (steps : List RealEnergyStep) : ℝ :=
  (steps.map (·.energyOutJ)).sum

/-- Signed energy conservation across arbitrary composition of contiguous real steps. -/
theorem realTrace_energy_conservation :
    ∀ (steps : List RealEnergyStep) (h0 hn : ℝ),
      ContiguousTrace steps →
      (match steps.head? with | none => h0 = hn | some s => s.enthalpyBeforeJ = h0) →
      (match steps.getLast? with | none => True | some s => s.enthalpyAfterJ = hn) →
      hn - h0 = totalEnergyIn steps - totalEnergyOut steps
  | [], h0, hn, _, hhead, _ => by
      simp only [List.head?_nil] at hhead
      simp [totalEnergyIn, totalEnergyOut, hhead]
  | [s], h0, hn, _, hhead, hlast => by
      simp only [List.head?_cons] at hhead
      simp only [List.getLast?_singleton] at hlast
      simp only [totalEnergyIn, totalEnergyOut, List.map_cons, List.map_nil, List.sum_cons,
        List.sum_nil, add_zero]
      rw [← hhead, ← hlast]
      exact s.conserved
  | s₁ :: s₂ :: rest, h0, hn, hcont, hhead, hlast => by
      obtain ⟨hlink, hcontRest⟩ := hcont
      simp only [List.head?_cons] at hhead
      have hlastRest :
          match (s₂ :: rest).getLast? with | none => True | some s => s.enthalpyAfterJ = hn := by
        simpa [List.getLast?_cons_cons] using hlast
      have ih := realTrace_energy_conservation (s₂ :: rest) s₂.enthalpyBeforeJ hn
        hcontRest rfl hlastRest
      have hs1 : s₁.enthalpyAfterJ - s₁.enthalpyBeforeJ = s₁.energyInJ - s₁.energyOutJ :=
        s₁.conserved
      simp only [totalEnergyIn, totalEnergyOut, List.map_cons, List.sum_cons] at ih ⊢
      linarith

/-- Composing two adjacent energy steps yields one composite step conserving signed energy. -/
def composeSteps (s₁ s₂ : RealEnergyStep) (hlink : s₁.enthalpyAfterJ = s₂.enthalpyBeforeJ) :
    RealEnergyStep where
  enthalpyBeforeJ := s₁.enthalpyBeforeJ
  enthalpyAfterJ := s₂.enthalpyAfterJ
  energyInJ := s₁.energyInJ + s₂.energyInJ
  energyOutJ := s₁.energyOutJ + s₂.energyOutJ
  conserved := by
    have h1 := s₁.conserved
    have h2 := s₂.conserved
    linarith

/-- Bounded heater actuator envelope: `0 ≤ P_h ≤ P_env`. -/
def HeaterEnvelopeBounded (pHeater pEnv : ℝ) : Prop :=
  0 ≤ pHeater ∧ pHeater ≤ pEnv

/-- Clamped heater power inside `[0, max 0 pEnv]`. -/
def clampHeater (pEnv pCmd : ℝ) : ℝ :=
  min (max 0 pEnv) (max 0 pCmd)

theorem clampHeater_bounded {pEnv : ℝ} (hpEnv : 0 ≤ pEnv) (pCmd : ℝ) :
    HeaterEnvelopeBounded (clampHeater pEnv pCmd) pEnv := by
  unfold HeaterEnvelopeBounded clampHeater
  rw [max_eq_right hpEnv]
  exact ⟨le_min hpEnv (le_max_left _ _), min_le_left _ _⟩

/-- Instantaneous cooling speed `r = -dT/dt = (Q_2 - B - P_h) / C_real` (positive when cooling). -/
def coolingRate (q2 b pHeater cReal : ℝ) : ℝ :=
  (q2 - b - pHeater) / cReal

/-- Free-cooldown speed (`P_h = 0`) under identical cryocooler and background load `Q_2 - B`. -/
def freeCoolingRate (q2 b cReal : ℝ) : ℝ :=
  coolingRate q2 b 0 cReal

/-- Unipolar heater cooling-speed bound: with `C_real > 0` and `P_h ≥ 0`, applied heating can
    only reduce or reverse the cooling rate; it can never exceed the free-cooldown rate under
    identical `Q_2 - B`. -/
theorem unipolar_cooling_speed_bound {q2 b pHeater cReal : ℝ}
    (hc : 0 < cReal) (hp : 0 ≤ pHeater) :
    coolingRate q2 b pHeater cReal ≤ freeCoolingRate q2 b cReal := by
  unfold coolingRate freeCoolingRate
  apply div_le_div_of_nonneg_right _ hc.le
  linarith

/-- Equivalent temperature-derivative form: `dT/dt` with heater `P_h ≥ 0` is at least
    the free-cooldown `dT/dt` under identical `Q_2 - B`. -/
theorem unipolar_dTdt_lower_bound {q2 b pHeater cReal : ℝ}
    (hc : 0 < cReal) (hp : 0 ≤ pHeater) :
    (b - q2) / cReal ≤ (pHeater + b - q2) / cReal := by
  apply div_le_div_of_nonneg_right _ hc.le
  linarith

/-- Bounded cooling-speed corridor under bounded heater envelope `0 ≤ P_h ≤ P_env`. -/
theorem cooling_speed_corridor {q2 b pHeater pEnv cReal : ℝ}
    (hc : 0 < cReal) (hb : HeaterEnvelopeBounded pHeater pEnv) :
    coolingRate q2 b pEnv cReal ≤ coolingRate q2 b pHeater cReal ∧
      coolingRate q2 b pHeater cReal ≤ freeCoolingRate q2 b cReal := by
  constructor
  · unfold coolingRate
    apply div_le_div_of_nonneg_right _ hc.le
    linarith [hb.2]
  · exact unipolar_cooling_speed_bound hc hb.1

/-- Real fixture step preserves positive heat capacity when `C_real > 0`, independently of
    the virtual body's `C_min` floor. -/
theorem real_and_virtual_capacities_positive
    {rs : RealFixtureState} {vs : VirtualBodyState} {cp : ℝ → ℝ}
    (hReal : 0 < rs.capacityJPerK)
    (hVirt : 0 < vs.cMinJPerK ∨ (0 < vs.massKg ∧ 0 < cp vs.tempK)) :
    0 < rs.capacityJPerK ∧ 0 < virtualCapacity vs.massKg cp vs.cMinJPerK vs.tempK :=
  ⟨hReal, virtualCapacity_pos hVirt⟩

/-! ### Total balance boundary cancellation (Joint Assembly Addendum M5) -/

/-- Total net cooling power over a window of duration `L`:
    `N = (E_h - ΔH_obj - ΔH_2) / L`. -/
def netCoolingPower (eH dHObj dH2 L : ℝ) : ℝ :=
  (eH - dHObj - dH2) / L

/-- Total balance boundary cancellation: when the object balance is
    `ΔH_obj = E_h + E_B_obj - E_qc` and the Stage-2 balance is
    `ΔH_2 = E_qc + E_B_2 - E_Q2`, the internal contact-exchange energy `E_qc`
    cancels identically in `E_h - ΔH_obj - ΔH_2 = E_Q2 - E_B_obj - E_B_2`. -/
theorem total_balance_contact_cancellation
    (eH eBObj eB2 eQc eQ2 dHObj dH2 : ℝ)
    (hObj : dHObj = eH + eBObj - eQc)
    (hStage2 : dH2 = eQc + eB2 - eQ2) :
    eH - dHObj - dH2 = eQ2 - eBObj - eB2 := by
  linarith

/-- Window-averaged net cooling power `N = (E_h - ΔH_obj - ΔH_2) / L` is algebraically
    independent of the internal contact energy `E_qc`. -/
theorem net_cooling_power_contact_cancellation
    (eH eBObj eB2 eQc eQ2 dHObj dH2 L : ℝ)
    (hObj : dHObj = eH + eBObj - eQc)
    (hStage2 : dH2 = eQc + eB2 - eQ2) :
    netCoolingPower eH dHObj dH2 L = (eQ2 - eBObj - eB2) / L := by
  unfold netCoolingPower
  rw [total_balance_contact_cancellation eH eBObj eB2 eQc eQ2 dHObj dH2 hObj hStage2]

/-- Explicit separation of `Q_2` from `N` via background heat loads (`Q_2 = N + B_obj + B_2`),
    with zero direct `E_qc` term. -/
theorem q2_from_net_cooling_power
    (eH eBObj eB2 eQc eQ2 dHObj dH2 L : ℝ)
    (hL : L ≠ 0)
    (hObj : dHObj = eH + eBObj - eQc)
    (hStage2 : dH2 = eQc + eB2 - eQ2) :
    eQ2 / L = netCoolingPower eH dHObj dH2 L + eBObj / L + eB2 / L := by
  rw [net_cooling_power_contact_cancellation eH eBObj eB2 eQc eQ2 dHObj dH2 L hObj hStage2]
  field_simp [hL]
  ring

end

end CVTL.AdaptiveOED.ThermalState
