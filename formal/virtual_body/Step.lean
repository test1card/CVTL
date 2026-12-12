import Mathlib.Topology.Order.Lattice
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.Linarith

/-!
Real-arithmetic model of the finite-input path of the CryoDAQ2 plugin's
`VirtualBody::step_bounded` in plugin/src/physics.rs:353–405. The caller
supplies the effective enthalpy function (J), bridge flow (W) and old state.
NaN, infinities, binary64 signs and the numerical evaluation of these functions
are outside this model. Branch order, clamps, and the 48 iterations
below follow the source.
-/

namespace CVTL.VirtualBody

open Set
noncomputable section

def clamp (lo hi x : ℝ) : ℝ := min hi (max lo x)

structure Input where
  enthalpy : ℝ → ℝ
  bridge : ℝ → ℝ → ℝ
  port : ℝ
  oldT : ℝ
  oldH : ℝ
  power : ℝ
  dt : ℝ
  qMin : ℝ
  qMax : ℝ

namespace Input

def flow (s : Input) (t : ℝ) : ℝ :=
  clamp (min s.qMin s.qMax) s.qMax (s.bridge t (clamp 2 320 s.port))

def residual (s : Input) (t : ℝ) : ℝ :=
  s.enthalpy t - s.oldH - s.dt * (s.power - s.flow t)

def storedH (s : Input) (t : ℝ) : ℝ := clamp 0 (s.enthalpy 320) (s.enthalpy t)

def balancedFlow (s : Input) (t : ℝ) : ℝ := s.power - (s.storedH t - s.oldH) / s.dt

theorem flow_bounds (s : Input) (t : ℝ) :
    s.flow t ∈ Icc (min s.qMin s.qMax) s.qMax :=
  ⟨le_min (min_le_right _ _) (le_max_left _ _), min_le_left _ _⟩

theorem residual_strictMono {s : Input} (dt : 0 < s.dt)
    (hH : StrictMonoOn s.enthalpy (Icc 2 320))
    (hQ : MonotoneOn (fun t => s.bridge t (clamp 2 320 s.port)) (Icc 2 320)) :
    StrictMonoOn s.residual (Icc 2 320) := by
  intro u hu v hv huv
  have hflow : s.flow u ≤ s.flow v := min_le_min_left _ (max_le_max_left _ (hQ hu hv huv.le))
  have h := mul_le_mul_of_nonneg_left hflow dt.le
  unfold residual
  linarith only [h, hH hu hv huv]

theorem residual_continuous {s : Input} (hH : ContinuousOn s.enthalpy (Icc 2 320))
    (hQ : ContinuousOn (fun t => s.bridge t (clamp 2 320 s.port)) (Icc 2 320)) :
    ContinuousOn s.residual (Icc 2 320) := by
  exact (hH.sub continuousOn_const).sub (continuousOn_const.mul
    (continuousOn_const.sub (continuousOn_const.inf (continuousOn_const.sup hQ))))

theorem unique_root {s : Input} (hc : ContinuousOn s.residual (Icc 2 320))
    (hm : StrictMonoOn s.residual (Icc 2 320))
    (hlo : s.residual 2 ≤ 0) (hhi : 0 ≤ s.residual 320) :
    ∃! t, t ∈ Icc (2 : ℝ) 320 ∧ s.residual t = 0 := by
  obtain ⟨t, ht, hzero⟩ := intermediate_value_Icc (by norm_num : (2 : ℝ) ≤ 320) hc ⟨hlo, hhi⟩
  exact ⟨t, ⟨ht, hzero⟩, fun u hu => hm.injOn hu.1 ht (hu.2.trans hzero.symm)⟩

theorem storedH_eq {s : Input} {t : ℝ} (h : s.enthalpy t ∈ Icc 0 (s.enthalpy 320)) :
    s.storedH t = s.enthalpy t := by simp [storedH, clamp, h.1, h.2]

theorem enthalpy_in_range {s : Input} {t : ℝ} (ht : t ∈ Icc (2 : ℝ) 320)
    (hH : MonotoneOn s.enthalpy (Icc 2 320)) (h0 : 0 ≤ s.enthalpy 2) :
    s.enthalpy t ∈ Icc 0 (s.enthalpy 320) :=
  ⟨h0.trans (hH (by norm_num) ht ht.1), hH ht (by norm_num) ht.2⟩

/-- At any valid temperature the power discrepancy equals the signed residual
divided by the duration. Thus a temperature clamp can leave an energy slack. -/
theorem slack {s : Input} {t : ℝ} (dt : 0 < s.dt)
    (h : s.enthalpy t ∈ Icc 0 (s.enthalpy 320)) :
    s.flow t - s.balancedFlow t = s.residual t / s.dt := by
  unfold balancedFlow residual
  rw [storedH_eq h, eq_div_iff dt.ne']
  generalize he : s.enthalpy t - s.oldH = d
  have cancel := div_mul_cancel₀ d dt.ne'
  linarith only [cancel]

theorem balanced_at_root {s : Input} {t : ℝ} (dt : 0 < s.dt)
    (h : s.enthalpy t ∈ Icc 0 (s.enthalpy 320)) (hz : s.residual t = 0) :
    s.balancedFlow t = s.flow t ∧ s.balancedFlow t ∈ Icc (min s.qMin s.qMax) s.qMax := by
  have e := slack dt h
  rw [hz, zero_div] at e
  have eq := (sub_eq_zero.mp e).symm
  exact ⟨eq, eq ▸ s.flow_bounds t⟩

/-- At the two saturated ends the balanced return can be smaller (cold end)
or larger (hot end) than the locally clamped bridge flow. -/
theorem cold_slack {s : Input} (dt : 0 < s.dt) (h : s.enthalpy 2 ∈ Icc 0 (s.enthalpy 320))
    (sat : 0 ≤ s.residual 2) : s.balancedFlow 2 ≤ s.flow 2 := by
  exact sub_nonneg.mp ((slack dt h).symm ▸ div_nonneg sat dt.le)

theorem hot_slack {s : Input} (dt : 0 < s.dt) (h : 0 ≤ s.enthalpy 320)
    (sat : s.residual 320 ≤ 0) : s.flow 320 ≤ s.balancedFlow 320 := by
  have eq := slack dt (show s.enthalpy 320 ∈ Icc 0 (s.enthalpy 320) from ⟨h, le_rfl⟩)
  exact sub_nonpos.mp (eq ▸ div_nonpos_of_nonpos_of_nonneg sat dt.le)

end Input

/-- Equality moves the upper endpoint to the midpoint, just as in Rust. -/
def bracket (f : ℝ → ℝ) : ℕ → ℝ × ℝ
  | 0 => (2, 320)
  | n + 1 =>
    let (a, b) := bracket f n
    let m := (a + b)/2
    if f m < 0 then (m, b) else (a, m)

def temperature (f : ℝ → ℝ) : ℝ :=
  if 0 ≤ f 2 then 2 else if f 320 ≤ 0 then 320 else
    let (a, b) := bracket f 48
    (a + b)/2

/-- The solution stays bracketed while the exact width halves each iteration. -/
theorem bracket_root {f : ℝ → ℝ} {root : ℝ} (hm : StrictMonoOn f (Icc 2 320))
    (hr : root ∈ Icc (2 : ℝ) 320) (hz : f root = 0) (n : ℕ) :
    let (a, b) := bracket f n
    2 ≤ a ∧ a ≤ root ∧ root ≤ b ∧ b ≤ 320 ∧ b - a = 318 * (1/2 : ℝ)^n := by
  induction n with
  | zero => exact ⟨le_rfl, hr.1, hr.2, le_rfl, by norm_num⟩
  | succ n ih =>
    generalize hb : bracket f n = pair at ih
    obtain ⟨a, b⟩ := pair
    obtain ⟨ha, har, hrb, hb', width⟩ := ih
    let m := (a+b)/2
    have ham : a ≤ m := by dsimp [m]; linarith
    have hmb : m ≤ b := by dsimp [m]; linarith
    have hmemb : m ∈ Icc (2 : ℝ) 320 := ⟨ha.trans ham, hmb.trans hb'⟩
    simp only [bracket, hb, pow_succ]
    change (let result := if f m < 0 then (m,b) else (a,m)
            2 ≤ result.1 ∧ result.1 ≤ root ∧ root ≤ result.2 ∧ result.2 ≤ 320 ∧
              result.2-result.1 = 318*((1/2 : ℝ)^n*(1/2)))
    split
    · rename_i hneg
      have hmr : m ≤ root := by
        by_contra! h
        have := hm hr hmemb h
        linarith
      exact ⟨hmemb.1, hmr, hrb, hb', by dsimp [m]; linarith⟩
    · rename_i hnonneg
      have hrm : root ≤ m := by
        by_contra! h
        have := hm hmemb hr h
        linarith
      exact ⟨ha, har, hrm, hmemb.2, by dsimp [m]; linarith⟩

/-- Exact absolute temperature error in kelvins for the bracketed branch. -/
theorem temperature48 {f : ℝ → ℝ} {root : ℝ} (hm : StrictMonoOn f (Icc 2 320))
    (hr : root ∈ Icc (2 : ℝ) 320) (hz : f root = 0) (low : f 2 < 0) (high : 0 < f 320) :
    |temperature f - root| ≤ 318 / 2^49 := by
  have inv := bracket_root hm hr hz 48
  generalize hb : bracket f 48 = pair at inv
  obtain ⟨a, b⟩ := pair
  obtain ⟨_, har, hrb, _, width⟩ := inv
  simp only [temperature, not_le.mpr low, not_le.mpr high, ite_false, hb]
  apply abs_le.mpr
  constructor <;> norm_num at width ⊢ <;> linarith

structure Result where
  temp : ℝ
  enthalpy : ℝ
  flow : ℝ

def idle (s : Input) : Prop :=
  s.dt ≤ 0 ∨ (min s.qMin s.qMax = 0 ∧ s.qMax = 0 ∧ s.power = 0)

noncomputable def step (s : Input) : Result := by
  classical
  exact if idle s then ⟨s.oldT, s.oldH, s.flow s.oldT⟩ else
    let t := temperature s.residual
    ⟨t, s.storedH t, s.balancedFlow t⟩

/-- The active real step conserves the stored enthalpy even at saturation. -/
theorem step_balance {s : Input} (dt : 0 < s.dt) (active : ¬ idle s) :
    (step s).enthalpy - s.oldH = s.dt * (s.power - (step s).flow) := by
  simp only [step, ite_eq_right active, Input.balancedFlow, sub_sub_cancel]
  rw [mul_comm, div_mul_cancel₀ _ dt.ne']

theorem hot_exceeds_cap {s : Input} (dt : 0 < s.dt) (h : 0 ≤ s.enthalpy 320)
    (hold : s.oldH = s.enthalpy 320) (hp : s.qMax < s.power) (active : ¬ idle s)
    (low : s.residual 2 < 0) : (step s).temp = 320 ∧ (step s).flow > s.qMax := by
  have high : s.residual 320 ≤ 0 := by
    have := (s.flow_bounds 320).2.trans hp.le
    simp only [Input.residual, hold, sub_self, zero_sub, neg_nonpos]
    exact mul_nonneg dt.le (sub_nonneg.mpr this)
  simp [step, active, temperature, not_le.mpr low, high, Input.balancedFlow,
    Input.storedH_eq (show s.enthalpy 320 ∈ Icc 0 (s.enthalpy 320) from ⟨h, le_rfl⟩), hold, hp]

theorem cold_below_floor {s : Input} (dt : 0 < s.dt)
    (h : s.enthalpy 2 ∈ Icc 0 (s.enthalpy 320)) (hold : s.oldH = s.enthalpy 2)
    (hp : s.power < min s.qMin s.qMax) (active : ¬ idle s) :
    (step s).temp = 2 ∧ (step s).flow < min s.qMin s.qMax := by
  have low : 0 ≤ s.residual 2 := by
    have := hp.le.trans (s.flow_bounds 2).1
    simp only [Input.residual, hold, sub_self, zero_sub, Left.nonneg_neg_iff]
    exact mul_nonpos_of_nonneg_of_nonpos dt.le (sub_nonpos.mpr this)
  simp [step, active, temperature, low, Input.balancedFlow, Input.storedH_eq h, hold, hp]

/-- Two finite-input cases sharing H(T)=T−2 J, positive duration and positive
heat capacity. The hot state has 2 W input and a 1 W cap. The cold state
has zero input and a 1 W floor. Both return the balanced power. -/
theorem saturation_examples :
    ∃ hot cold : Input, (step hot).temp = 320 ∧ (step hot).flow > hot.qMax ∧
      (step cold).temp = 2 ∧ (step cold).flow < min cold.qMin cold.qMax := by
  let hot : Input := ⟨fun t => t-2, fun _ _ => 0, 20, 320, 318, 2, 1, 0, 1⟩
  let cold : Input := {hot with oldT := 2, oldH := 0, power := 0, qMin := 1}
  obtain ⟨hotT, hotQ⟩ := hot_exceeds_cap (s := hot) (by norm_num [hot]) (by norm_num [hot])
    (by norm_num [hot]) (by norm_num [hot]) (by norm_num [idle, hot])
    (by norm_num [Input.residual, Input.flow, clamp, hot])
  obtain ⟨coldT, coldQ⟩ := cold_below_floor (s := cold) (by norm_num [cold, hot])
    (by norm_num [cold, hot]) (by norm_num [cold, hot]) (by norm_num [cold, hot])
    (by norm_num [idle, cold, hot])
  exact ⟨hot, cold, hotT, hotQ, coldT, coldQ⟩

end
end CVTL.VirtualBody
