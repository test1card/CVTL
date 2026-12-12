import NetRemovalNonlinear

/-! A common calibration and two dynamic programs in the three-node coupled UDE.
Only fitted quantities (extra cold-node mass, contact gain, cold-node constant
background and one static cooling coefficient) differ across hypotheses. -/
namespace CVTL.Identifiability.CoupledContactGauge
noncomputable section
open CVTL.Identifiability.NetRemovalNonlinear (primitive conduction contact temperature temperature_support)

def rate (c : ℝ) := 1/2-c/8
def midFlow (c : ℝ) := c + rate c - 1/4
def hotFlow (c : ℝ) := midFlow c + rate c/2
def heater (c : ℝ) := 2*rate c - 1/4 + c

def cold (c : ℝ) := 64+16*c
def mid (c : ℝ) := cold c +16*midFlow c
def hot (c : ℝ) := mid c +16*hotFlow c

def temp (c X t : ℝ) := temperature X (8*rate c*t)
def specific (c X t : ℝ) := (X-16)/2 + rate c*t
def energy (m c X t : ℝ) := m*specific c X t

def warm (c t : ℝ) := 48+16*c-2*rate c*t
def feature (T₁ T₂ : ℝ) := (T₁-48+T₂^2-64)/16
def reference (T₁ T₂ : ℝ) := (9/8)*feature T₁ T₂ - 3/8

/-- Coordinates supplied to solve_ude: p=(m,G,1,B), ψ, common zero learned lift. -/
def mass (u : ℝ) := 1+u
def gain (u : ℝ) := 1+u/8
def background (u : ℝ) := 1/4+u/2
def staticCoef (u : ℝ) := u/8

theorem support {c t : ℝ} (hc : c ∈ Set.Icc (3/2 : ℝ) 2) (ht : t ∈ Set.Icc (0:ℝ) 8) :
    ∀ X ∈ ([hot c,mid c,cold c,64] : List ℝ), temp c X t ∈ Set.Icc (4:ℝ) 16 := by
  have rlo : 0 ≤ rate c := by unfold rate; linarith [hc.2]
  have rhi : rate c ≤ 5/16 := by unfold rate; linarith [hc.1]
  have tl := mul_nonneg rlo ht.1
  have th := mul_le_mul rhi ht.2 ht.1 (by norm_num)
  intro X hx
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  apply temperature_support
  all_goals rcases hx with rfl|rfl|rfl|rfl <;>
    (try dsimp only [hot,mid,cold,hotFlow,midFlow]) <;> unfold rate at * <;> linarith [hc.1,hc.2]

private theorem sq_temp {c X t : ℝ} (nonneg : 0 ≤ X+2*rate c*t) :
    (temp c X t)^2 = X+2*rate c*t := by
  unfold temp temperature
  rw [show X+8*rate c*t/4 = X+2*rate c*t by ring, Real.sq_sqrt nonneg]

theorem fluxes {c t : ℝ} (hc : c ∈ Set.Icc (3/2 : ℝ) 2) (ht : t ∈ Set.Icc (0:ℝ) 8) :
    conduction (temp c (hot c) t) (temp c (mid c) t) = hotFlow c ∧
    conduction (temp c (mid c) t) (temp c (cold c) t) = midFlow c ∧
    contact (temp c (cold c) t) (temp c 64 t) = c ∧
    feature (warm c t) (temp c 64 t) = c := by
  have rlo : 0 ≤ rate c := by unfold rate; linarith [hc.2]
  have nz := mul_nonneg rlo ht.1
  have hx (X : ℝ) (lo : 0 ≤ X) := sq_temp (c := c) (X := X) (t := t) (by linarith)
  have f0 := hx 64 (by norm_num)
  have f1 := hx (cold c) (by unfold cold; linarith [hc.1])
  have f2 := hx (mid c) (by unfold mid cold midFlow; linarith [hc.1,rlo])
  have f3 := hx (hot c) (by dsimp only [hot,mid,cold,hotFlow,midFlow]; linarith [hc.1,rlo])
  refine ⟨?_,?_,?_,?_⟩
  · rw [conduction, primitive, primitive, f3, f2, hot]; ring
  · rw [conduction, primitive, primitive, f2, f1, mid]; ring
  · unfold contact
    rw [show (temp c (cold c) t + temp c 64 t)/2/8*(temp c (cold c) t-temp c 64 t) =
      ((temp c (cold c) t)^2-(temp c 64 t)^2)/16 by ring, f1, f0, cold]; ring
  · rw [feature, f0, warm]; ring

theorem enthalpy_at {c X t : ℝ} (h : 0 ≤ X+2*rate c*t) :
    primitive (temp c X t) = specific c X t := by
  rw [primitive, sq_temp h, specific]; ring

private theorem energy_rate (m c X t : ℝ) : HasDerivAt (energy m c X) (m*rate c) t := by
  unfold energy specific
  convert ((((hasDerivAt_id t).const_mul (rate c)).const_add ((X-16)/2)).const_mul m) using 1 <;> simp

/-- Hot, middle, cold, and stage enthalpies each satisfy their exact production
balance on the same temperatures for every common fitted offset u. Stage mass is 1 kg.
The feature, reference cooling function, material, and forcings are common. -/
theorem solves (u : ℝ) {c t : ℝ} (hc : c ∈ Set.Icc (3/2 : ℝ) 2) (ht : t ∈ Set.Icc (0:ℝ) 8) :
    let Th := temp c (hot c) t
    let Tm := temp c (mid c) t
    let Tc := temp c (cold c) t
    let Ts := temp c 64 t
    let qc := gain u * contact Tc Ts
    let qref := reference (warm c t) Ts
    let qeff := qref + staticCoef u * feature (warm c t) Ts
    HasDerivAt (energy (1/2) c (hot c)) (heater c-conduction Th Tm) t ∧
    HasDerivAt (energy (1/2) c (mid c)) (conduction Th Tm-conduction Tm Tc) t ∧
    HasDerivAt (energy (mass u) c (cold c)) (conduction Tm Tc + background u-qc) t ∧
    HasDerivAt (energy 1 c 64) (qc+1/8-qeff) t := by
  obtain ⟨h0,h1,hc',hf⟩ := fluxes hc ht
  dsimp only
  rw [h0,h1,hc',reference,hf]
  refine ⟨(energy_rate ..).congr_deriv ?_,(energy_rate ..).congr_deriv ?_,
    (energy_rate ..).congr_deriv ?_,(energy_rate ..).congr_deriv ?_⟩ <;>
    simp only [heater,hotFlow,midFlow,background,gain,mass,staticCoef,rate] <;> ring

/-- The two public hypotheses use u=0 and u=1/4. The calibrated reference is
common; the included static correction changes the effective cooling by c/32. -/
theorem target_gap {c t : ℝ} (hc : c ∈ Set.Icc (3/2 : ℝ) 2) (ht : t ∈ Set.Icc (0:ℝ) 8) :
    let F := contact (temp c (cold c) t) (temp c 64 t)
    let T₁ := warm c t
    let T₂ := temp c 64 t
    gain (1/4)*F - gain 0*F = c/32 ∧
    (reference T₁ T₂ + staticCoef (1/4)*feature T₁ T₂) -
      (reference T₁ T₂ + staticCoef 0*feature T₁ T₂) = c/32 := by
  dsimp only
  obtain ⟨_,_,cg,fg⟩ := fluxes hc ht
  rw [cg,fg]
  constructor <;> simp only [gain,staticCoef] <;> ring

theorem mean_gap (c : ℝ) {a b : ℝ} (h : a < b) :
    ((gain (1/4)*c*b - gain (1/4)*c*a) - (gain 0*c*b - gain 0*c*a))/(b-a) = c/32 := by
  rw [div_eq_iff (sub_ne_zero.mpr h.ne')]
  unfold gain
  ring

/-- Specific enthalpy has constant derivative rate(c) in every object node
and the stage. Added fixed object masses total 1 kg, and the stage adds 1 kg.
This is the net extraction N reported by window_balance, averaged on [a,b]. -/
def netWindow (u c a b : ℝ) :=
  let dH (m X : ℝ) := energy m c X b - energy m c X a
  (heater c*(b-a) - (dH (1/2) (hot c) + dH (1/2) (mid c) + dH (mass u) (cold c)) -
    dH 1 64) / (b-a)

theorem net_gap (c : ℝ) {a b : ℝ} (h : a < b) :
    netWindow (1/4) c a b - netWindow 0 c a b = -rate c/4 := by
  dsimp only [netWindow]
  rw [← sub_div, div_eq_iff (sub_ne_zero.mpr h.ne')]
  unfold energy specific mass
  ring

/-- Integrated reference, effective cooling and contact for an exact time t.
Only the effective and contact ledgers acquire the common shift. -/
theorem ledger_rates (u : ℝ) {c t : ℝ} (hc : c ∈ Set.Icc (3/2 : ℝ) 2)
    (ht : t ∈ Set.Icc (0:ℝ) 8) :
    let Ts := temp c 64 t
    let Tc := temp c (cold c) t
    let T₁ := warm c t
    HasDerivAt (fun s : ℝ => gain u*c*s) (gain u*contact Tc Ts) t ∧
    HasDerivAt (fun s : ℝ => (9/8*c-3/8)*s) (reference T₁ Ts) t ∧
    HasDerivAt (fun s : ℝ => (9/8*c-3/8+staticCoef u*c)*s)
      (reference T₁ Ts + staticCoef u*feature T₁ Ts) t := by
  dsimp only
  obtain ⟨_,_,cg,fg⟩ := fluxes hc ht
  rw [cg,reference,fg]
  exact ⟨by simpa using (hasDerivAt_id t).const_mul (gain u*c),
    by simpa using (hasDerivAt_id t).const_mul (9/8*c-3/8),
    by simpa using (hasDerivAt_id t).const_mul (9/8*c-3/8+staticCoef u*c)⟩

end
end CVTL.Identifiability.CoupledContactGauge
