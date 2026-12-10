import ContactTube
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Positivity

namespace CVTL.Identifiability.ContactSlope
noncomputable section
open Set
open CVTL.Identifiability.ContactTube

/-- false = 1.5 K feature, true = 2 K. The second Boolean selects the shared hypothesis. -/
def target (j : Bool) : ℝ := if j then 2 else 3/2
def heater (j : Bool) : ℝ := if j then 9/4 else 15/8
def ramp (j : Bool) : ℝ := if j then -1 else -(1/2)
def mass (a : Bool) : ℝ := if a then 5/4 else 1
def gain (a : Bool) : ℝ := if a then 33/32 else 1
def bg (a : Bool) : ℝ := if a then 3/8 else 1/4
def scale (a : Bool) : ℝ := if a then 9/8 else 1
def net0 (j a : Bool) (c : ℝ) := heater j + bg a - gain a*c
def stage0 (a : Bool) (c : ℝ) := gain a*c + 1/8 - scale a

def rad : Fin 3 → ℝ := ![1/4,1/2,1/64]
def speed (j : Bool) : Fin 3 → ℝ := ![13/8,if j then 5/2 else 3/2,if j then 1/24 else 1/32]
def initialBound (j : Bool) : ℝ := if j then 145/128 else 81/128
def curvature (j : Bool) : ℝ := if j then 3/40 else 1/20

def departure (j a : Bool) (φ t x y w : ℝ) :=
  gain a *((x-y)/16) - scale a *((ramp j*t+y)/16) - φ*w
def dx (j a : Bool) (c x y : ℝ) := 2*(net0 j a c - gain a*((x-y)/16))/mass a
def stage (j a : Bool) (c φ t x y w : ℝ) := stage0 a c + departure j a φ t x y w
def dy (j a : Bool) (c φ t x y w : ℝ) := 2*stage j a c φ t x y w
/-- invTau=exp(-log_tau), α=1/(log(300)-log(4)), with room for rounded input constants. -/
def dw (invTau α y w ydot : ℝ) := -invTau*w - α*ydot/(64+y)

theorem initial_rates (j a : Bool) {c : ℝ} (close : |c-target j| ≤ 1/1024) :
    |net0 j a c| ≤ 3/4 ∧ |stage0 a c| ≤ initialBound j := by
  rcases abs_le.mp close with ⟨cl,cu⟩
  cases j <;> cases a <;> simp only [target,net0,stage0,heater,bg,gain,scale,initialBound,ite_true,ite_false,
    Bool.false_eq_true] at * <;> constructor <;> apply abs_le.mpr <;> constructor <;> linarith

private theorem coefficients (a : Bool) :
    |gain a| ≤ 33/32 ∧ |scale a| ≤ 9/8 ∧ 1 ≤ mass a := by
  cases a <;> norm_num [gain,scale,mass]

theorem departure_le (j a : Bool) {φ : ℝ} (ph : |φ| ≤ 1) (t x y w : ℝ) :
    |departure j a φ t x y w| ≤
      (33/32) * ((|x|+|y|)/16) + (9/8) * ((|ramp j| * |t|+|y|)/16) + |w| := by
  obtain ⟨g,b,_⟩ := coefficients a
  unfold departure
  apply (abs_sub ..).trans
  apply add_le_add
  · apply (abs_sub ..).trans
    rw [abs_mul,abs_mul,abs_div,abs_div,abs_of_pos (by norm_num : (0:ℝ)<16)]
    apply add_le_add
    · exact mul_le_mul g (div_le_div_of_nonneg_right (abs_sub ..) (by norm_num)) (by positivity) (by norm_num)
    · apply mul_le_mul b _ (by positivity) (by norm_num)
      apply div_le_div_of_nonneg_right _ (by norm_num)
      simpa only [abs_mul] using abs_add_le (ramp j*t) y
  · rw [abs_mul]
    simpa using mul_le_mul_of_nonneg_right ph (abs_nonneg w)

theorem local_speeds (j a : Bool) {c φ invTau α t x y w : ℝ}
    (cl : |c-target j| ≤ 1/1024) (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2)
    (ht : |t| ≤ 1/8) (hx : |x| ≤ 1/4) (hy : |y| ≤ 1/2) (hw : |w| ≤ 1/64) :
    |dx j a c x y| ≤ speed j 0 ∧ |dy j a c φ t x y w| ≤ speed j 1 ∧
    |dw invTau α y w (dy j a c φ t x y w)| ≤ speed j 2 := by
  obtain ⟨n,s⟩ := initial_rates j a cl
  obtain ⟨g,b,m⟩ := coefficients a
  have d := departure_le j a ph t x y w
  have mx : |gain a*((x-y)/16)| ≤ (33/32)*((1/4+1/2)/16) := by
    rw [abs_mul,abs_div,abs_of_pos (by norm_num : (0:ℝ)<16)]
    apply mul_le_mul g _ (by positivity) (by norm_num)
    exact div_le_div_of_nonneg_right ((abs_sub ..).trans (add_le_add hx hy)) (by norm_num)
  have vx : |dx j a c x y| ≤ 13/8 := by
    rw [dx,abs_div,abs_of_pos (by linarith : 0 < mass a),div_le_iff₀ (by linarith), abs_mul]
    have h := (abs_sub (net0 j a c) _).trans (add_le_add n mx)
    norm_num at h ⊢
    linarith
  have da := abs_add_le (stage0 a c) (departure j a φ t x y w)
  have vy : |dy j a c φ t x y w| ≤ speed j 1 := by
    unfold dy stage
    rw [abs_mul]
    cases j <;> norm_num [initialBound,ramp,speed] at d s ⊢ <;> linarith
  refine ⟨vx,vy,?_⟩
  have yl := (abs_le.mp hy).1
  have yPos : 0 < 64+y := by linarith
  have wz : |invTau*w| ≤ 1/64 := by rw [abs_mul]; simpa using mul_le_mul tau hw (abs_nonneg _) (by norm_num)
  have term : |α * dy j a c φ t x y w| ≤ (1/2) * speed j 1 := by
    rw [abs_mul]
    exact mul_le_mul log vy (abs_nonneg _) (by norm_num)
  have ypos : (127/2 : ℝ) ≤ 64+y := by linarith
  unfold dw
  apply (abs_sub ..).trans
  rw [neg_mul, abs_neg,abs_div,abs_of_pos yPos]
  have den := div_le_div_of_nonneg_right term yPos.le
  have ref : |α * dy j a c φ t x y w|/(64+y) ≤ ((1/2)*speed j 1)/(127/2) :=
    den.trans (div_le_div_of_nonneg_left (by cases j <;> norm_num [speed]) (by norm_num) ypos)
  cases j <;> norm_num [speed] at ref wz ⊢ <;> linarith

def field (j a : Bool) (c φ invTau α t : ℝ) (u : Fin 3 → ℝ) : Fin 3 → ℝ :=
  let v := dy j a c φ t (u 0) (u 1) (u 2)
  ![dx j a c (u 0) (u 1),v,dw invTau α (u 1) (u 2) v]

/-- Every solution starting at its physical initial values remains inside the
box. The absolute displacements on [0,t] satisfy the stronger v_i*t bounds. -/
theorem tube (j a : Bool) {c φ invTau α H : ℝ} (cl : |c-target j| ≤ 1/1024)
    (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2) (hH : H ≤ 1/8)
    (u : ℝ → Fin 3 → ℝ) (zero : ∀ i, u 0 i = 0)
    (cont : ∀ i, ContinuousOn (fun t => u t i) (Icc 0 H))
    (ode : ∀ t ∈ Ioo 0 H, ∀ i, HasDerivAt (fun s => u s i)
      (field j a c φ invTau α t (u t) i) t) :
    ∀ t ∈ Icc 0 H, ∀ i, |u t i| < rad i ∧ |u t i| ≤ speed j i*t := by
  let d := fun i t => field j a c φ invTau α t (u t) i
  have speeds t (ht : t ∈ Ioo 0 H) (box : ∀ i, |u t i| ≤ rad i) (i : Fin 3) : |d i t| ≤ speed j i := by
    obtain ⟨x,y,w⟩ := local_speeds j a cl ph tau log
      ((abs_of_nonneg ht.1.le) ▸ (ht.2.le.trans hH)) (box 0) (box 1) (box 2)
    fin_cases i
    · exact x
    · exact y
    · exact w
  have cap (i : Fin 3) : speed j i*H < rad i := by
    cases j <;> fin_cases i <;> norm_num [speed,rad] <;> linarith
  have bound := first_exit (fun i t => u t i) d rad (speed j) zero cont
    (fun i t h => ode t h i) (fun i => by cases j <;> fin_cases i <;> norm_num [speed]) cap speeds
  intro t ht i
  refine ⟨bound t ht i,growth _ (d i) ht.1 (zero i) ((cont i).mono (Icc_subset_Icc_right ht.2)) ?_ ?_⟩
  · intro s hs
    exact ode s ⟨hs.1,hs.2.trans_le ht.2⟩ i
  · intro s hs
    have mem : s ∈ Ioo 0 H := ⟨hs.1,hs.2.trans_le ht.2⟩
    exact speeds s mem (fun k => (bound s ⟨mem.1.le,mem.2.le⟩ k).le) i

private theorem to_temperature {T y f f0 δ t v e S : ℝ}
    (T0 : 63/8 ≤ T) (square : T^2 = 64+y) (yd : |y| ≤ v*t)
    (force : f = f0+δ) (df : |δ| ≤ e*t) (s0 : |f0| ≤ S) (sNon : 0 ≤ S) :
    |f/T-f0/8| ≤ ((8/63)*e + S*v/960)*t := by
  have pos : 0 < T := by linarith
  have plus : 0 < T+8 := by linarith
  have ident : f/T-f0/8 = δ/T - f0*y/(8*T*(T+8)) := by
    rw [force, show y = (T-8)*(T+8) by nlinarith]
    field_simp
    ring
  have Tlow : (960:ℝ) ≤ 8*T*(T+8) := by
    have h := mul_le_mul T0 (by linarith : 63/8+8 ≤ T+8) (by norm_num) pos.le
    linarith
  have p8 : 0 < 8*T*(T+8) := by positivity
  have dn := div_le_div_of_nonneg_left (abs_nonneg δ) (show (0:ℝ)<63/8 by norm_num) T0
  have d2 := div_le_div_of_nonneg_left (abs_nonneg (f0*y)) (show (0:ℝ)<960 by norm_num) Tlow
  have dn' := div_le_div_of_nonneg_right df (show (0:ℝ)≤63/8 by norm_num)
  have dn2 := div_le_div_of_nonneg_right (mul_le_mul s0 yd (abs_nonneg _) sNon) (show (0:ℝ)≤960 by norm_num)
  rw [ident]
  apply (abs_sub ..).trans
  rw [abs_div,abs_div,abs_of_pos pos,abs_of_pos p8,abs_mul] at *
  nlinarith only [dn,dn',d2,dn2]

/-- The two short-time K/s² bounds are 1/20 (program A) and 3/40 (program B).
The initial contact feature c uses the actual initial object temperature. -/
theorem slope (j a : Bool) {c φ t x y w T : ℝ} (cl : |c-target j| ≤ 1/1024)
    (ph : |φ| ≤ 1) (ht : 0 ≤ t) (hy0 : |y| ≤ 1/2)
    (hx : |x| ≤ speed j 0*t) (hy : |y| ≤ speed j 1*t) (hw : |w| ≤ speed j 2*t)
    (pos : 0 ≤ T) (square : T^2 = 64+y) :
    |stage j a c φ t x y w/T - stage0 a c/8| ≤ curvature j*t := by
  have Tlow : 63/8 ≤ T := by
    by_contra! h
    have p := mul_pos (sub_pos.mpr h) (by linarith : 0 < 63/8 + T)
    nlinarith only [square,(abs_le.mp hy0).1,p]
  let e := (33/32)*((speed j 0 + speed j 1)/16) +
    (9/8)*((|ramp j| + speed j 1)/16) + speed j 2
  have dep := departure_le j a ph t x y w
  rw [abs_of_nonneg ht] at dep
  have db : |departure j a φ t x y w| ≤ e*t := by
    dsimp only [e]
    cases j <;> norm_num [speed,ramp] at dep hx hy hw ⊢ <;> linarith
  have bound := to_temperature Tlow square hy (show stage j a c φ t x y w = _ from rfl) db
    (initial_rates j a cl).2 (by cases j <;> norm_num [initialBound])
  apply bound.trans
  apply mul_le_mul_of_nonneg_right _ ht
  cases j <;> norm_num [e,speed,ramp,initialBound,curvature]

end
end CVTL.Identifiability.ContactSlope
