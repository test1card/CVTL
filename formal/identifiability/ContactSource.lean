import ContactSlope

namespace CVTL.Identifiability.ContactSlope
noncomputable section
open Set

def contactFeature (O S : ℝ) := ((O+S)/2)/8 * (O-S)
def coolingFeature (j : Bool) (t S : ℝ) := (64+ramp j*t-48+S^2-64)/16
/-- The additive log-centering constant has no effect after subtracting equilibrium. -/
def equilibrium (α center S : ℝ) := 2*α*Real.log S + center
def rawObject (j a : Bool) (O S : ℝ) := heater j + bg a - gain a*contactFeature O S
def rawStage (j a : Bool) (φ t O S w : ℝ) :=
  gain a*contactFeature O S + 1/8 - scale a*coolingFeature j t S - φ*w

def centered (α center init : ℝ) (O S z : ℝ → ℝ) (t : ℝ) : Fin 3 → ℝ :=
  ![(O t)^2-init^2,(S t)^2-64,z t-equilibrium α center (S t)]

theorem start (α center init : ℝ) (O S z : ℝ → ℝ) (o0 : O 0 = init) (s0 : S 0 = 8)
    (zeq : z 0 = equilibrium α center 8) : ∀ i, centered α center init O S z 0 i = 0 := by
  intro i
  fin_cases i <;> norm_num [centered,o0,s0,zeq]

theorem reduction (j a : Bool) (φ t init O S w : ℝ) :
    let c := (init^2-64)/16
    let x := O^2-init^2
    let y := S^2-64
    rawObject j a O S = net0 j a c - gain a*((x-y)/16) ∧
    rawStage j a φ t O S w = stage j a c φ t x y w := by
  dsimp only [rawObject,rawStage,contactFeature,coolingFeature,net0,stage,stage0,departure]
  constructor <;> ring

/-- On the material support c_p(T)=T, the raw enthalpy equations have
temperature rates rawObject/(m*O), rawStage/S. This lemma derives each
transformed coordinate rate, including the derivative of the equilibrium map. -/
theorem source_derivative (j a : Bool) (φ invTau α center init : ℝ) (O S z : ℝ → ℝ) (t : ℝ)
    (oPos : 0 < O t) (sPos : 0 < S t)
    (od : HasDerivAt O (rawObject j a (O t) (S t)/(mass a*O t)) t)
    (sd : HasDerivAt S (rawStage j a φ t (O t) (S t) (z t-equilibrium α center (S t))/(S t)) t)
    (zd : HasDerivAt z (-invTau*(z t-equilibrium α center (S t))) t) :
    let c := (init^2-64)/16
    let u := centered α center init O S z
    ∀ i, HasDerivAt (fun s => u s i) (field j a c φ invTau α t (u t) i) t := by
  dsimp only
  let w := z t-equilibrium α center (S t)
  have R := reduction j a φ t init (O t) (S t) w
  dsimp only at R
  have pm : 0 < mass a := by cases a <;> norm_num [mass]
  have rs : rawStage j a φ t (O t) (S t) (z t-equilibrium α center (S t)) =
      stage j a ((init^2-64)/16) φ t ((O t)^2-init^2) ((S t)^2-64) w := R.2
  intro i
  fin_cases i
  · apply ((od.pow 2).sub_const (init^2)).congr_deriv
    change _ = 2*(net0 j a ((init^2-64)/16) - gain a*(((O t)^2-init^2-((S t)^2-64))/16))/mass a
    rw [← R.1]
    field_simp
    ring
  · apply ((sd.pow 2).sub_const 64).congr_deriv
    change _ = 2*stage j a ((init^2-64)/16) φ t ((O t)^2-init^2) ((S t)^2-64) w
    rw [← rs]
    field_simp
    ring
  · have eqDer := (((Real.hasDerivAt_log sPos.ne').comp t sd).const_mul (2*α)).add_const center
    apply (zd.sub eqDer).congr_deriv
    change _ = -invTau*w - α*(2*stage j a ((init^2-64)/16) φ t ((O t)^2-init^2) ((S t)^2-64) w)/(64+((S t)^2-64))
    rw [← rs]
    dsimp only [w]
    field_simp
    ring

/-- If the enthalpy paths are given directly, positive temperatures and local
calorimetry J(T)=m*(T²−16)/2 give the raw rates above by differentiation. -/
theorem cp_temperature_derivative {T : ℝ → ℝ} {m q t : ℝ} (mPos : 0 < m) (tPos : 0 < T t)
    (regular : DifferentiableAt ℝ T t)
    (balance : HasDerivAt (fun s => m*((T s)^2-16)/2) q t) :
    HasDerivAt T (q/(m*T t)) t := by
  have d := ((((regular.hasDerivAt.pow 2).sub_const 16).const_mul m).div_const 2).unique balance
  apply regular.hasDerivAt.congr_deriv
  rw [eq_div_iff (mul_pos mPos tPos).ne']
  norm_num at d
  linarith

/-- Both material tables cover the reconstructed temperatures throughout the tube. -/
theorem material_support (j : Bool) {c init O S : ℝ} (cl : |c-target j| ≤ 1/1024)
    (start : c=(init^2-64)/16) (op : 0 ≤ O) (sp : 0 ≤ S)
    (x : |O^2-init^2| ≤ 1/4) (y : |S^2-64| ≤ 1/2) :
    O ∈ Icc (4:ℝ) 16 ∧ S ∈ Icc (4:ℝ) 16 := by
  have cr : 1 ≤ c ∧ c ≤ 3 := by
    obtain ⟨cl,cu⟩ := abs_le.mp cl
    cases j <;> norm_num [target] at cl cu <;> constructor <;> linarith
  obtain ⟨ol,ou⟩ := abs_le.mp x
  obtain ⟨sl,su⟩ := abs_le.mp y
  have inRange (v : ℝ) (pos : 0 ≤ v) (lo : 16 ≤ v^2) (hi : v^2 ≤ 256) : v ∈ Icc (4:ℝ) 16 := by
    exact ⟨(sq_le_sq₀ (by norm_num) pos).mp (by norm_num; exact lo),
      (sq_le_sq₀ pos (by norm_num)).mp (by norm_num; exact hi)⟩
  exact ⟨inRange O op (by linarith [cr.1]) (by linarith [cr.2]),inRange S sp (by linarith) (by linarith)⟩

/-- Composition of the physical real temperature/log-lag equations, the first-exit
estimate, and the change in the stage slope. Applies on every existing supported
solution segment, uniformly up to one eighth of a second. -/
theorem program_curvature (j a : Bool) {φ invTau α center init c H : ℝ}
    (cl : |c-target j| ≤ 1/1024) (startC : c=(init^2-64)/16)
    (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2) (hH : H ≤ 1/8)
    (O S z : ℝ → ℝ) (o0 : O 0 = init) (s0 : S 0 = 8) (zeq : z 0 = equilibrium α center 8)
    (op : ∀ t ∈ Icc 0 H, 0 < O t) (sp : ∀ t ∈ Icc 0 H, 0 < S t)
    (co : ContinuousOn O (Icc 0 H)) (cs : ContinuousOn S (Icc 0 H)) (cz : ContinuousOn z (Icc 0 H))
    (od : ∀ t ∈ Ioo 0 H, HasDerivAt O (rawObject j a (O t) (S t)/(mass a*O t)) t)
    (sd : ∀ t ∈ Ioo 0 H, HasDerivAt S
      (rawStage j a φ t (O t) (S t) (z t-equilibrium α center (S t))/(S t)) t)
    (zd : ∀ t ∈ Ioo 0 H, HasDerivAt z (-invTau*(z t-equilibrium α center (S t))) t) :
    ∀ t ∈ Icc 0 H,
      O t ∈ Icc (4:ℝ) 16 ∧ S t ∈ Icc (4:ℝ) 16 ∧
      |rawStage j a φ t (O t) (S t) (z t-equilibrium α center (S t))/S t - stage0 a c/8| ≤
        curvature j*t := by
  subst c
  let u := centered α center init O S z
  have cont (i : Fin 3) : ContinuousOn (fun t => u t i) (Icc 0 H) := by
    fin_cases i
    · exact (co.pow 2).sub continuousOn_const
    · exact (cs.pow 2).sub continuousOn_const
    · exact cz.sub ((continuousOn_const.mul (cs.log (fun t ht => (sp t ht).ne'))).add continuousOn_const)
  have rhs t (ht : t ∈ Ioo 0 H) := source_derivative j a φ invTau α center init O S z t
    (op t ⟨ht.1.le,ht.2.le⟩) (sp t ⟨ht.1.le,ht.2.le⟩) (od t ht) (sd t ht) (zd t ht)
  have bounds := tube j a cl ph tau log hH u (start _ _ _ _ _ _ o0 s0 zeq) cont rhs
  intro t ht
  have h := bounds t ht
  have ys : S t ^ 2 = 64 + u t 1 := by change _ = 64+((S t)^2-64); ring
  obtain ⟨ho,hs⟩ := material_support j cl rfl (op t ht).le (sp t ht).le (h 0).1.le (h 1).1.le
  refine ⟨ho,hs,?_⟩
  rw [(reduction j a φ t init (O t) (S t) _).2]
  exact slope j a cl ph ht.1 (h 1).1.le (h 0).2 (h 1).2 (h 2).2 (sp t ht).le ys

end
end CVTL.Identifiability.ContactSlope
