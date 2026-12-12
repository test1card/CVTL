import ContactFieldIVP
import ContactSource
import Mathlib.Analysis.SpecialFunctions.Sqrt

namespace CVTL.Identifiability.ContactPhysicalIVP
open Set CVTL.Identifiability.ContactSlope CVTL.Identifiability.ContactFieldIVP
noncomputable section

/-- An exact-real solution on the whole design horizon. The derivatives
are taken within the interval, also giving the one-sided rates at its ends. -/
theorem exists_physical (j a : Bool) {init c φ invTau α center : ℝ}
    (initPos : 0 ≤ init) (startC : c=(init^2-64)/16) (cl : |c-target j| ≤ 1/1024)
    (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2) :
    ∃ O S z : ℝ → ℝ, O 0 = init ∧ S 0 = 8 ∧ z 0 = equilibrium α center 8 ∧
    ∀ t ∈ Icc 0 (1/8:ℝ),
      O t ∈ Icc (4:ℝ) 16 ∧ S t ∈ Icc (4:ℝ) 16 ∧
      HasDerivWithinAt O (rawObject j a (O t) (S t)/(mass a*O t)) (Icc 0 (1/8:ℝ)) t ∧
      HasDerivWithinAt S (rawStage j a φ t (O t) (S t) (z t-equilibrium α center (S t))/(S t)) (Icc 0 (1/8:ℝ)) t ∧
      HasDerivWithinAt z (-invTau*(z t-equilibrium α center (S t))) (Icc 0 (1/8:ℝ)) t := by
  obtain ⟨u,u0,ode⟩ := exists_transformed j a cl ph tau log
  let I := Icc (0:ℝ) (1/8)
  have coord (t : ℝ) (ht : t ∈ I) (i : Fin 3) := hasDerivWithinAt_pi.mp (ode t ht) i
  have bound := tube j a cl ph tau log (H := 1/8) le_rfl u (fun i => by simp [u0])
    (fun i t ht => (coord t ht i).continuousWithinAt)
    (fun t ht i => (coord t ⟨ht.1.le,ht.2.le⟩ i).hasDerivAt (Icc_mem_nhds ht.1 ht.2))
  let O := fun t => Real.sqrt (init^2+u t 0)
  let S := fun t => Real.sqrt (64+u t 1)
  let z := fun t => u t 2 + equilibrium α center (S t)
  have o0 : O 0 = init := by simp [O,u0,initPos]
  have s0 : S 0 = 8 := by simp only [S,u0,Pi.zero_apply,add_zero]; exact (Real.sqrt_eq_iff_eq_sq (by norm_num) (by norm_num)).2 (by norm_num)
  refine ⟨O,S,z,o0,s0,by simp [z,u0,s0],?_⟩
  intro t ht
  have hx : |u t 0| ≤ 1/4 := (bound t ht 0).1.le
  have hy : |u t 1| ≤ 1/2 := (bound t ht 1).1.le
  have cpos : 1 ≤ c := by
    have low := (abs_le.mp cl).1
    cases j <;> norm_num [target] at low <;> linarith
  have xo : 0 < init^2+u t 0 := by linarith [startC, (abs_le.mp hx).1]
  have ys : 0 < 64+u t 1 := by linarith [(abs_le.mp hy).1]
  have so : (O t)^2 = init^2+u t 0 := Real.sq_sqrt xo.le
  have ss : (S t)^2 = 64+u t 1 := Real.sq_sqrt ys.le
  have xEq : (O t)^2-init^2=u t 0 := by linarith
  have yEq : (S t)^2-64=u t 1 := by linarith
  have zEq : z t-equilibrium α center (S t) = u t 2 := by simp [z]
  obtain ⟨om,sm⟩ := material_support j cl startC (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    (O := O t) (S := S t) (xEq ▸ hx) (yEq ▸ hy)
  have os : O t ≠ 0 := (Real.sqrt_pos.mpr xo).ne'
  have ss' : S t ≠ 0 := (Real.sqrt_pos.mpr ys).ne'
  have massNZ : mass a ≠ 0 := by cases a <;> norm_num [mass]
  obtain ⟨ro,rs⟩ := reduction j a φ t init (O t) (S t) (u t 2)
  rw [← startC,xEq,yEq] at ro rs
  have od := ((coord t ht 0).const_add (init^2)).sqrt xo.ne'
  have sd := ((coord t ht 1).const_add 64).sqrt ys.ne'
  have oRate : HasDerivWithinAt O (rawObject j a (O t) (S t)/(mass a*O t)) I t := by
    apply od.congr_deriv
    change (2*(net0 j a c - gain a*((u t 0-u t 1)/16))/mass a)/(2*O t) = _
    rw [ro]; field_simp
  have sRate : HasDerivWithinAt S (rawStage j a φ t (O t) (S t) (u t 2)/S t) I t := by
    apply sd.congr_deriv
    change (2*stage j a c φ t (u t 0) (u t 1) (u t 2))/(2*S t) = _
    rw [rs]; ring
  refine ⟨om,sm,oRate,zEq ▸ sRate,?_⟩
  have de := (((Real.hasDerivAt_log ss').comp_hasDerivWithinAt t sRate).const_mul (2*α)).add_const center
  apply ((coord t ht 2).add de).congr_deriv
  rw [zEq,rs]
  change (-invTau*(u t 2)-α*(2*stage j a c φ t (u t 0) (u t 1) (u t 2))/(64+u t 1))+
    (2*α)*((S t)⁻¹*(stage j a c φ t (u t 0) (u t 1) (u t 2)/S t)) = _
  rw [← ss]
  field_simp
  ring

end
end CVTL.Identifiability.ContactPhysicalIVP
