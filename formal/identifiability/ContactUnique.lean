import ContactPhysicalIVP
import Mathlib.Analysis.Calculus.FDeriv.Extend

/-! Uniqueness for the two synthetic source programs on their certified short-time interval.
Temperature histories are positive, continuous up to the endpoints and solve the
physical equations on the open interval. The right derivative at zero follows. -/
namespace CVTL.Identifiability.ContactUnique
noncomputable section
open Set Metric Filter CVTL.Identifiability.ContactSlope
open scoped Topology
abbrev X := Fin 3 → ℝ
abbrev H : ℝ := 1/8
abbrev I := Icc (0:ℝ) H

/-- The closed-interval uniqueness theorem uses a one-sided rate at the initial
endpoint. Continuity of the field along the path supplies it from interior rates. -/
private theorem right_derivative {u d : ℝ → X} (cu : ContinuousOn u I) (cd : ContinuousOn d I)
    (du : ∀ t ∈ Ioo (0:ℝ) H, HasDerivAt u (d t) t) (t : ℝ) (ht : t ∈ Ico (0:ℝ) H) :
    HasDerivWithinAt u (d t) (Ici t) t := by
  rcases ht.1.eq_or_lt with rfl|pos
  · have hh : (0:ℝ) < H := by norm_num [H]
    have n := Ioo_mem_nhdsGT hh
    apply hasDerivWithinAt_Ici_of_tendsto_deriv
      (fun x hx => (du x hx).differentiableAt.differentiableWithinAt)
      ((cu 0 (show (0:ℝ) ∈ I from ⟨le_rfl,hh.le⟩)).mono Ioo_subset_Icc_self) n
    have limit := (cd 0 (show (0:ℝ) ∈ I from ⟨le_rfl,hh.le⟩)).mono Ioo_subset_Icc_self
    rw [ContinuousWithinAt,nhdsWithin_Ioo_eq_nhdsGT hh] at limit
    apply limit.congr'
    filter_upwards [n] with x hx using (du x hx).deriv.symm
  · exact (du t ⟨pos,ht.2⟩).hasDerivWithinAt

structure Transformed (j a : Bool) (c φ invTau α : ℝ) (u : ℝ → X) : Prop where
  start : u 0 = 0
  cont : ContinuousOn u I
  ode : ∀ t ∈ Ioo (0:ℝ) H, HasDerivAt u (field j a c φ invTau α t (u t)) t

private theorem in_ball {j a : Bool} {c φ invTau α : ℝ} {u : ℝ → X}
    (cl : |c-target j| ≤ 1/1024) (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2)
    (sol : Transformed j a c φ invTau α u) : MapsTo u I (closedBall (0:X) 1) := by
  have b := tube j a cl ph tau log (H := H) le_rfl u (fun i => by simp [sol.start])
    (fun i => (continuous_apply i).comp_continuousOn sol.cont)
    (fun t ht i => hasDerivAt_pi.mp (sol.ode t ht) i)
  intro t ht
  have norm : ‖u t‖ ≤ 1 := (pi_norm_le_iff_of_nonneg (by norm_num : (0:ℝ) ≤ 1)).mpr (by
    intro i
    exact (b t ht i).1.le.trans (by fin_cases i <;> norm_num [rad]))
  simpa using norm

theorem transformed_unique (j a : Bool) {c φ invTau α : ℝ}
    (cl : |c-target j| ≤ 1/1024) (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2)
    {u v : ℝ → X} (su : Transformed j a c φ invTau α u) (sv : Transformed j a c φ invTau α v) :
    EqOn u v I := by
  let f := field j a c φ invTau α
  have smooth := ContactFieldIVP.field_contDiff j a c φ invTau α
  obtain ⟨K,lip⟩ := smooth.exists_lipschitzOnWith (by norm_num)
    ((convex_Icc ..).prod (convex_closedBall ..)) (isCompact_Icc.prod (isCompact_closedBall ..))
  have bound {w : ℝ → X} (sw : Transformed j a c φ invTau α w) : MapsTo w I (closedBall (0:X) 1) := in_ball cl ph tau log sw
  have right {w : ℝ → X} (sw : Transformed j a c φ invTau α w) :
      ∀ t ∈ Ico (0:ℝ) H, HasDerivWithinAt w (f t (w t)) (Ici t) t := by
    have joint : ContinuousOn (fun t => (t,w t)) I := continuousOn_id.prodMk sw.cont
    have mem : MapsTo (fun t => (t,w t)) I (I ×ˢ closedBall (0:X) 1) :=
      fun _ ht => ⟨ht,bound sw ht⟩
    have rate := smooth.continuousOn.comp joint mem
    exact right_derivative (d := fun t => f t (w t)) sw.cont rate sw.ode
  apply ODE_solution_unique_of_mem_Icc_right (a := 0) (b := H) (v := f) (f := u) (g := v) (K := K) (s := fun _ => closedBall (0:X) 1)
    _ su.cont (right su) (fun _ ht => bound su ⟨ht.1,ht.2.le⟩)
    sv.cont (right sv) (fun _ ht => bound sv ⟨ht.1,ht.2.le⟩) (su.start.trans sv.start.symm)
  intro t ht x hx y hy
  simpa [f,Prod.edist_eq] using lip (show (t,x) ∈ _ from ⟨⟨ht.1,ht.2.le⟩,hx⟩)
    (show (t,y) ∈ _ from ⟨⟨ht.1,ht.2.le⟩,hy⟩)

/-- Classical temperature and lag histories solving the local synthetic source equations. -/
structure PositiveSolution (j a : Bool) (φ invTau α center init : ℝ) (O S z : ℝ → ℝ) : Prop where
  object_start : O 0 = init
  stage_start : S 0 = 8
  lag_start : z 0 = equilibrium α center 8
  object_pos : ∀ t ∈ I, 0 < O t
  stage_pos : ∀ t ∈ I, 0 < S t
  object_cont : ContinuousOn O I
  stage_cont : ContinuousOn S I
  lag_cont : ContinuousOn z I
  object_ode : ∀ t ∈ Ioo (0:ℝ) H, HasDerivAt O (rawObject j a (O t) (S t)/(mass a*O t)) t
  stage_ode : ∀ t ∈ Ioo (0:ℝ) H, HasDerivAt S
    (rawStage j a φ t (O t) (S t) (z t-equilibrium α center (S t))/S t) t
  lag_ode : ∀ t ∈ Ioo (0:ℝ) H, HasDerivAt z (-invTau*(z t-equilibrium α center (S t))) t

private theorem to_transformed {j a : Bool} {φ invTau α center init : ℝ} {O S z : ℝ → ℝ}
    (p : PositiveSolution j a φ invTau α center init O S z) :
    Transformed j a ((init^2-64)/16) φ invTau α (centered α center init O S z) := by
  constructor
  · exact funext (start _ _ _ _ _ _ p.object_start p.stage_start p.lag_start)
  · apply continuousOn_pi.mpr
    intro i
    fin_cases i
    · exact (p.object_cont.pow 2).sub continuousOn_const
    · exact (p.stage_cont.pow 2).sub continuousOn_const
    · exact p.lag_cont.sub ((continuousOn_const.mul
        (p.stage_cont.log (fun t ht => (p.stage_pos t ht).ne'))).add continuousOn_const)
  · intro t ht
    have mem : t ∈ I := ⟨ht.1.le,ht.2.le⟩
    exact hasDerivAt_pi.mpr (source_derivative j a φ invTau α center init O S z t
      (p.object_pos t mem) (p.stage_pos t mem) (p.object_ode t ht) (p.stage_ode t ht)
      (p.lag_ode t ht))

/-- The two positive source solutions agree up to and including one eighth of a second,
for either experiment and either parameter vector, with common parameters and initial data. -/
theorem physical_unique (j a : Bool) {φ invTau α center init : ℝ}
    (cl : |(init^2-64)/16-target j| ≤ 1/1024) (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1)
    (log : |α| ≤ 1/2) {O S z O' S' z' : ℝ → ℝ}
    (p : PositiveSolution j a φ invTau α center init O S z)
    (q : PositiveSolution j a φ invTau α center init O' S' z') :
    ∀ t ∈ I, O t = O' t ∧ S t = S' t ∧ z t = z' t := by
  have eq := transformed_unique j a cl ph tau log (to_transformed p) (to_transformed q)
  intro t ht
  have ho := congrFun (eq ht) (0 : Fin 3)
  have hs := congrFun (eq ht) (1 : Fin 3)
  have hz := congrFun (eq ht) (2 : Fin 3)
  change (O t)^2-init^2=(O' t)^2-init^2 at ho
  change (S t)^2-64=(S' t)^2-64 at hs
  change z t-equilibrium α center (S t)=z' t-equilibrium α center (S' t) at hz
  have obj := (sq_eq_sq₀ (p.object_pos t ht).le (q.object_pos t ht).le).mp (sub_left_inj.mp ho)
  have stg := (sq_eq_sq₀ (p.stage_pos t ht).le (q.stage_pos t ht).le).mp (sub_left_inj.mp hs)
  rw [stg] at hz
  exact ⟨obj,stg,sub_left_inj.mp hz⟩

/-- A positive solution exists for every admissible synthetic calibration.
Every other positive classical history has the same restriction to the full interval. -/
theorem exists_unique_history (j a : Bool) {φ invTau α center init : ℝ}
    (initPos : 0 ≤ init) (cl : |(init^2-64)/16-target j| ≤ 1/1024) (ph : |φ| ≤ 1)
    (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2) :
    ∃ O S z : ℝ → ℝ, PositiveSolution j a φ invTau α center init O S z ∧
      ∀ O' S' z', PositiveSolution j a φ invTau α center init O' S' z' →
        ∀ t ∈ I, O t = O' t ∧ S t = S' t ∧ z t = z' t := by
  obtain ⟨O,S,z,oi,si,zi,run⟩ := ContactPhysicalIVP.exists_physical
    (center := center) j a initPos rfl cl ph tau log
  have inside t (ht : t ∈ Ioo (0:ℝ) H) := run t ⟨ht.1.le,ht.2.le⟩
  have nh t (ht : t ∈ Ioo (0:ℝ) H) := Icc_mem_nhds ht.1 ht.2
  have p : PositiveSolution j a φ invTau α center init O S z :=
    ⟨oi,si,zi,fun t ht => lt_of_lt_of_le (by norm_num : (0:ℝ)<4) (run t ht).1.1,
      fun t ht => lt_of_lt_of_le (by norm_num : (0:ℝ)<4) (run t ht).2.1.1,
      fun t ht => (run t ht).2.2.1.continuousWithinAt,
      fun t ht => (run t ht).2.2.2.1.continuousWithinAt,
      fun t ht => (run t ht).2.2.2.2.continuousWithinAt,
      fun t ht => (inside t ht).2.2.1.hasDerivAt (nh t ht),
      fun t ht => (inside t ht).2.2.2.1.hasDerivAt (nh t ht),
      fun t ht => (inside t ht).2.2.2.2.hasDerivAt (nh t ht)⟩
  exact ⟨O,S,z,p,fun _ _ _ q => physical_unique j a cl ph tau log p q⟩

end
end CVTL.Identifiability.ContactUnique
