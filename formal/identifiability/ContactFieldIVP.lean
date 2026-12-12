import ContactSlope
import Mathlib.Analysis.Calculus.ContDiff.RCLike
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.ODE.ExistUnique
import Mathlib.Tactic.NormNum

namespace CVTL.Identifiability.ContactIVP
open Set Metric
open scoped NNReal

abbrev X := Fin 3 → ℝ

/-- Picard–Lindelöf on the full horizon for a jointly C¹ normalized field.
No smallness condition on the Lipschitz constant is necessary. -/
theorem exists_on_horizon (f : ℝ → X → X)
    (smooth : ContDiffOn ℝ 1 (Function.uncurry f)
      ((Icc 0 (1/8:ℝ)) ×ˢ (closedBall (0:X) 1)))
    (speed : ∀ t ∈ Icc 0 (1/8:ℝ), ∀ x ∈ closedBall (0:X) 1, ‖f t x‖ ≤ 13/2) :
    ∃ z : ℝ → X, z 0 = 0 ∧ ∀ t ∈ Icc 0 (1/8:ℝ),
      HasDerivWithinAt z (f t (z t)) (Icc 0 (1/8:ℝ)) t := by
  obtain ⟨K, lip⟩ := smooth.exists_lipschitzOnWith (by norm_num)
    ((convex_Icc ..).prod (convex_closedBall ..)) (isCompact_Icc.prod (isCompact_closedBall ..))
  let t₀ : Icc (0:ℝ) (1/8) := ⟨0, by constructor <;> norm_num⟩
  have pl : IsPicardLindelof f t₀ (0:X) 1 0 (13/2) K := by
    constructor
    · intro t ht x hx y hy
      simpa [Prod.edist_eq] using lip (show (t,x) ∈ _ from ⟨ht,hx⟩) (show (t,y) ∈ _ from ⟨ht,hy⟩)
    · intro x hx
      exact smooth.continuousOn.comp (continuous_id.prodMk continuous_const).continuousOn
        (fun t ht => ⟨ht,hx⟩)
    · simpa using speed
    · norm_num [t₀]
  exact pl.exists_eq_forall_mem_Icc_hasDerivWithinAt₀

end CVTL.Identifiability.ContactIVP

namespace CVTL.Identifiability.ContactFieldIVP
open Set Metric CVTL.Identifiability.ContactIVP CVTL.Identifiability.ContactSlope
noncomputable section

def unscale (v : X) (i : Fin 3) : ℝ := rad i * v i

def normalized (j a : Bool) (c φ invTau α t : ℝ) (v : X) (i : Fin 3) : ℝ :=
  field j a c φ invTau α t (unscale v) i / rad i

private theorem abs_coord {v : X} (hv : v ∈ closedBall (0:X) 1) (i : Fin 3) :
    |v i| ≤ 1 := by
  have hn : ‖v‖ ≤ 1 := by simpa using hv
  exact (norm_le_pi_norm v i).trans hn

private theorem unscale_bound {v : X} (hv : v ∈ closedBall (0:X) 1) (i : Fin 3) :
    |unscale v i| ≤ rad i := by
  have pos : 0 ≤ rad i := by fin_cases i <;> norm_num [rad]
  rw [unscale,abs_mul,abs_of_nonneg pos]
  simpa using mul_le_mul_of_nonneg_left (abs_coord hv i) pos

theorem field_contDiff (j a : Bool) (c φ invTau α : ℝ) :
    ContDiffOn ℝ 1 (Function.uncurry (field j a c φ invTau α)) (Icc 0 (1/8:ℝ) ×ˢ closedBall (0:X) 1) := by
  have den (p : ℝ × X) (hp : p ∈ Icc 0 (1/8:ℝ) ×ˢ closedBall (0:X) 1) : 64+p.2 1 ≠ 0 := by
    linarith [(abs_le.mp (abs_coord hp.2 1)).1]
  apply contDiffOn_pi.mpr
  intro i
  fin_cases i <;> simp [Function.uncurry, field, dx, dy, stage, dw, departure, net0, stage0]
  all_goals fun_prop (disch := first | simpa only [one_div] using den | positivity)

private theorem smooth (j a : Bool) (c φ invTau α : ℝ) :
    ContDiffOn ℝ 1 (Function.uncurry (normalized j a c φ invTau α))
      ((Icc 0 (1/8:ℝ)) ×ˢ (closedBall (0:X) 1)) := by
  let scaleState (p : ℝ × X) := (p.1,unscale p.2)
  have changeVars : ContDiff ℝ 1 scaleState := by
    unfold scaleState unscale
    fun_prop
  have maps : MapsTo scaleState (Icc 0 (1/8:ℝ) ×ˢ closedBall (0:X) 1)
      (Icc 0 (1/8:ℝ) ×ˢ closedBall (0:X) 1) := by
    rintro ⟨t,v⟩ ⟨ht,hv⟩
    refine ⟨ht,mem_closedBall_zero_iff.mpr ((pi_norm_le_iff_of_nonneg zero_le_one).mpr ?_)⟩
    exact fun i => (unscale_bound hv i).trans (by fin_cases i <;> norm_num [rad])
  have comp := (field_contDiff j a c φ invTau α).comp changeVars.contDiffOn maps
  exact contDiffOn_pi.mpr (fun i => (contDiffOn_pi.mp comp i).div_const (rad i))

private theorem speed_bound (j a : Bool) {c φ invTau α : ℝ}
    (cl : |c-target j| ≤ 1/1024) (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2)
    (t : ℝ) (ht : t ∈ Icc 0 (1/8:ℝ)) (v : X) (hv : v ∈ closedBall (0:X) 1) :
    ‖normalized j a c φ invTau α t v‖ ≤ 13/2 := by
  obtain ⟨x,y,w⟩ := local_speeds j a cl ph tau log ((abs_of_nonneg ht.1) ▸ ht.2)
    (unscale_bound hv 0) (unscale_bound hv 1) (unscale_bound hv 2)
  apply (pi_norm_le_iff_of_nonneg (by norm_num : (0:ℝ) ≤ 13/2)).mpr
  intro i
  fin_cases i <;> simp [normalized,field,Real.norm_eq_abs,rad] <;>
    cases j <;> norm_num [speed] at x y w ⊢ <;> linarith

theorem exists_transformed (j a : Bool) {c φ invTau α : ℝ}
    (cl : |c-target j| ≤ 1/1024) (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (log : |α| ≤ 1/2) :
    ∃ u : ℝ → X, u 0 = 0 ∧ ∀ t ∈ Icc 0 (1/8:ℝ),
      HasDerivWithinAt u (field j a c φ invTau α t (u t)) (Icc 0 (1/8:ℝ)) t := by
  obtain ⟨v,start,ode⟩ := exists_on_horizon (normalized j a c φ invTau α)
    (smooth j a c φ invTau α) (speed_bound j a cl ph tau log)
  refine ⟨fun t => unscale (v t), ?_, ?_⟩
  · funext i
    simp [start,unscale]
  · intro t ht
    apply hasDerivWithinAt_pi.mpr
    intro i
    have pos : rad i ≠ 0 := by fin_cases i <;> norm_num [rad]
    exact ((hasDerivWithinAt_pi.mp (ode t ht) i).const_mul (rad i)).congr_deriv
      (by dsimp [normalized]; field_simp)

end
end CVTL.Identifiability.ContactFieldIVP
