import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.MeasureTheory.Measure.Map

namespace CVTL.ColdSpline

/-- Cubic and its first two derivatives in local log-temperature coordinates. -/
structure Cubic where
  c0 : ℝ
  c1 : ℝ
  c2 : ℝ
  c3 : ℝ

namespace Cubic
def val (p : Cubic) (u : ℝ) : ℝ := p.c0 + p.c1*u + p.c2*u^2 + p.c3*u^3
def d1 (p : Cubic) (u : ℝ) : ℝ := p.c1 + 2*p.c2*u + 3*p.c3*u^2
def d2 (p : Cubic) (u : ℝ) : ℝ := 2*p.c2 + 6*p.c3*u

theorem derivative (p : Cubic) (u : ℝ) : HasDerivAt p.val (p.d1 u) u := by
  unfold val
  simp only [pow_succ, pow_zero, one_mul]
  apply ((((hasDerivAt_const u p.c0).add ((hasDerivAt_id u).const_mul p.c1)).add
    (((hasDerivAt_id u).mul (hasDerivAt_id u)).const_mul p.c2)).add ((((hasDerivAt_id u).mul (hasDerivAt_id u)).mul (hasDerivAt_id u)).const_mul p.c3)).congr_deriv
  simp [d1]
  ring

theorem secondDerivative (p : Cubic) (u : ℝ) : HasDerivAt p.d1 (p.d2 u) u := by
  unfold d1
  simp only [pow_succ, pow_zero, one_mul]
  apply (((hasDerivAt_const u p.c1).add ((hasDerivAt_id u).const_mul (2*p.c2))).add
    (((hasDerivAt_id u).mul (hasDerivAt_id u)).const_mul (3*p.c3))).congr_deriv
  simp [d2]
  ring
end Cubic

/-- On local log-widths a,h,w, the first piece vanishes, the second is u³,
and the last continues it with the coefficient required by the natural endpoint. -/
def cold : Cubic := ⟨0,0,0,0⟩
def middle : Cubic := ⟨0,0,0,1⟩
noncomputable def warm (h w : ℝ) : Cubic := ⟨h^3,3*h^2,3*h,-h/w⟩

def sameJet (p : Cubic) (u : ℝ) (q : Cubic) : Prop :=
  p.val u = q.val 0 ∧ p.d1 u = q.d1 0 ∧ p.d2 u = q.d2 0

/-- Interpolation data, C² joins, natural outer conditions and a nonzero third knot. -/
theorem witness {a h w : ℝ} (hh : 0 < h) (hw : 0 < w) :
    cold.val 0 = 0 ∧ cold.val a = 0 ∧ middle.val h = h^3 ∧
    (warm h w).val w = h*(h+w)*(h+2*w) ∧
    sameJet cold a middle ∧ sameJet middle h (warm h w) ∧
    cold.d2 0 = 0 ∧ (warm h w).d2 w = 0 ∧ 0 < middle.val h := by
  simp [sameJet, cold, middle, warm, Cubic.val, Cubic.d1, Cubic.d2]
  repeat' constructor
  all_goals first | positivity | (field_simp [hw.ne']; ring)

/-- The two interior second derivatives of a four-knot natural interpolant satisfy
the usual tridiagonal system. For this nodal displacement every solution has M1=0. -/
theorem interiorCurvatures {a h w m1 m2 : ℝ} (ha : 0 < a) (hh : 0 < h) (hw : 0 < w)
    (first : 2*(a+h)*m1 + h*m2 = 6*h^2)
    (second : h*m1 + 2*(h+w)*m2 = 12*h*(h+w)) :
    m1 = 0 ∧ m2 = 6*h := by
  have det : 0 < 4*(a+h)*(h+w)-h^2 := by
    have e : 4*(a+h)*(h+w)-h^2 = 4*a*h + 4*a*w + 3*h^2 + 4*h*w := by ring
    rw [e]; positivity
  have zero : (4*(a+h)*(h+w)-h^2)*m1 = 0 := by
    linear_combination 2*(h+w)*first - h*second
  have hm := (mul_eq_zero.mp zero).resolve_left det.ne'
  exact ⟨hm, by rw [hm] at first; nlinarith⟩

/-- Piecewise spline including the linear tangent continuation used in physics.spline. -/
noncomputable def displacement (x1 h w x : ℝ) : ℝ :=
  if x ≤ x1 then 0
  else if x ≤ x1+h then middle.val (x-x1)
  else if x ≤ x1+h+w then (warm h w).val (x-x1-h)
  else (warm h w).val w + (warm h w).d1 w * (x-x1-h-w)

theorem lowUnchanged (base : ℝ → ℝ) {x1 h w x : ℝ} (amplitude : ℝ) (low : x ≤ x1) :
    Real.exp (base x + amplitude*displacement x1 h w x) = Real.exp (base x) := by
  simp [displacement, low]

theorem warmDistinct (base : ℝ → ℝ) {x1 h w amplitude : ℝ} (hh : 0 < h) (nonzero : amplitude ≠ 0) :
    Real.exp (base (x1+h) + amplitude*displacement x1 h w (x1+h)) ≠ Real.exp (base (x1+h)) := by
  have first : ¬x1+h ≤ x1 := by linarith
  simp [displacement, first, middle, Cubic.val, Real.exp_injective.eq_iff, nonzero, hh.ne']

/-- Each contribution is (signed weight, log-temperature) including tangent tails.
Zero-width panels are allowed at arbitrary locations in exact real arithmetic. -/
noncomputable def flux (base : ℝ → ℝ) (terms : List (ℝ × ℝ)) : ℝ :=
  (terms.map (fun p => p.1 * Real.exp (base p.2))).sum

theorem fluxInvariant (base : ℝ → ℝ) (x1 h w amplitude : ℝ) (terms : List (ℝ × ℝ))
    (coldSupport : ∀ p ∈ terms, p.1 = 0 ∨ p.2 ≤ x1) :
    flux (fun x => base x + amplitude*displacement x1 h w x) terms = flux base terms := by
  induction terms with
  | nil => rfl
  | cons p tail ih =>
    have head : p.1 * Real.exp (base p.2 + amplitude*displacement x1 h w p.2) =
        p.1 * Real.exp (base p.2) := by
      rcases coldSupport p (List.mem_cons_self ..) with zero | small
      · simp [zero]
      · rw [lowUnchanged base amplitude small]
    unfold flux at *
    simpa only [List.map_cons, List.sum_cons, head] using congrArg (p.1 * Real.exp (base p.2) + ·)
      (ih (fun q mem => coldSupport q (List.mem_cons_of_mem _ mem)))

/-- Any baseline trajectory that stays in the covered regime satisfies the same
nonlinear ODE after the profile shift. The rest of the RHS need not be linear. -/
theorem sameTrajectoryODE {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (base : ℝ → ℝ) (x1 h w amplitude : ℝ) (f : ℝ → E) (smoothTimes : Set ℝ)
    (queries : ℝ → E → List (ℝ × ℝ)) (rest : ℝ → E → ℝ → E)
    (staysCold : ∀ t ∈ smoothTimes, ∀ p ∈ queries t (f t), p.1 = 0 ∨ p.2 ≤ x1)
    (solves : ∀ t ∈ smoothTimes, HasDerivAt f (rest t (f t) (flux base (queries t (f t)))) t) :
    ∀ t ∈ smoothTimes, HasDerivAt f (rest t (f t)
      (flux (fun x => base x + amplitude*displacement x1 h w x) (queries t (f t)))) t := by
  intro t ht
  rw [fluxInvariant base x1 h w amplitude _ (staysCold t ht)]
  exact solves t ht

/-- ODE on the open smooth pieces of a held-input experiment. -/
def Solves {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (profile : ℝ → ℝ) (times : Set ℝ) (queries : ℝ → E → List (ℝ × ℝ))
    (rest : ℝ → E → ℝ → E) (path : ℝ → E) : Prop :=
  ∀ t ∈ times, HasDerivAt path (rest t (path t) (flux profile (queries t (path t)))) t

/-- Equal joint laws for any family of cold experiments. The admissibility
predicate supplies the same initial conditions and continuity at input jumps.
The common measurable readout can implement offsets, interpolation, masks and
correlated noise, using all required sampling/interpolation times. -/
theorem coldObservationLaw {Experiment E Ω Y : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace Ω] [MeasurableSpace Y]
    (base : ℝ → ℝ) (x1 h w amplitude : ℝ)
    (smoothTimes readTimes : Experiment → Set ℝ)
    (queries : Experiment → ℝ → E → List (ℝ × ℝ)) (rest : Experiment → ℝ → E → ℝ → E)
    (admissible : Experiment → (ℝ → E) → Prop) (original other : Experiment → ℝ → E)
    (initialOriginal : ∀ e, admissible e (original e)) (initialOther : ∀ e, admissible e (other e))
    (originalODE : ∀ e, Solves base (smoothTimes e) (queries e) (rest e) (original e))
    (otherODE : ∀ e, Solves (fun x => base x + amplitude*displacement x1 h w x)
      (smoothTimes e) (queries e) (rest e) (other e))
    (support : ∀ e t, t ∈ smoothTimes e → ∀ p ∈ queries e t (original e t), p.1 = 0 ∨ p.2 ≤ x1)
    (unique : ∀ e g₁ g₂, admissible e g₁ → admissible e g₂ →
      Solves (fun x => base x + amplitude*displacement x1 h w x) (smoothTimes e) (queries e) (rest e) g₁ →
      Solves (fun x => base x + amplitude*displacement x1 h w x) (smoothTimes e) (queries e) (rest e) g₂ →
      Set.EqOn g₁ g₂ (readTimes e))
    (readout : ((e : Experiment) → {t : ℝ // t ∈ readTimes e} → E) → {g : Ω → Y // Measurable g})
    (noise : MeasureTheory.Measure Ω) :
    noise.map (readout (fun e t => original e t)).val = noise.map (readout (fun e t => other e t)).val := by
  have observed : (fun e (t : {t : ℝ // t ∈ readTimes e}) => original e t) =
      fun e (t : {t : ℝ // t ∈ readTimes e}) => other e t := by
    funext e t
    have alsoSolves := sameTrajectoryODE base x1 h w amplitude (original e) (smoothTimes e)
      (queries e) (rest e) (support e) (originalODE e)
    exact unique e _ _ (initialOriginal e) (initialOther e) alsoSolves (otherODE e) t.property
  rw [observed]

end CVTL.ColdSpline
