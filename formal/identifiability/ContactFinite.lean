import ContactFixtureLaws

/-! A fixed finite-pair classifier for two synthetic contact worlds. Its noise
input is the central second moment of the observed scalar contrast in kelvins squared. -/

namespace CVTL.Identifiability.ContactFinite
noncomputable section
open Set MeasureTheory ContactFixtureLaws ContactMeanDiameter ContactSlope ContactCPU ContactUnique

/-- Predicted mixed increment (kelvins) using the known initial rates in world a.
The midpoint is fixed before observing the two programs. -/
def nominal (a long : Bool) : ℝ :=
  horizon long * (stage0 a (feature true)/8-stage0 a (feature false)/8)

def midpoint (long : Bool) : ℝ := (nominal false long+nominal true long)/2
def radius (long : Bool) : ℝ := (curvature true+curvature false)*(horizon long)^2/2

/-- Guaranteed distance on either side of the midpoint, rounded down in kelvins. -/
def margin (long : Bool) : ℝ := (if long then 2860 else 1665)/1000000000

theorem nominal_margins (long : Bool) :
    0 < margin long ∧ nominal false long+radius long+margin long ≤ midpoint long ∧
      midpoint long+margin long ≤ nominal true long-radius long := by
  cases long <;> norm_num [margin,midpoint,nominal,radius,curvature,horizon,stage0,gain,feature,scale]

/-- Converse use of the sharp drift bound: the signed, per-world contrast of
four temperature means lies in an interval about its own initial-rate prediction. -/
theorem robust_mean (a long : Bool) (O S z : Bool → ℝ → ℝ) {φ invTau α center : ℝ}
    (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (lg : |α| ≤ 1/2)
    (run : ∀ j, PositiveSolution j a φ invTau α center (init j) (O j) (S j) (z j))
    (m : Bool → Bool → ℝ) (offset : Bool → ℝ)
    (link : ∀ j k, m j k = endpoints S (horizon long) j k+offset j) :
    |temperatureContrast m-nominal a long| ≤ radius long := by
  let h := horizon long
  have hh : 0 ≤ h := by cases long <;> norm_num [h,horizon]
  have short : h ≤ H := by cases long <;> norm_num [h,horizon,H]
  let d j t := rawStage j a φ t (O j t) (S j t) (z j t-equilibrium α center (S j t))/S j t
  let s j := stage0 a (feature j)/8
  have var j t (ht : t ∈ Ioo (0:ℝ) h) : |d j t-s j| ≤ curvature j*t := by
    have exactF : feature j=((init j)^2-64)/16 := by cases j <;> norm_num [feature,init]
    have close : |feature j-target j| ≤ 1/1024 := by cases j <;> norm_num [feature,target]
    have p := run j
    have rates := program_curvature j a close exactF ph tau lg (H := H) le_rfl
      (O j) (S j) (z j) p.object_start p.stage_start p.lag_start p.object_pos p.stage_pos
      p.object_cont p.stage_cont p.lag_cont p.object_ode p.stage_ode p.lag_ode
    exact (rates t ⟨ht.1.le,ht.2.le.trans short⟩).2.2
  let u t := S true t-S false t
  have sec := ContactTube.candidate_error u (fun t => d true t-d false t) hh rfl
    (((run true).stage_cont.sub (run false).stage_cont).mono (Icc_subset_Icc_right short))
    (fun t ht => ((run true).stage_ode t ⟨ht.1,ht.2.trans_le short⟩).sub
      ((run false).stage_ode t ⟨ht.1,ht.2.trans_le short⟩))
    (fun t ht => differenceDrift (var true t ht) (var false t ht))
    (y := u 0+(s true-s false)*h)
  rw [sub_self,abs_zero,zero_add,abs_sub_comm] at sec
  have eq : temperatureContrast m-nominal a long=u h-(u 0+(s true-s false)*h) := by
    simp [temperatureContrast,link,endpoints,nominal,u,s,h]
    ring
  rw [eq]
  exact sec

/-- The measured scalar on a pair of records. All four entries may be dependent. -/
def score (y : (Bool × Bool) → ℝ) : ℝ := temperatureContrast (fun j k => y (j,k))

theorem score_mean (P : Measure ((Bool × Bool) → ℝ))
    (intg : ∀ i, Integrable (fun y => y i) P) :
    (∫ y, score y ∂P) = temperatureContrast (means P) := by
  unfold score temperatureContrast means
  exact (integral_sub ((intg (true,true)).sub (intg (true,false)))
    ((intg (false,true)).sub (intg (false,false)))).trans
    (congrArg₂ (·-·) (integral_sub (intg (true,true)) (intg (true,false)))
      (integral_sub (intg (false,true)) (intg (false,false))))

/-- Chebyshev for any error event whose scalar outcome is separated from
its population mean. Uses Mathlib's first-moment Markov bound on the squared error. -/
theorem error_of_margin {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (X : Ω → ℝ) (E : Set Ω) {δ V : ℝ} (pos : 0 < δ)
    (miss : ∀ ω ∈ E, δ ≤ |X ω-(∫ x, X x ∂P)|)
    (second : Integrable (fun ω => (X ω-(∫ x, X x ∂P))^2) P)
    (cap : (∫ ω, (X ω-(∫ x, X x ∂P))^2 ∂P) ≤ V) : P.real E ≤ V/δ^2 := by
  let f ω := (X ω-(∫ x, X x ∂P))^2
  have sub : E ⊆ {ω | δ^2 ≤ f ω} := by
    intro ω hω
    exact (sq_le_sq₀ pos.le (abs_nonneg _)).mpr (miss ω hω) |>.trans_eq (sq_abs _)
  have tail := mul_meas_ge_le_integral_of_nonneg
    (μ := P) (f := f) (ae_of_all _ (fun ω => sq_nonneg _)) second (δ^2)
  apply (le_div_iff₀ (sq_pos_of_pos pos)).mpr
  rw [mul_comm]
  exact (mul_le_mul_of_nonneg_left (measureReal_mono (μ := P) sub) (sq_nonneg _)).trans (tail.trans cap)

/-- Decide the higher-gain world iff the observed mixed increment exceeds the
preassigned midpoint. The tie goes to the lower-gain world. -/
def wrong (a long : Bool) : Set ((Bool × Bool) → ℝ) :=
  if a then {y | score y ≤ midpoint long} else {y | midpoint long < score y}

theorem wrong_measurable (a long : Bool) : MeasurableSet (wrong a long) := by
  have sm : Measurable score := ((measurable_pi_apply (true,true)).sub
    (measurable_pi_apply (true,false))).sub ((measurable_pi_apply (false,true)).sub
    (measurable_pi_apply (false,false)))
  cases a
  · exact measurableSet_lt measurable_const sm
  · exact measurableSet_le sm measurable_const

/-- One pair of programs, finite central second moment and a supplied variance cap.
All four endpoint coordinates may be correlated. The output bounds either world's
conditional error, uniformly over its admitted physical and constant-offset nuisance. -/
theorem finite_pair (a long : Bool) (O S z : Bool → ℝ → ℝ) {φ invTau α center V : ℝ}
    (ph : |φ| ≤ 1) (tau : |invTau| ≤ 1) (lg : |α| ≤ 1/2)
    (run : ∀ j, PositiveSolution j a φ invTau α center (init j) (O j) (S j) (z j))
    (P : Measure ((Bool × Bool) → ℝ)) [IsProbabilityMeasure P] (offset : Bool → ℝ)
    (intg : ∀ i, Integrable (fun y => y i) P)
    (link : ∀ j k, means P j k=endpoints S (horizon long) j k+offset j)
    (second : Integrable (fun y => (score y-(∫ x, score x ∂P))^2) P)
    (cap : (∫ y, (score y-(∫ x, score x ∂P))^2 ∂P) ≤ V) :
    P.real (wrong a long) ≤ V/(margin long)^2 := by
  obtain ⟨pos,low,high⟩ := nominal_margins long
  have bounds := abs_le.mp (robust_mean a long O S z ph tau lg run _ offset link)
  apply error_of_margin P score _ pos _ second cap
  intro y hy
  rw [score_mean P intg]
  cases a
  · change midpoint long < score y at hy
    exact le_trans (by linarith only [hy,bounds.2,low]) (le_abs_self _)
  · change score y ≤ midpoint long at hy
    exact le_trans (by linarith only [hy,bounds.1,high]) (neg_le_abs _)

/-- A sufficient conditional design budget for 5% error in each world.
The cap is on the standard deviation of the entire mixed score: 0.37 µK
at 1/512 s or 0.63 µK at 1/256 s. -/
theorem five_percent {risk V : ℝ} (long : Bool) (bound : risk ≤ V/(margin long)^2)
    (budget : V ≤ ((if long then (63:ℝ) else 37)/100000000)^2) : risk ≤ 1/20 := by
  apply bound.trans
  cases long <;> norm_num [margin] at budget ⊢ <;> linarith

end
end CVTL.Identifiability.ContactFinite
