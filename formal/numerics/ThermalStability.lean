import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.ODE.Gronwall
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Order.Interval.Set.ProjIcc
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
An a posteriori bound for a finite thermal network in enthalpy coordinates.
Each internal heat flow is a difference of nondecreasing endpoint potentials.
External rates are nonincreasing in local enthalpy. On a continuous segment,
the sum of absolute enthalpy errors grows by at most the integral of the
reconstruction defect. The uniform-defect version below has no exponential
amplification. Verification of the reconstruction stays a separate obligation.
-/
namespace CVTL.ThermalStability

open Filter Set
open scoped Topology

private noncomputable def selector (x v : ℝ) : ℝ :=
  if x < 0 then -1 else if 0 < x then 1 else if v < 0 then -1 else 1

private lemma selector_bounds (x v : ℝ) : |selector x v| ≤ 1 := by
  unfold selector
  split_ifs <;> norm_num

private lemma selector_pos {x v : ℝ} (pos : 0 < x) : selector x v = 1 := by
  simp [selector, not_lt.mpr pos.le, pos]

private lemma selector_neg {x v : ℝ} (neg : x < 0) : selector x v = -1 := by
  simp [selector, neg]

private lemma abs_rightDerivative {f : ℝ → ℝ} {d t : ℝ}
    (hd : HasDerivWithinAt f d (Ici t) t) :
    HasDerivWithinAt (fun u => |f u|) (selector (f t) d * d) (Ici t) t := by
  rcases lt_trichotomy (f t) 0 with neg | zero | pos
  · rw [selector_neg neg]
    exact (hasDerivAt_abs_neg neg).comp_hasDerivWithinAt t hd
  · have rightDerivative : HasDerivWithinAt (fun u => |f u|) |d| (Ici t) t := by
      rw [← hasDerivWithinAt_Ioi_iff_Ici,
        hasDerivWithinAt_iff_tendsto_slope' (s := Ioi t) self_notMem_Ioi]
      have h := (hasDerivWithinAt_iff_tendsto_slope' (s := Ioi t) self_notMem_Ioi).mp hd.Ioi_of_Ici
      apply h.abs.congr' ?_
      filter_upwards [self_mem_nhdsWithin (a := t) (s := Ioi t)] with u hu
      rw [slope_def_field, slope_def_field, zero, abs_zero, sub_zero, sub_zero,
        abs_div, abs_of_pos (sub_pos.mpr hu)]
    have equals : selector (f t) d * d = |d| := by
      rw [zero]
      by_cases neg : d < 0
      · simp [selector, neg, abs_of_neg neg]
      · simp [selector, neg, abs_of_nonneg (le_of_not_gt neg)]
    rwa [equals]
  · rw [selector_pos pos]
    exact (hasDerivAt_abs_pos pos).comp_hasDerivWithinAt t hd

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]

structure Network (ι κ : Type*) where
  fromNode : κ → ι
  toNode : κ → ι
  fromPotential : κ → ℝ → ℝ
  toPotential : κ → ℝ → ℝ
  exterior : ι → ℝ → ℝ

def Network.transfer (n : Network ι κ) (e : κ) (x : ι → ℝ) : ℝ :=
  n.fromPotential e (x (n.fromNode e)) - n.toPotential e (x (n.toNode e))

private def Network.incidence (n : Network ι κ) (i : ι) (e : κ) : ℝ :=
  (if n.toNode e = i then 1 else 0) - (if n.fromNode e = i then 1 else 0)

def Network.rhs (n : Network ι κ) (x : ι → ℝ) (i : ι) : ℝ :=
  n.exterior i (x i) + ∑ e, n.incidence i e * n.transfer e x

private lemma pairing (n : Network ι κ) (x y weights : ι → ℝ) :
    (∑ i, weights i * (n.rhs x i - n.rhs y i)) =
      (∑ i, weights i * (n.exterior i (x i) - n.exterior i (y i))) +
      ∑ e, (weights (n.toNode e) - weights (n.fromNode e)) *
        (n.transfer e x - n.transfer e y) := by
  have diff (i : ι) : n.rhs x i - n.rhs y i =
      (n.exterior i (x i) - n.exterior i (y i)) +
      ∑ e, n.incidence i e * (n.transfer e x - n.transfer e y) := by
    simp only [Network.rhs, mul_sub, Finset.sum_sub_distrib]
    ring
  simp_rw [diff, mul_add, Finset.mul_sum, Finset.sum_add_distrib]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun e _ => ?_)
  simp_rw [← mul_assoc]
  rw [← Finset.sum_mul]
  congr 1
  simp [Network.incidence, mul_sub, Finset.sum_sub_distrib, mul_ite]

private lemma ordered_selectors {x₁ x₂ d₁ d₂ : ℝ}
    (ordered : selector x₁ d₁ < selector x₂ d₂) : x₁ ≤ 0 ∧ 0 ≤ x₂ := by
  constructor
  · by_contra! pos
    rw [selector_pos pos] at ordered
    exact (not_lt_of_ge ((le_abs_self _).trans (selector_bounds _ _))) ordered
  · by_contra! neg
    rw [selector_neg neg] at ordered
    exact (not_lt_of_ge (abs_le.mp (selector_bounds _ _)).1) ordered

private lemma dissipative (n : Network ι κ) (x y v : ι → ℝ)
    (send : ∀ e, Monotone (n.fromPotential e))
    (receive : ∀ e, Monotone (n.toPotential e))
    (loss : ∀ i, Antitone (n.exterior i)) :
    (∑ i, selector (x i - y i) (v i) * (n.rhs x i - n.rhs y i)) ≤ 0 := by
  rw [pairing]
  apply add_nonpos
  · apply Finset.sum_nonpos
    intro i _
    rcases lt_trichotomy (x i) (y i) with lt | eq | gt
    · rw [selector_neg (sub_neg.mpr lt)]
      nlinarith only [loss i lt.le]
    · simp [eq]
    · rw [selector_pos (sub_pos.mpr gt), one_mul]
      exact sub_nonpos.mpr (loss i gt.le)
  · apply Finset.sum_nonpos
    intro e _
    let i := n.fromNode e
    let j := n.toNode e
    let si := selector (x i - y i) (v i)
    let sj := selector (x j - y j) (v j)
    change (sj - si) *
      ((n.fromPotential e (x i) - n.toPotential e (x j)) -
        (n.fromPotential e (y i) - n.toPotential e (y j))) ≤ 0
    rcases lt_trichotomy si sj with lt | eq | gt
    · obtain ⟨le_i, le_j⟩ := ordered_selectors lt
      exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr lt.le) (by
        linarith only [send e (sub_nonpos.mp le_i), receive e (sub_nonneg.mp le_j)])
    · simp [eq]
    · obtain ⟨le_j, le_i⟩ := ordered_selectors gt
      exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr gt.le) (by
        linarith only [send e (sub_nonneg.mp le_i), receive e (sub_nonpos.mp le_j)])

/-- The exact thermal trajectory and the reconstruction are continuous on
    this segment. The supplied defect bound is in total watts in the L1 norm;
    the resulting separation of the enthalpy vectors is in joules. -/
theorem reconstructionError (model : ℝ → Network ι κ) (x y r : ℝ → ι → ℝ)
    {a b initial defect : ℝ}
    (send : ∀ t e, Monotone ((model t).fromPotential e))
    (receive : ∀ t e, Monotone ((model t).toPotential e))
    (loss : ∀ t i, Antitone ((model t).exterior i))
    (x_cont : ∀ i, ContinuousOn (fun t => x t i) (Icc a b))
    (y_cont : ∀ i, ContinuousOn (fun t => y t i) (Icc a b))
    (x_deriv : ∀ t ∈ Ico a b, ∀ i,
      HasDerivWithinAt (fun u => x u i) ((model t).rhs (x t) i) (Ici t) t)
    (y_deriv : ∀ t ∈ Ico a b, ∀ i,
      HasDerivWithinAt (fun u => y u i) ((model t).rhs (y t) i + r t i) (Ici t) t)
    (initial_bound : (∑ i, |x a i - y a i|) ≤ initial)
    (defect_bound : ∀ t ∈ Ico a b, (∑ i, |r t i|) ≤ defect) :
    ∀ t ∈ Icc a b, (∑ i, |x t i - y t i|) ≤ initial + defect * (t - a) := by
  let v t i := (model t).rhs (x t) i - ((model t).rhs (y t) i + r t i)
  let error t := ∑ i, |x t i - y t i|
  let rightDerivative t := ∑ i, selector (x t i - y t i) (v t i) * v t i
  have cont : ContinuousOn error (Icc a b) :=
    continuousOn_finsetSum _ (fun i _ => ((x_cont i).sub (y_cont i)).abs)
  have right (t : ℝ) (ht : t ∈ Ico a b) :
      HasDerivWithinAt error (rightDerivative t) (Ici t) t :=
    HasDerivWithinAt.fun_sum (fun i _ => abs_rightDerivative ((x_deriv t ht i).sub (y_deriv t ht i)))
  have bound (t : ℝ) (ht : t ∈ Ico a b) : rightDerivative t ≤ 0 * error t + defect := by
    have separation : ∀ i, v t i = (model t).rhs (x t) i - (model t).rhs (y t) i - r t i :=
      fun i => by dsimp [v]; ring
    have errorTerm (i : ι) : selector (x t i - y t i) (v t i) * -(r t i) ≤ |r t i| := by
      calc
        _ ≤ |selector (x t i - y t i) (v t i) * -(r t i)| := le_abs_self _
        _ ≤ _ := by
          rw [abs_mul, abs_neg]
          simpa using mul_le_mul_of_nonneg_right (selector_bounds (x t i - y t i) (v t i)) (abs_nonneg _)
    have rewrite_i (i : ι) : selector (x t i - y t i) (v t i) * v t i =
        selector (x t i - y t i) (v t i) * ((model t).rhs (x t) i - (model t).rhs (y t) i) +
        selector (x t i - y t i) (v t i) * -(r t i) := by
      conv_lhs => arg 2; rw [separation]
      ring
    dsimp only [rightDerivative]
    simp_rw [rewrite_i, Finset.sum_add_distrib]
    have dissipates := dissipative (model t) (x t) (y t) (v t) (send t) (receive t) (loss t)
    have remainder := (Finset.sum_le_sum (fun i _ => errorTerm i)).trans (defect_bound t ht)
    linarith
  have comparison := le_gronwallBound_of_liminf_deriv_right_le cont
    (fun t ht _ hr => (right t ht).liminf_right_slope_le hr) initial_bound bound
  simpa only [gronwallBound_K0, error] using comparison

/-- Local bounds along consecutive segments add. A mismatch between two
    reconstructions at a shared endpoint is charged to that segment's jump. -/
theorem accumulateSegments (error jump duration defect : ℕ → ℝ)
    (step : ∀ i, error (i + 1) ≤ error i + defect i * duration i + jump i) (n : ℕ) :
    error n ≤ error 0 + ∑ i ∈ Finset.range n, (defect i * duration i + jump i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ]
    linarith only [step n, ih]

/-- Extend the thermal field by projecting each enthalpy coordinate onto
    its material support. These are mathematical extensions of the potentials. -/
noncomputable def Network.clipped (n : Network ι κ) (lo hi : ι → ℝ)
    (ordered : ∀ i, lo i ≤ hi i) : Network ι κ where
  fromNode := n.fromNode
  toNode := n.toNode
  fromPotential e x := n.fromPotential e
    (projIcc (lo (n.fromNode e)) (hi (n.fromNode e)) (ordered (n.fromNode e)) x)
  toPotential e x := n.toPotential e
    (projIcc (lo (n.toNode e)) (hi (n.toNode e)) (ordered (n.toNode e)) x)
  exterior i x := n.exterior i (projIcc (lo i) (hi i) (ordered i) x)

omit [Fintype ι] in
theorem Network.clippedAgreement (n : Network ι κ) {lo hi x : ι → ℝ}
    (ordered : ∀ i, lo i ≤ hi i) (supported : ∀ i, x i ∈ Icc (lo i) (hi i)) :
    (n.clipped lo hi ordered).rhs x = n.rhs x := by
  funext i
  unfold Network.rhs Network.transfer
  simp [Network.clipped, Network.incidence, projIcc_of_mem _ (supported _)]
  rfl

omit [Fintype ι] [Fintype κ] [DecidableEq ι] in
theorem Network.clippedMonotonicity (n : Network ι κ) {lo hi : ι → ℝ}
    (ordered : ∀ i, lo i ≤ hi i)
    (send : ∀ e, MonotoneOn (n.fromPotential e) (Icc (lo (n.fromNode e)) (hi (n.fromNode e))))
    (receive : ∀ e, MonotoneOn (n.toPotential e) (Icc (lo (n.toNode e)) (hi (n.toNode e))))
    (loss : ∀ i, AntitoneOn (n.exterior i) (Icc (lo i) (hi i))) :
    let m := n.clipped lo hi ordered
    (∀ e, Monotone (m.fromPotential e)) ∧ (∀ e, Monotone (m.toPotential e)) ∧
      ∀ i, Antitone (m.exterior i) := by
  refine ⟨?_, ?_, ?_⟩
  · intro e a b le
    exact send e (Subtype.property _) (Subtype.property _) (monotone_projIcc (ordered _) le)
  · intro e a b le
    exact receive e (Subtype.property _) (Subtype.property _) (monotone_projIcc (ordered _) le)
  · intro i a b le
    exact loss i (Subtype.property _) (Subtype.property _) (monotone_projIcc (ordered _) le)

omit [DecidableEq ι] in
/-- An L1 error envelope smaller than the enthalpy margin certifies support
    coordinate by coordinate for a trajectory of the extended system. -/
theorem supportFromMargin {lo hi x y : ι → ℝ} {error : ℝ}
    (gap : (∑ i, |x i - y i|) ≤ error)
    (margin : ∀ i, lo i + error ≤ y i ∧ y i + error ≤ hi i) :
    ∀ i, x i ∈ Icc (lo i) (hi i) := by
  intro i
  have single := Finset.single_le_sum (f := fun j => |x j - y j|)
    (fun j (_ : j ∈ Finset.univ) => abs_nonneg _) (Finset.mem_univ i)
  obtain ⟨left, right⟩ := abs_le.mp (single.trans gap)
  exact ⟨by linarith only [left, (margin i).1], by linarith only [right, (margin i).2]⟩

/-- A contact law linear in mean temperature is separable in the two endpoint
    temperatures. This includes the contact law used by Bench C. -/
noncomputable def affineContactPotential (gain reference slope temperature : ℝ) : ℝ :=
  gain * ((1 - slope * reference) * temperature + slope * temperature ^ 2 / 2)

theorem affineContactDifference (gain reference slope a b : ℝ) :
    gain * (1 + slope * ((a + b) / 2 - reference)) * (a - b) =
      affineContactPotential gain reference slope a - affineContactPotential gain reference slope b := by
  unfold affineContactPotential
  ring

theorem affineContactMonotone {gain reference slope : ℝ}
    (positive : 0 ≤ gain) (slopePositive : 0 ≤ slope) (linearPositive : 0 ≤ 1 - slope * reference) :
    MonotoneOn (affineContactPotential gain reference slope) (Ici 0) := by
  intro a ha b hb le
  exact mul_le_mul_of_nonneg_left (add_le_add
    (mul_le_mul_of_nonneg_left le linearPositive)
    (div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ ha le 2) slopePositive) (by norm_num))) positive

/-- Convert an enthalpy gap to a temperature gap on a material interval with
    a certified positive lower bound on total heat capacity. -/
theorem temperatureError {enthalpy : ℝ → ℝ} {capacity energy : ℝ} {s : Set ℝ} {x y : ℝ}
    (capacityPositive : 0 < capacity) (hx : x ∈ s) (hy : y ∈ s)
    (increment : ∀ a ∈ s, ∀ b ∈ s, a ≤ b →
      capacity * (b - a) ≤ enthalpy b - enthalpy a)
    (gap : |enthalpy x - enthalpy y| ≤ energy) :
    |x - y| ≤ energy / capacity := by
  have forward {a b : ℝ} (ha : a ∈ s) (hb : b ∈ s) (ordered : a ≤ b)
      (gap' : |enthalpy b - enthalpy a| ≤ energy) : |b - a| ≤ energy / capacity := by
    rw [abs_of_nonneg (sub_nonneg.mpr ordered), le_div_iff₀ capacityPositive, mul_comm]
    exact (increment a ha b hb ordered).trans ((le_abs_self _).trans gap')
  rcases le_total y x with h | h
  · exact forward hy hx h gap
  · rw [abs_sub_comm x y]
    exact forward hx hy h (by rwa [abs_sub_comm (enthalpy y)])

open MeasureTheory in
/-- A uniform pointwise power-error bound also bounds the error of the
    window average. It can include both trajectory and flux evaluation errors. -/
theorem meanPowerError {q reconstructed : ℝ → ℝ} {a b powerError : ℝ}
    (window : a < b) (hq : IntervalIntegrable q volume a b)
    (hr : IntervalIntegrable reconstructed volume a b)
    (gap : ∀ t ∈ Icc a b, |q t - reconstructed t| ≤ powerError) :
    |(∫ t in a..b, q t) / (b - a) - (∫ t in a..b, reconstructed t) / (b - a)| ≤ powerError := by
  have duration := sub_pos.mpr window
  have integralBound := intervalIntegral.norm_integral_le_of_norm_le_const
    (f := fun t => q t - reconstructed t) (a := a) (b := b) (C := powerError) (by
      intro t ht
      rw [uIoc_of_le window.le] at ht
      simpa only [Real.norm_eq_abs] using gap t ⟨ht.1.le, ht.2⟩)
  rw [← sub_div, ← intervalIntegral.integral_sub hq hr, abs_div, abs_of_pos duration]
  apply (div_le_iff₀ duration).2
  simpa only [abs_of_pos duration, Real.norm_eq_abs] using integralBound

end CVTL.ThermalStability
