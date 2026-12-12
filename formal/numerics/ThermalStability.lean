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

/-- A supporting sign for the right derivative of an absolute error,
    including at a zero of the error. -/
theorem exists_abs_rightDerivative {f : ℝ → ℝ} {d t : ℝ}
    (hd : HasDerivWithinAt f d (Ici t) t) :
    ∃ s : ℝ, |s| ≤ 1 ∧ s * f t = |f t| ∧
      HasDerivWithinAt (fun u => |f u|) (s * d) (Ici t) t := by
  refine ⟨selector (f t) d, selector_bounds _ _, ?_, abs_rightDerivative hd⟩
  rcases lt_trichotomy (f t) 0 with neg | zero | pos
  · simp [selector_neg neg, abs_of_neg neg]
  · simp [zero]
  · simp [selector_pos pos, abs_of_pos pos]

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
    (∑ i, selector (x i - y i) (v i) * (n.rhs x i - n.rhs y i)) ≤
      -(∑ i, |n.exterior i (x i) - n.exterior i (y i)|) := by
  rw [pairing]
  have exterior (i : ι) : selector (x i - y i) (v i) * (n.exterior i (x i) - n.exterior i (y i)) =
      -|n.exterior i (x i) - n.exterior i (y i)| := by
    rcases lt_trichotomy (x i) (y i) with lt | eq | gt
    · rw [selector_neg (sub_neg.mpr lt), abs_of_nonneg (sub_nonneg.mpr (loss i lt.le))]
      ring
    · simp [eq]
    · rw [selector_pos (sub_pos.mpr gt), one_mul, abs_of_nonpos (sub_nonpos.mpr (loss i gt.le)), neg_neg]
  simp_rw [exterior, Finset.sum_neg_distrib]
  apply add_le_of_nonpos_right
  apply Finset.sum_nonpos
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

/-- A dissipative exterior controls accumulated errors in its rates as well
    as state error. A continuously accumulated rate below the sum of absolute
    exterior discrepancies may be charged against the same defect budget. -/
theorem reconstructionWithLoss (model : ℝ → Network ι κ) (x y r : ℝ → ι → ℝ)
    (lossIntegral lossDerivative : ℝ → ℝ)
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
    (loss_cont : ContinuousOn lossIntegral (Icc a b))
    (loss_deriv : ∀ t ∈ Ico a b, HasDerivWithinAt lossIntegral (lossDerivative t) (Ici t) t)
    (loss_bound : ∀ t ∈ Ico a b, lossDerivative t ≤
      ∑ i, |(model t).exterior i (x t i) - (model t).exterior i (y t i)|)
    (loss_start : lossIntegral a ≤ 0)
    (initial_bound : (∑ i, |x a i - y a i|) ≤ initial)
    (defect_bound : ∀ t ∈ Ico a b, (∑ i, |r t i|) ≤ defect) :
    ∀ t ∈ Icc a b, (∑ i, |x t i - y t i|) + lossIntegral t ≤ initial + defect * (t - a) := by
  let v t i := (model t).rhs (x t) i - ((model t).rhs (y t) i + r t i)
  let error t := ∑ i, |x t i - y t i|
  let rightDerivative t := ∑ i, selector (x t i - y t i) (v t i) * v t i
  have errorCont : ContinuousOn error (Icc a b) :=
    continuousOn_finsetSum _ (fun i _ => ((x_cont i).sub (y_cont i)).abs)
  have right (t : ℝ) (ht : t ∈ Ico a b) :
      HasDerivWithinAt (fun u => error u + lossIntegral u) (rightDerivative t + lossDerivative t) (Ici t) t := by
    have errDerivative : HasDerivWithinAt error (rightDerivative t) (Ici t) t :=
      HasDerivWithinAt.fun_sum (fun i _ => abs_rightDerivative ((x_deriv t ht i).sub (y_deriv t ht i)))
    exact errDerivative.add (loss_deriv t ht)
  have bound (t : ℝ) (ht : t ∈ Ico a b) :
      rightDerivative t + lossDerivative t ≤ 0 * (error t + lossIntegral t) + defect := by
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
    linarith only [dissipates, remainder, loss_bound t ht]
  have start : error a + lossIntegral a ≤ initial := by
    exact (add_le_add initial_bound loss_start).trans_eq (add_zero _)
  have comparison := le_gronwallBound_of_liminf_deriv_right_le (errorCont.add loss_cont)
    (fun t ht _ hr => (right t ht).liminf_right_slope_le hr) start bound
  simpa only [gronwallBound_K0, error, Pi.add_apply] using comparison

/-- In the absence of a separately accumulated loss, this reduces to the
    defect bound on separation of enthalpy trajectories. -/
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
  have bound := reconstructionWithLoss model x y r (fun _ => 0) (fun _ => 0)
    send receive loss x_cont y_cont x_deriv y_deriv continuousOn_const
    (fun t _ => (hasDerivAt_const t (0 : ℝ)).hasDerivWithinAt)
    (fun t _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) le_rfl initial_bound defect_bound
  simpa only [add_zero] using bound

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

/-- A solution starting on or below a face stays below it when its
    right derivative is nonpositive on and beyond that face. -/
theorem staysBelow {x dx : ℝ → ℝ} {a b hi : ℝ}
    (cont : ContinuousOn x (Icc a b))
    (derivative : ∀ t ∈ Ico a b, HasDerivWithinAt x (dx t) (Ici t) t)
    (initial : x a ≤ hi)
    (inward : ∀ t ∈ Ico a b, hi ≤ x t → dx t ≤ 0) :
    ∀ t ∈ Icc a b, x t ≤ hi := by
  let excess t := (|x t - hi| + (x t - hi)) / 2
  let rate t := (selector (x t - hi) (dx t) * dx t + dx t) / 2
  have diffCont : ContinuousOn (fun t => x t - hi) (Icc a b) := cont.sub continuousOn_const
  have excessCont : ContinuousOn excess (Icc a b) :=
    (diffCont.abs.add diffCont).div_const 2
  have derivExcess (t : ℝ) (ht : t ∈ Ico a b) : HasDerivWithinAt excess (rate t) (Ici t) t := by
    have diffDerivative := (derivative t ht).sub_const hi
    exact ((abs_rightDerivative diffDerivative).add diffDerivative).div_const 2
  have initiallyZero : excess a ≤ 0 := by
    simp [excess, abs_of_nonpos (sub_nonpos.mpr initial)]
  have rateBound (t : ℝ) (ht : t ∈ Ico a b) : rate t ≤ 0 * excess t + 0 := by
    dsimp [rate]
    rw [zero_mul, add_zero, show selector (x t - hi) (dx t) * dx t + dx t =
      (selector (x t - hi) (dx t) + 1) * dx t by ring]
    by_cases under : x t < hi
    · rw [selector_neg (sub_neg.mpr under)]
      norm_num
    · have h : 0 ≤ selector (x t - hi) (dx t) + 1 := by
        linarith only [(abs_le.mp (selector_bounds (x t - hi) (dx t))).1]
      exact div_nonpos_of_nonpos_of_nonneg
        (mul_nonpos_of_nonneg_of_nonpos h (inward t ht (le_of_not_gt under))) (by norm_num)
  have bound := le_gronwallBound_of_liminf_deriv_right_le excessCont
    (fun t ht _ h => (derivExcess t ht).liminf_right_slope_le h) initiallyZero rateBound
  intro t ht
  have h : excess t ≤ 0 := by simpa [gronwallBound_K0] using bound t ht
  dsimp [excess] at h
  linarith only [h, le_abs_self (x t - hi)]

omit [Fintype ι] in
/-- Inward-facing fluxes of the clipped IVP certify support even when the
    initial enthalpy is exactly at a boundary of the material table. -/
theorem Network.rectangularInvariant (model : ℝ → Network ι κ) (x : ℝ → ι → ℝ)
    {lo hi : ι → ℝ} {a b : ℝ} (ordered : ∀ i, lo i ≤ hi i)
    (cont : ∀ i, ContinuousOn (fun t => x t i) (Icc a b))
    (derivative : ∀ t ∈ Ico a b, ∀ i,
      HasDerivWithinAt (fun u => x u i) (((model t).clipped lo hi ordered).rhs (x t) i) (Ici t) t)
    (initial : ∀ i, x a i ∈ Icc (lo i) (hi i))
    (upper : ∀ t ∈ Ico a b, ∀ y, (∀ i, y i ∈ Icc (lo i) (hi i)) →
      ∀ i, y i = hi i → (model t).rhs y i ≤ 0)
    (lower : ∀ t ∈ Ico a b, ∀ y, (∀ i, y i ∈ Icc (lo i) (hi i)) →
      ∀ i, y i = lo i → 0 ≤ (model t).rhs y i) :
    ∀ t ∈ Icc a b, ∀ i, x t i ∈ Icc (lo i) (hi i) := by
  let project t i := (projIcc (lo i) (hi i) (ordered i) (x t i) : ℝ)
  have supported (t : ℝ) (i : ι) : project t i ∈ Icc (lo i) (hi i) := Subtype.property _
  intro t ht i
  have upperBound := staysBelow (cont i) (fun u hu => derivative u hu i) (initial i).2
    (fun u hu high => upper u hu (project u) (supported u) i (by
      dsimp [project]
      rw [projIcc_of_right_le _ high]))
  have lowerBound := staysBelow (cont i).neg (fun u hu => (derivative u hu i).neg)
    (neg_le_neg (initial i).1)
    (fun u hu low => neg_nonpos.mpr (lower u hu (project u) (supported u) i (by
      dsimp [project]
      rw [projIcc_of_le_left _ (neg_le_neg_iff.mp low)])))
  exact ⟨neg_le_neg_iff.mp (lowerBound t ht), upperBound t ht⟩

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

/-- The nonnegative diagonal of an implicit time step gives a resolvent
    error bound from the residual at a trial state. -/
theorem implicitStageResidual (n : Network ι κ) (y x b : ι → ℝ)
    {a : ℝ} (ha : 0 ≤ a)
    (send : ∀ e, Monotone (n.fromPotential e))
    (receive : ∀ e, Monotone (n.toPotential e))
    (loss : ∀ i, Antitone (n.exterior i))
    (root : ∀ i, x i - a * n.rhs x i = b i) :
    (∑ i, |y i - x i|) + a * (∑ i, |n.exterior i (y i) - n.exterior i (x i)|) ≤
      ∑ i, |y i - a * n.rhs y i - b i| := by
  let s := fun i => selector (y i - x i) 0
  have supports (i : ι) : s i * (y i - x i) = |y i - x i| := by
    rcases lt_trichotomy (y i - x i) 0 with h | h | h
    · simp [s, selector_neg h, abs_of_neg h]
    · simp [h]
    · simp [s, selector_pos h, abs_of_pos h]
  have term (i : ι) : |y i - x i| - a * (s i * (n.rhs y i - n.rhs x i)) ≤
      |y i - a * n.rhs y i - b i| := by
    rw [← supports i]
    calc
      _ = s i * (y i - a * n.rhs y i - b i) := by rw [← root i]; ring
      _ ≤ _ := (le_abs_self _).trans (by
        rw [abs_mul]
        simpa using mul_le_mul_of_nonneg_right (selector_bounds (y i - x i) 0)
          (abs_nonneg (y i - a * n.rhs y i - b i)))
  have ht := Finset.sum_le_sum (s := Finset.univ) (fun i _ => term i)
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at ht
  have hd := mul_le_mul_of_nonneg_left (dissipative n y x (fun _ => 0) send receive loss) ha
  change a * (∑ i, s i * (n.rhs y i - n.rhs x i)) ≤ _ at hd
  rw [mul_neg] at hd
  linarith only [ht, hd]

/-- A componentwise nonpositive additive source preserves ordering against a
    supersolution. The signed difference may start strictly below zero. -/
theorem subsolutionBelowNetwork (model : ℝ → Network ι κ) (x y r : ℝ → ι → ℝ)
    {a b : ℝ} (send : ∀ t e, Monotone ((model t).fromPotential e))
    (receive : ∀ t e, Monotone ((model t).toPotential e))
    (loss : ∀ t i, Antitone ((model t).exterior i))
    (cont : ∀ i, ContinuousOn (fun t => x t i - y t i) (Icc a b))
    (ode : ∀ t ∈ Ico a b, ∀ i, HasDerivWithinAt (fun u => x u i - y u i)
      ((model t).rhs (x t) i - (model t).rhs (y t) i + r t i) (Ici t) t)
    (source : ∀ t ∈ Ico a b, ∀ i, r t i ≤ 0)
    (initial : ∀ i, x a i ≤ y a i) : ∀ t ∈ Icc a b, ∀ i, x t i ≤ y t i := by
  let z t i := x t i - y t i
  let f t i := (model t).rhs (x t) i - (model t).rhs (y t) i
  let v t i := f t i + r t i
  let s t i := selector (z t i) (v t i)
  let excess t := ∑ i, (|z t i| + z t i)
  let d t := ∑ i, (s t i * v t i + v t i)
  have hc : ContinuousOn excess (Icc a b) :=
    continuousOn_finsetSum _ (fun i _ => (cont i).abs.add (cont i))
  have hd (t) (ht : t ∈ Ico a b) : HasDerivWithinAt excess (d t) (Ici t) t :=
    HasDerivWithinAt.fun_sum (fun i _ => (abs_rightDerivative (ode t ht i)).add (ode t ht i))
  have bound (t) (ht : t ∈ Ico a b) : d t ≤ 0 * excess t + 0 := by
    let ext i := (model t).exterior i (x t i) - (model t).exterior i (y t i)
    have mass : (∑ i, f t i) = ∑ i, ext i := by
      simpa [f, ext] using pairing (model t) (x t) (y t) (fun _ => 1)
    have damp : (∑ i, s t i * f t i) ≤ -(∑ i, |ext i|) :=
      dissipative (model t) (x t) (y t) (v t) (send t) (receive t) (loss t)
    have remainder : ∑ i, (s t i + 1) * r t i ≤ 0 := Finset.sum_nonpos (fun i _ =>
      mul_nonpos_of_nonneg_of_nonpos (by
        have h : -1 ≤ s t i := (abs_le.mp (selector_bounds _ _)).1
        linarith only [h]) (source t ht i))
    have row i : s t i * v t i + v t i =
        (s t i * f t i + f t i) + (s t i + 1) * r t i := by dsimp [v]; ring
    dsimp only [d]
    simp_rw [row]
    simp only [Finset.sum_add_distrib, zero_mul, add_zero, mass]
    linarith only [damp, remainder, Finset.sum_le_sum (s := Finset.univ) (fun i _ => le_abs_self (ext i))]
  have start : excess a ≤ 0 := by simp [excess, z, abs_of_nonpos (sub_nonpos.mpr (initial _))]
  have h := le_gronwallBound_of_liminf_deriv_right_le hc
    (fun t ht _ limit => (hd t ht).liminf_right_slope_le limit) start bound
  intro t ht i
  have total : excess t ≤ 0 := (h t ht).trans_eq (gronwallBound_ε0_δ0 ..)
  have single : |z t i| + z t i ≤ excess t := Finset.single_le_sum
    (f := fun j => |z t j| + z t j) (fun j _ => by linarith only [neg_abs_le (z t j)]) (Finset.mem_univ i)
  apply sub_nonpos.mp
  change z t i ≤ 0
  linarith only [single, total, le_abs_self (z t i)]

end CVTL.ThermalStability
