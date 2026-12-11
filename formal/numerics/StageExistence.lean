import ThermalStability
import Mathlib.Order.FixedPoints
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Order.CompleteLatticeIntervals
import Mathlib.Topology.Instances.Real.Lemmas

open Set
namespace CVTL.ThermalStability
/-- Each row of the implicit equation has an increasing scalar left side and
an isotone, globally bounded right side. The brackets may depend on the row. -/
theorem existsImplicitBox {ι : Type*} (lo hi : ι → ℝ) (ordered : ∀ i, lo i ≤ hi i)
    (diag : ι → ℝ → ℝ) (gain : (ι → ℝ) → ι → ℝ)
    (increasing : ∀ i, StrictMono (diag i)) (cont : ∀ i, Continuous (diag i))
    (coop : Monotone gain)
    (bracket : ∀ x i, gain x i ∈ Icc (diag i (lo i)) (diag i (hi i))) :
    ∃ x : ι → ℝ, (∀ i, x i ∈ Icc (lo i) (hi i)) ∧ ∀ i, diag i (x i) = gain x i := by
  classical
  let : ∀ i, Fact (lo i ≤ hi i) := fun i => ⟨ordered i⟩
  let B := (i : ι) → Icc (lo i) (hi i)
  let val (x : B) : ι → ℝ := fun i => x i
  have inv (x : B) (i : ι) : ∃ t : Icc (lo i) (hi i), diag i t = gain (val x) i := by
    obtain ⟨t, ht, h⟩ := intermediate_value_Icc (ordered i) (cont i).continuousOn (bracket (val x) i)
    exact ⟨⟨t, ht⟩, h⟩
  let solve (x : B) (i : ι) := (inv x i).choose
  have spec (x : B) (i : ι) : diag i (solve x i) = gain (val x) i := (inv x i).choose_spec
  let step : B →o B := ⟨solve, by
    intro x y h i
    change (solve x i : ℝ) ≤ (solve y i : ℝ)
    apply (increasing i).le_iff_le.mp
    rw [spec, spec]
    exact coop (show val x ≤ val y from fun j => h j) i⟩
  refine ⟨val step.lfp, fun i => (step.lfp i).property, fun i => ?_⟩
  have eq : solve step.lfp i = step.lfp i := congrFun step.map_lfp i
  simpa only [eq] using spec step.lfp i
end CVTL.ThermalStability
namespace CVTL.ThermalStability
open Set
variable {ι κ : Type*} [Fintype κ] [DecidableEq ι]

private noncomputable def gain (n : Network ι κ) (x : ι → ℝ) (i : ι) :=
  ∑ e, ((if n.toNode e = i then n.fromPotential e (x (n.fromNode e)) else 0) +
    (if n.fromNode e = i then n.toPotential e (x (n.toNode e)) else 0))

private noncomputable def drain (n : Network ι κ) (i : ι) (t : ℝ) :=
  (∑ e, ((if n.toNode e = i then n.toPotential e t else 0) +
    (if n.fromNode e = i then n.fromPotential e t else 0))) - n.exterior i t

private lemma splitRhs (n : Network ι κ) (x : ι → ℝ) (i : ι) :
    n.rhs x i = gain n x i - drain n i (x i) := by
  unfold Network.rhs gain drain
  rw [sub_sub_eq_add_sub, add_comm _ (n.exterior i (x i)), add_sub_assoc]
  congr 1
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro e _
  change ((if n.toNode e = i then 1 else 0) - (if n.fromNode e = i then 1 else 0)) *
    n.transfer e x = _
  unfold Network.transfer
  by_cases h : n.toNode e = i <;> by_cases k : n.fromNode e = i <;> simp [h, k]; ring

/-- Global existence for bounded incoming potentials. Constant clipping gives
these bounds by evaluating each incoming potential at its material endpoints. -/
private theorem existsImplicitNetwork (n : Network ι κ) (b : ι → ℝ) {a : ℝ} (ha : 0 ≤ a)
    (send : ∀ e, Monotone (n.fromPotential e)) (recv : ∀ e, Monotone (n.toPotential e))
    (loss : ∀ i, Antitone (n.exterior i))
    (cs : ∀ e, Continuous (n.fromPotential e)) (cr : ∀ e, Continuous (n.toPotential e))
    (cl : ∀ i, Continuous (n.exterior i))
    (bounded : ∀ i, ∃ l u, ∀ x, gain n x i ∈ Icc l u) :
    ∃ x, ∀ i, x i - a * n.rhs x i = b i := by
  classical
  choose L U bound using bounded
  let G (x : ι → ℝ) (i : ι) := b i + a * gain n x i
  let D (i : ι) (t : ℝ) := t + a * drain n i t
  have dm (i : ι) : Monotone (drain n i) := by
    intro t s h
    apply sub_le_sub _ (loss i h)
    apply Finset.sum_le_sum
    intro e _
    split_ifs <;> gcongr <;> first | exact send _ h | exact recv _ h
  have inc (i : ι) : StrictMono (D i) := by
    intro t s h
    exact add_lt_add_of_lt_of_le h (mul_le_mul_of_nonneg_left (dm i h.le) ha)
  have cont (i : ι) : Continuous (D i) := by
    unfold D drain
    apply Continuous.add continuous_id
    apply Continuous.const_mul
    apply Continuous.sub _ (cl i)
    apply continuous_finsetSum
    intro e _
    split_ifs <;> fun_prop (disch := assumption)
  have gm : Monotone G := by
    intro x y h i
    unfold G
    apply add_le_add_right
    apply mul_le_mul_of_nonneg_left _ ha
    apply Finset.sum_le_sum
    intro e _
    split_ifs <;> gcongr <;> first | exact send _ (h _) | exact recv _ (h _)
  let lo i := min 0 (b i + a * L i - a * drain n i 0)
  let hi i := max 0 (b i + a * U i - a * drain n i 0)
  have hl i : lo i ≤ 0 := min_le_left _ _
  have hu i : 0 ≤ hi i := le_max_left _ _
  obtain ⟨x, _, hx⟩ := existsImplicitBox lo hi (fun i => (hl i).trans (hu i)) D G inc cont gm (by
    intro x i
    have low := mul_le_mul_of_nonneg_left (bound i x).1 ha
    have high := mul_le_mul_of_nonneg_left (bound i x).2 ha
    have dl := mul_le_mul_of_nonneg_left (dm i (hl i)) ha
    have du := mul_le_mul_of_nonneg_left (dm i (hu i)) ha
    have ll : lo i ≤ _ := min_le_right 0 (b i + a * L i - a * drain n i 0)
    have uu : _ ≤ hi i := le_max_right 0 (b i + a * U i - a * drain n i 0)
    constructor <;> unfold G D <;> linarith)
  refine ⟨x, fun i => ?_⟩
  rw [splitRhs, mul_sub]
  have h := hx i
  unfold G D at h
  linarith

theorem existsClippedImplicitStage (n : Network ι κ) (b lo hi : ι → ℝ)
    (ord : ∀ i, lo i ≤ hi i) {a : ℝ} (ha : 0 ≤ a)
    (send : ∀ e, MonotoneOn (n.fromPotential e) (Icc (lo (n.fromNode e)) (hi (n.fromNode e))))
    (recv : ∀ e, MonotoneOn (n.toPotential e) (Icc (lo (n.toNode e)) (hi (n.toNode e))))
    (loss : ∀ i, AntitoneOn (n.exterior i) (Icc (lo i) (hi i)))
    (cs : ∀ e, ContinuousOn (n.fromPotential e) (Icc (lo (n.fromNode e)) (hi (n.fromNode e))))
    (cr : ∀ e, ContinuousOn (n.toPotential e) (Icc (lo (n.toNode e)) (hi (n.toNode e))))
    (cl : ∀ i, ContinuousOn (n.exterior i) (Icc (lo i) (hi i))) :
    ∃ x, ∀ i, x i - a * (n.clipped lo hi ord).rhs x i = b i := by
  let m := n.clipped lo hi ord
  obtain ⟨sm, rm, lm⟩ := n.clippedMonotonicity ord send recv loss
  apply existsImplicitNetwork m b ha sm rm lm
  · intro e
    exact (cs e).domRestrict.comp continuous_projIcc
  · intro e
    exact (cr e).domRestrict.comp continuous_projIcc
  · intro i
    exact (cl i).domRestrict.comp continuous_projIcc
  · intro i
    refine ⟨gain n lo i, gain n hi i, fun x => ?_⟩
    let p (j : ι) : ℝ := projIcc (lo j) (hi j) (ord j) (x j)
    have hp (j : ι) : p j ∈ Icc (lo j) (hi j) := Subtype.property _
    change gain n lo i ≤ gain n p i ∧ gain n p i ≤ gain n hi i
    constructor <;> apply Finset.sum_le_sum <;> intro e _ <;> split_ifs <;> gcongr
    all_goals first
      | exact send _ ⟨le_rfl, ord _⟩ (hp _) (hp _).1
      | exact recv _ ⟨le_rfl, ord _⟩ (hp _) (hp _).1
      | exact send _ (hp _) ⟨ord _, le_rfl⟩ (hp _).2
      | exact recv _ (hp _) ⟨ord _, le_rfl⟩ (hp _).2

open Filter
open scoped Topology
/-- Fixed-candidate residual continuity implies continuity of the exact root,
including paths along which the source, diagonal or field varies. -/
theorem continuousImplicitStage {P : Type*} [TopologicalSpace P] [Fintype ι]
    (n : P → Network ι κ) (a : P → ℝ) (b x : P → ι → ℝ) (ha : ∀ p, 0 ≤ a p)
    (send : ∀ p e, Monotone ((n p).fromPotential e))
    (recv : ∀ p e, Monotone ((n p).toPotential e))
    (loss : ∀ p i, Antitone ((n p).exterior i))
    (root : ∀ p i, x p i - a p * (n p).rhs (x p) i = b p i)
    (fixedResidual : ∀ y i, Continuous (fun p => y i - a p * (n p).rhs y i - b p i)) :
    Continuous x := by
  apply continuous_pi
  intro i
  apply continuous_iff_continuousAt.mpr
  intro p
  let err (q : P) := ∑ j, |x p j - a q * (n q).rhs (x p) j - b q j|
  have cont : Continuous err := continuous_finsetSum _ (fun j _ => (fixedResidual (x p) j).abs)
  have zero : err p = 0 := by simp [err, root]
  apply tendsto_iff_dist_tendsto_zero.mpr
  apply squeeze_zero (fun q => dist_nonneg) _ (zero ▸ cont.continuousAt.tendsto)
  intro q
  rw [Real.dist_eq, abs_sub_comm]
  have h := implicitStageResidual (n q) (x p) (x q) (b q) (ha q) (send q) (recv q) (loss q) (root q)
  have single : |x p i - x q i| ≤ ∑ j, |x p j - x q j| :=
    Finset.single_le_sum (fun j _ => abs_nonneg (x p j - x q j)) (Finset.mem_univ i)
  exact single.trans ((le_add_of_nonneg_right (mul_nonneg (ha q)
    (Finset.sum_nonneg fun _ _ => abs_nonneg _))).trans h)
/-- A nonnegative implicit diagonal gives at most one solution. -/
theorem uniqueImplicitStage [Fintype ι] (n : Network ι κ) (x y b : ι → ℝ)
    {a : ℝ} (ha : 0 ≤ a)
    (send : ∀ e, Monotone (n.fromPotential e))
    (recv : ∀ e, Monotone (n.toPotential e))
    (loss : ∀ i, Antitone (n.exterior i))
    (rootX : ∀ i, x i - a * n.rhs x i = b i)
    (rootY : ∀ i, y i - a * n.rhs y i = b i) : x = y := by
  have residual := implicitStageResidual n x y b ha send recv loss rootY
  have total : ∑ i, |x i - y i| ≤ 0 := by
    exact (le_add_of_nonneg_right (mul_nonneg ha
      (Finset.sum_nonneg fun _ _ => abs_nonneg _))).trans (by simpa [rootX] using residual)
  funext i
  have bound : |x i-y i| ≤ 0 := (Finset.single_le_sum
    (f := fun j => |x j - y j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)).trans total
  exact sub_eq_zero.mp (abs_nonpos_iff.mp bound)

private noncomputable def causalTraj {P X : Type*} [TopologicalSpace P] [TopologicalSpace X]
    (row : (j : ℕ) → P → (Fin j → X) → X → Prop)
    (solve : ∀ j (past : Fin j → P → X), (∀ k, Continuous (past k)) →
      ∃ y : P → X, Continuous y ∧ ∀ p, row j p (fun k => past k p) (y p)) (j : ℕ) : {y : P → X // Continuous y} :=
  let past (k : Fin j) := (causalTraj row solve k.val).val
  let h := solve j past (fun k => (causalTraj row solve k.val).property)
  ⟨h.choose, h.choose_spec.1⟩
termination_by j

/-- A causal stage schedule only sees the completed rows. A continuous
single-row solver for continuous inputs constructs a continuous trajectory
at each finite row, also when a signed tableau combines earlier forces. -/
theorem existsContinuousCausalRows {P X : Type*} [TopologicalSpace P] [TopologicalSpace X]
    (row : (j : ℕ) → P → (Fin j → X) → X → Prop)
    (solve : ∀ j (past : Fin j → P → X), (∀ k, Continuous (past k)) →
      ∃ y : P → X, Continuous y ∧ ∀ p, row j p (fun k => past k p) (y p)) :
    ∃ traj : ℕ → P → X, (∀ j, Continuous (traj j)) ∧
      ∀ j p, row j p (fun k => traj k.val p) (traj j p) := by
  classical
  let traj := causalTraj row solve
  refine ⟨fun j => (traj j).val, fun j => (traj j).property, fun j p => ?_⟩
  let h := solve j (fun k => (traj k.val).val) (fun k => (traj k.val).property)
  have eq : (traj j).val = h.choose := by unfold traj; rw [causalTraj]
  change row j p _ ((traj j).val p)
  rw [eq]
  exact h.choose_spec.2 p
end CVTL.ThermalStability
