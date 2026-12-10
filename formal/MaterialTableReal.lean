import MaterialTable
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Topology.Algebra.Ring.Real

/-! On ℝ the quadratic primitive is continuous on each closed segment. The
intermediate value theorem supplies existence on the entire enthalpy range;
uniqueness already follows from the imported order theorem. -/
namespace CVTL.MaterialTable

open CVTL.MaterialEnthalpy Set
noncomputable section

def finalEnergy : List (Row ℝ) → ℝ → ℝ → ℝ
  | [], h₀, _ => h₀
  | r :: rs, h₀, a => finalEnergy rs (h h₀ r.width a r.rightCp 1) r.rightCp

/-- In the physical temperature coordinate the joined quadratic formulas are
    continuous at their common knot. The formula within each segment is used
    from its own side. The right row starts at the final energy of the left row. -/
theorem continuousAtKnot (l r : Row ℝ) (t₀ h₀ a : ℝ) :
    let knot := t₀ + l.width
    let knotH := h h₀ l.width a l.rightCp 1
    ContinuousAt (fun t => if t ≤ knot
      then h h₀ l.width a l.rightCp ((t - t₀) / l.width)
      else h knotH r.width l.rightCp r.rightCp ((t - knot) / r.width)) knot := by
  dsimp only
  apply Continuous.continuousAt
  apply Continuous.if_le
  · unfold h cp
    fun_prop
  · unfold h cp
    fun_prop
  · exact continuous_id
  · exact continuous_const
  · rintro _ rfl
    simp [ne_of_gt l.positiveWidth, h]

theorem rowPreimage (r : Row ℝ) (t₀ h₀ a e : ℝ)
    (lo : h₀ ≤ e) (hi : e ≤ h h₀ r.width a r.rightCp 1) :
    ∃ t, OnSegment r t₀ h₀ a t e := by
  let f := h h₀ r.width a r.rightCp
  have cont : Continuous f := by unfold f h cp; fun_prop
  have atZero : f 0 = h₀ := by simp [f, h]
  obtain ⟨u, hu, he⟩ :=
    intermediate_value_Icc (show (0 : ℝ) ≤ 1 by norm_num) cont.continuousOn
      (show e ∈ Icc (f 0) (f 1) from ⟨atZero.symm ▸ lo, hi⟩)
  exact ⟨t₀ + r.width * u, u, hu.1, hu.2, rfl, he.symm⟩

private theorem tablePreimage (rs : List (Row ℝ)) (t₀ h₀ a e : ℝ)
    (lo : h₀ ≤ e) (hi : e ≤ finalEnergy rs h₀ a) : ∃ t, Graph rs t₀ h₀ a t e := by
  induction rs generalizing t₀ h₀ a with
  | nil => exact ⟨t₀, rfl, le_antisymm hi lo⟩
  | cons r rs ih =>
    by_cases inFirst : e ≤ h h₀ r.width a r.rightCp 1
    · obtain ⟨t, ht⟩ := rowPreimage r t₀ h₀ a e lo inFirst
      exact ⟨t, Or.inl ht⟩
    · obtain ⟨t, ht⟩ := ih (t₀ + r.width) _ r.rightCp (le_of_not_ge inFirst) hi
      exact ⟨t, Or.inr ht⟩

/-- Every target enthalpy between the first and last prefix, inclusive, has
    exactly one represented temperature on the full finite table. -/
theorem fullRangeInverse (rs : List (Row ℝ)) (t₀ h₀ a e : ℝ) (aPos : 0 < a)
    (lo : h₀ ≤ e) (hi : e ≤ finalEnergy rs h₀ a) : ∃! t, Graph rs t₀ h₀ a t e := by
  obtain ⟨t, ht⟩ := tablePreimage rs t₀ h₀ a e lo hi
  exact ⟨t, ht, fun _ hs => inverseUnique aPos hs ht⟩

/-- On one cell the minimum endpoint heat capacity converts a specific
enthalpy residual into a bound in kelvins. Both values can be endpoints. -/
theorem rowInverseError {r : Row ℝ} {t₀ h₀ a shown ideal es ei : ℝ}
    (ha : 0 < a) (p : OnSegment r t₀ h₀ a shown es) (q : OnSegment r t₀ h₀ a ideal ei) :
    |shown - ideal| ≤ |es - ei| / min a r.rightCp := by
  have ordered (u v : ℝ) (u0 : 0 ≤ u) (uv : u ≤ v) (v1 : v ≤ 1) :
      |(t₀ + r.width * v) - (t₀ + r.width * u)| ≤
        |h h₀ r.width a r.rightCp v - h h₀ r.width a r.rightCp u| / min a r.rightCp := by
    have cpPos : 0 < min a r.rightCp := lt_min ha r.positiveCp
    have inc := (boundedIncrement (F := ℝ) h₀ r.positiveWidth u0 uv v1
      (min_le_left a r.rightCp) (min_le_right a r.rightCp)
      (le_max_left a r.rightCp) (le_max_right a r.rightCp)).1
    have dt : 0 ≤ r.width * (v-u) :=
      mul_nonneg r.positiveWidth.le (sub_nonneg.mpr uv)
    rw [show (t₀+r.width*v)-(t₀+r.width*u) = r.width*(v-u) by ring, abs_of_nonneg dt]
    rw [abs_of_nonneg ((mul_nonneg dt cpPos.le).trans inc), le_div_iff₀ cpPos]
    exact inc
  obtain ⟨u, u0, u1, rfl, rfl⟩ := p
  obtain ⟨v, v0, v1, rfl, rfl⟩ := q
  rcases le_total u v with uv | vu
  · rw [abs_sub_comm (t₀ + r.width * u), abs_sub_comm (h h₀ r.width a r.rightCp u)]
    exact ordered u v u0 uv v1
  · exact ordered v u v0 vu u1

/-- Check the target against both cell prefixes, then propagate the displayed
temperature's enthalpy residual through the exact inverse on that cell. -/
theorem rowReadoutBound {r : Row ℝ} {t₀ h₀ a shown es ei : ℝ}
    (ha : 0 < a) (p : OnSegment r t₀ h₀ a shown es)
    (lo : h₀ ≤ ei) (hi : ei ≤ h h₀ r.width a r.rightCp 1) :
    ∃ ideal, OnSegment r t₀ h₀ a ideal ei ∧ |shown - ideal| ≤ |es - ei| / min a r.rightCp := by
  obtain ⟨ideal, q⟩ := rowPreimage r t₀ h₀ a ei lo hi
  exact ⟨ideal, q, rowInverseError ha p q⟩

end
end CVTL.MaterialTable
