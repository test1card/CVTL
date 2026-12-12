import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CVTL.Holdout.OffsetCellExtrema

open Set
noncomputable section

/-- Endpoints and the unique interior zero of the affine derivative p*t+q, if any.
    A constant derivative needs only the endpoints, including when identically zero. -/
def candidates (a b p q : ℝ) : Finset ℝ :=
  if p ≠ 0 ∧ -q/p ∈ Ioo a b then insert (-q/p) {a,b} else {a,b}

/-- The Python sign test and interpolation enumerate exactly the strictly
    interior root used by `candidates`, from the two affine endpoint slopes. -/
theorem endpointSlopeRoot (x y p q : ℝ) (cell : x < y) :
    let sx := p*x+q
    let sy := p*y+q
    (sx*sy < 0 ↔ p ≠ 0 ∧ -q/p ∈ Ioo x y) ∧
      (sx*sy < 0 → x - sx*(y-x)/(sy-sx) = -q/p) := by
  dsimp only
  by_cases hp : p = 0
  · simp [hp, mul_self_nonneg]
  · let z := -q/p
    have hz : z*p = -q := (eq_div_iff hp).mp rfl
    have factor (t : ℝ) : p*t+q = p*(t-z) := by linear_combination hz
    have sign : (p*x+q)*(p*y+q) < 0 ↔ z ∈ Ioo x y := by
      rw [factor x, factor y, show p*(x-z)*(p*(y-z)) = p^2*((z-x)*(z-y)) by ring]
      calc
        _ ↔ (z-x)*(z-y) < 0 := by
          simpa using (mul_lt_mul_iff_right₀ (sq_pos_of_ne_zero hp) (b := (z-x)*(z-y)) (c := 0))
        _ ↔ _ := sub_mul_sub_neg_iff z cell.le
    refine ⟨⟨fun h => ⟨hp, sign.mp h⟩, fun h => sign.mpr h.2⟩, ?_⟩
    intro _
    rw [show p*y+q-(p*x+q) = p*(y-x) by ring]
    field_simp [hp, sub_ne_zero.mpr cell.ne']
    ring

private theorem endpointCandidates (a b p q : ℝ) :
    a ∈ candidates a b p q ∧ b ∈ candidates a b p q := by
  unfold candidates
  split <;> simp

theorem candidatesWithin {a b p q x : ℝ} (hab : a ≤ b) (hx : x ∈ candidates a b p q) :
    x ∈ Icc a b := by
  unfold candidates at hx
  split at hx
  · rename_i h
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl | rfl
    · exact Ioo_subset_Icc_self h.2
    · exact left_mem_Icc.mpr hab
    · exact right_mem_Icc.mpr hab
  · simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl
    · exact left_mem_Icc.mpr hab
    · exact right_mem_Icc.mpr hab

private theorem extremumValue {F : ℝ → ℝ} {a b p q z : ℝ} (hz : z ∈ Icc a b)
    (cont : ContinuousOn F (Icc a b))
    (derivative : ∀ t ∈ Ioo a b, HasDerivAt F (p*t+q) t)
    (extr : IsMinOn F (Icc a b) z ∨ IsMaxOn F (Icc a b) z) :
    ∃ c ∈ candidates a b p q, F c = F z := by
  rcases hz.1.eq_or_lt with rfl | hleft
  · exact ⟨_, (endpointCandidates ..).1, rfl⟩
  rcases hz.2.eq_or_lt with rfl | hright
  · exact ⟨_, (endpointCandidates ..).2, rfl⟩
  have nhds := Icc_mem_nhds hleft hright
  have der := derivative z ⟨hleft, hright⟩
  have zero : p*z+q = 0 := extr.elim (fun h => (h.isLocalMin nhds).hasDerivAt_eq_zero der)
    (fun h => (h.isLocalMax nhds).hasDerivAt_eq_zero der)
  by_cases hp : p = 0
  · obtain ⟨t, _, eq⟩ := exists_hasDerivAt_eq_slope F (fun t => p*t+q) hleft
      (cont.mono (Icc_subset_Icc_right hz.2)) (fun t ht => derivative t ⟨ht.1, ht.2.trans hright⟩)
    have hq : q = 0 := by simpa [hp] using zero
    have same : F z - F a = 0 := by
      have := (eq_div_iff (sub_ne_zero.mpr hleft.ne')).mp eq
      simpa [hp, hq] using this.symm
    exact ⟨a, (endpointCandidates ..).1, (sub_eq_zero.mp same).symm⟩
  · have root : z = -q/p := (eq_div_iff hp).mpr (by linarith only [zero, mul_comm p z])
    have internal : -q/p ∈ Ioo a b := root ▸ ⟨hleft, hright⟩
    exact ⟨-q/p, by simp [candidates, hp, internal], congrArg F root.symm⟩

/-- Both extrema of a continuous primitive with affine derivative are attained
    among the candidates. The primitive can be either signed storage envelope. -/
theorem cellExtrema {F : ℝ → ℝ} {a b p q : ℝ} (hab : a ≤ b)
    (cont : ContinuousOn F (Icc a b))
    (derivative : ∀ t ∈ Ioo a b, HasDerivAt F (p*t+q) t) :
    ∃ c ∈ candidates a b p q, ∃ d ∈ candidates a b p q,
      ∀ t ∈ Icc a b, F c ≤ F t ∧ F t ≤ F d := by
  obtain ⟨z, hz, lo⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hab) cont
  obtain ⟨w, hw, hi⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hab) cont
  obtain ⟨c, hc, eqc⟩ := extremumValue hz cont derivative (.inl lo)
  obtain ⟨d, hd, eqd⟩ := extremumValue hw cont derivative (.inr hi)
  exact ⟨c, hc, d, hd, fun t ht => ⟨eqc.le.trans (lo ht), (hi ht).trans eqd.ge⟩⟩

/-- A nonempty finite union of ordered cells has its exact extrema among the
    union of their endpoint and stationary candidates. Ambient points of this
    union of cells are represented by their cell membership. -/
theorem finiteCellExtrema {ι : Type*} (cells : Finset ι) (active : cells.Nonempty)
    (a b p q : ι → ℝ) (F : ℝ → ℝ) (order : ∀ i ∈ cells, a i ≤ b i)
    (cont : ∀ i ∈ cells, ContinuousOn F (Icc (a i) (b i)))
    (derivative : ∀ i ∈ cells, ∀ t ∈ Ioo (a i) (b i), HasDerivAt F (p i*t+q i) t) :
    let cs := cells.biUnion fun i => candidates (a i) (b i) (p i) (q i)
    (∀ x ∈ cs, ∃ i ∈ cells, x ∈ Icc (a i) (b i)) ∧
    ∃ c ∈ cs, ∃ d ∈ cs, ∀ i ∈ cells, ∀ t ∈ Icc (a i) (b i), F c ≤ F t ∧ F t ≤ F d := by
  dsimp only
  let cs := cells.biUnion fun i => candidates (a i) (b i) (p i) (q i)
  obtain ⟨i₀, hi₀⟩ := active
  have nonempty : cs.Nonempty := ⟨a i₀, Finset.mem_biUnion.mpr ⟨i₀, hi₀, (endpointCandidates ..).1⟩⟩
  obtain ⟨c, hc, lo⟩ := cs.exists_min_image F nonempty
  obtain ⟨d, hd, hi⟩ := cs.exists_max_image F nonempty
  constructor
  · intro x hx
    obtain ⟨i, hi, h⟩ := Finset.mem_biUnion.mp hx
    exact ⟨i, hi, candidatesWithin (order i hi) h⟩
  · refine ⟨c, hc, d, hd, ?_⟩
    intro i mem t ht
    obtain ⟨v, hv, w, hw, bound⟩ := cellExtrema (order i mem) (cont i mem) (derivative i mem)
    exact ⟨(lo v (Finset.mem_biUnion.mpr ⟨i, mem, hv⟩)).trans (bound t ht).1,
      (bound t ht).2.trans (hi w (Finset.mem_biUnion.mpr ⟨i, mem, hw⟩))⟩

end
end CVTL.Holdout.OffsetCellExtrema
