import MaterialEnthalpy

/-!
An exact finite table is represented by its first temperature, reference enthalpy,
first cp and ordered rows of (positive width, positive right cp). The endpoints
of each segment become the initial values for the tail. This implements the
trapezoidal prefix sum; there is no separate monotonicity assumption on prefixes.
Every shared knot may be represented from either side. An empty tail denotes
the terminal knot. The graph describes mathematical values, including endpoints.
-/
namespace CVTL.MaterialTable

open Lean.Grind Std CVTL.MaterialEnthalpy

variable {F : Type} [Field F] [LE F] [LT F] [LawfulOrderLT F] [IsLinearOrder F]
  [OrderedRing F]

structure Row (F : Type) [Field F] [LT F] where
  width : F
  rightCp : F
  positiveWidth : 0 < width
  positiveCp : 0 < rightCp

def OnSegment (r : Row F) (t₀ h₀ a t e : F) : Prop :=
  ∃ u, 0 ≤ u ∧ u ≤ 1 ∧ t = t₀ + r.width * u ∧ e = h h₀ r.width a r.rightCp u

def Graph : List (Row F) → F → F → F → F → F → Prop
  | [], t₀, h₀, _, t, e => t = t₀ ∧ e = h₀
  | r :: rs, t₀, h₀, a, t, e => OnSegment r t₀ h₀ a t e ∨
      Graph rs (t₀ + r.width) (h h₀ r.width a r.rightCp 1) r.rightCp t e

private theorem leftKnot (r : Row F) (t₀ h₀ a : F) : OnSegment r t₀ h₀ a t₀ h₀ := by
  refine ⟨0, ?_, ?_, ?_, ?_⟩ <;> grind [h]

private theorem rightKnot (r : Row F) (t₀ h₀ a : F) :
    OnSegment r t₀ h₀ a (t₀ + r.width) (h h₀ r.width a r.rightCp 1) := by
  refine ⟨1, ?_, ?_, ?_, rfl⟩ <;> grind

theorem origin (rs : List (Row F)) (t₀ h₀ a : F) : Graph rs t₀ h₀ a t₀ h₀ := by
  cases rs with
  | nil => exact ⟨rfl, rfl⟩
  | cons r rs => exact Or.inl (leftKnot r t₀ h₀ a)

private theorem segmentTemps {r : Row F} {t₀ h₀ a t e : F}
    (p : OnSegment r t₀ h₀ a t e) : t₀ ≤ t ∧ t ≤ t₀ + r.width := by
  obtain ⟨u, lo, hi, rfl, _⟩ := p
  have := OrderedRing.mul_nonneg (le_of_lt r.positiveWidth) lo
  have := OrderedRing.mul_le_mul_of_nonneg_left hi (le_of_lt r.positiveWidth)
  grind

private theorem startLe {rs : List (Row F)} {t₀ h₀ a t e : F}
    (p : Graph rs t₀ h₀ a t e) : t₀ ≤ t := by
  induction rs generalizing t₀ h₀ a with
  | nil => exact le_of_eq p.1.symm
  | cons r rs ih =>
    rcases p with here | later
    · exact (segmentTemps here).1
    · have := ih later
      have := r.positiveWidth
      grind

/-- Agreement of the full order, including equality at a shared knot. -/
private def SameOrder (s x t y : F) : Prop :=
  (s < t ∧ x < y) ∨ (s = t ∧ x = y) ∨ (t < s ∧ y < x)

private theorem segmentOrder [DecidableLE F] {r : Row F} {t₀ h₀ a s x t y : F} (aPos : 0 < a)
    (p : OnSegment r t₀ h₀ a s x) (q : OnSegment r t₀ h₀ a t y) : SameOrder s x t y := by
  obtain ⟨u, u0, u1, rfl, rfl⟩ := p
  obtain ⟨v, v0, v1, rfl, rfl⟩ := q
  rcases LinearOrder.trichotomy u v with uv | rfl | vu
  · have := OrderedRing.mul_lt_mul_of_pos_left uv r.positiveWidth
    exact Or.inl ⟨by grind, strictlyIncreasing h₀ r.positiveWidth aPos r.positiveCp u0 uv v1⟩
  · exact Or.inr (Or.inl ⟨rfl, rfl⟩)
  · have := OrderedRing.mul_lt_mul_of_pos_left vu r.positiveWidth
    exact Or.inr (Or.inr ⟨by grind, strictlyIncreasing h₀ r.positiveWidth aPos r.positiveCp v0 vu u1⟩)

private theorem joinAt {s x knot knotH t y : F} (left : s ≤ knot) (right : knot ≤ t)
    (l : SameOrder s x knot knotH) (r : SameOrder knot knotH t y) :
    SameOrder s x t y := by
  grind [SameOrder]

variable [DecidableLE F]

private theorem tableOrder {rs : List (Row F)} {t₀ h₀ a s x t y : F} (aPos : 0 < a)
    (p : Graph rs t₀ h₀ a s x) (q : Graph rs t₀ h₀ a t y) : SameOrder s x t y := by
  induction rs generalizing t₀ h₀ a s x t y with
  | nil =>
    exact Or.inr (Or.inl ⟨p.1.trans q.1.symm, p.2.trans q.2.symm⟩)
  | cons r rs ih =>
    have cross {s x t y : F} (l : OnSegment r t₀ h₀ a s x)
        (tail : Graph rs (t₀ + r.width) (h h₀ r.width a r.rightCp 1) r.rightCp t y) :
        SameOrder s x t y :=
      joinAt (segmentTemps l).2 (startLe tail) (segmentOrder aPos l (rightKnot r t₀ h₀ a))
        (ih r.positiveCp (origin rs _ _ _) tail)
    rcases p with p | p <;> rcases q with q | q
    · exact segmentOrder aPos p q
    · exact cross p q
    · have := cross q p
      grind [SameOrder]
    · exact ih r.positiveCp p q

theorem strictlyIncreasingTable {rs : List (Row F)} {t₀ h₀ a s x t y : F} (aPos : 0 < a)
    (p : Graph rs t₀ h₀ a s x) (q : Graph rs t₀ h₀ a t y) (earlier : s < t) : x < y := by
  have := tableOrder aPos p q
  grind [SameOrder]

/-- The two representations of an interior knot assign it the same enthalpy. -/
theorem forwardUnique {rs : List (Row F)} {t₀ h₀ a t x y : F} (aPos : 0 < a)
    (p : Graph rs t₀ h₀ a t x) (q : Graph rs t₀ h₀ a t y) : x = y := by
  have := tableOrder aPos p q
  grind [SameOrder]

theorem inverseUnique {rs : List (Row F)} {t₀ h₀ a s t e : F} (aPos : 0 < a)
    (p : Graph rs t₀ h₀ a s e) (q : Graph rs t₀ h₀ a t e) : s = t := by
  have := tableOrder aPos p q
  grind [SameOrder]

end CVTL.MaterialTable
