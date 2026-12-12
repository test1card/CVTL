import Lean

/-!
One validated linear-cp segment in exact arithmetic. Fractions u, v are
coordinates (T - T₀) / width in a segment of positive width; therefore
width * (v - u) is the corresponding temperature change in kelvin.
cp is specific heat (J kg⁻¹ K⁻¹) and h is specific enthalpy (J kg⁻¹).

Python cvtl_v2/materials.py (blob a89a4b641383ea145b4476e77947459567ecf9e6),
_Curve.value / primitive and _linear_curve. Rust cvtl-materials/src/lib.rs
(blob 203e382ef80f5a5d19c1025ad333c6cdcc951563), Curve::new/value/primitive.
Both use linear endpoint interpolation and trapezoidal area. Rust evaluates the
primitive from the left knot; Python uses the nearer knot. Equality of both
forms requires the right reference enthalpy to be the left reference plus the
exact full segment area. Neither fit accuracy nor binary64 rounding is modeled.
-/
namespace CVTL.MaterialEnthalpy

open Lean.Grind Std

variable {F : Type} [Field F]

def cp (a b u : F) : F := (1 - u) * a + u * b

def h (base width a b u : F) : F := base + width * u * ((a + cp a b u) / 2)

def rightH (rightBase width a b u : F) : F :=
  rightBase - width * (1 - u) * ((b + cp a b u) / 2)

/-- In exact arithmetic both knot references give the same quadratic primitive. -/
theorem nearestKnot (base width a b u : F) :
    rightH (base + width * ((a + b) / 2)) width a b u = h base width a b u := by
  unfold rightH h cp
  grind

/-- The trapezoid identity on any subinterval includes either endpoint. -/
theorem subinterval (base width a b u v : F) :
    h base width a b v - h base width a b u =
      width * (v - u) * ((cp a b u + cp a b v) / 2) := by
  unfold h cp
  grind

variable [LE F] [LT F] [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F]

private theorem cpWithin {a b x lo hi : F} (x0 : 0 ≤ x) (x1 : x ≤ 1)
    (la : lo ≤ a) (lb : lo ≤ b) (ua : a ≤ hi) (ub : b ≤ hi) :
    lo ≤ cp a b x ∧ cp a b x ≤ hi := by
  have remaining : 0 ≤ 1 - x := by grind
  have := OrderedRing.mul_le_mul_of_nonneg_left la remaining
  have := OrderedRing.mul_le_mul_of_nonneg_left lb x0
  have := OrderedRing.mul_le_mul_of_nonneg_left ua remaining
  have := OrderedRing.mul_le_mul_of_nonneg_left ub x0
  unfold cp
  grind

/-- Any bounds shared by the endpoint capacities bound the enthalpy increment. -/
theorem boundedIncrement {width a b u v lo hi : F} (base : F)
    (w : 0 < width) (u0 : 0 ≤ u) (uv : u ≤ v) (v1 : v ≤ 1)
    (la : lo ≤ a) (lb : lo ≤ b) (ua : a ≤ hi) (ub : b ≤ hi) :
    width * (v - u) * lo ≤ h base width a b v - h base width a b u ∧
      h base width a b v - h base width a b u ≤ width * (v - u) * hi := by
  have cu := cpWithin u0 (le_trans uv v1) la lb ua ub
  have cv := cpWithin (le_trans u0 uv) v1 la lb ua ub
  have dt : 0 ≤ width * (v - u) :=
    OrderedRing.mul_nonneg (le_of_lt w) (by grind)
  have lower : lo ≤ (cp a b u + cp a b v) / 2 := by grind
  have upper : (cp a b u + cp a b v) / 2 ≤ hi := by grind
  rw [subinterval]
  exact ⟨OrderedRing.mul_le_mul_of_nonneg_left lower dt, OrderedRing.mul_le_mul_of_nonneg_left upper dt⟩

variable [DecidableLE F]

/-- The exact endpoint minimum and maximum are valid in either slope direction. -/
theorem endpointBounds {width a b u v : F} (base : F)
    (w : 0 < width) (u0 : 0 ≤ u) (uv : u ≤ v) (v1 : v ≤ 1) :
    width * (v - u) * (if a ≤ b then a else b) ≤ h base width a b v - h base width a b u ∧
      h base width a b v - h base width a b u ≤ width * (v - u) * (if a ≤ b then b else a) := by
  by_cases ab : a ≤ b
  · simp only [ab, ↓reduceIte]
    exact boundedIncrement base w u0 uv v1 (le_refl _) ab ab (le_refl _)
  · simp only [ab, ↓reduceIte]
    have ba : b ≤ a := by grind
    exact boundedIncrement base w u0 uv v1 ba (le_refl _) (le_refl _) ba

theorem strictlyIncreasing {width a b u v : F} (base : F) (w : 0 < width)
    (positiveA : 0 < a) (positiveB : 0 < b) (u0 : 0 ≤ u) (uv : u < v) (v1 : v ≤ 1) :
    h base width a b u < h base width a b v := by
  have bound := (endpointBounds (a := a) (b := b) base w u0 (le_of_lt uv) v1).1
  have dt := OrderedRing.mul_pos w (show 0 < v - u by grind)
  have positive : 0 < (if a ≤ b then a else b) := by split <;> assumption
  have := OrderedRing.mul_pos dt positive
  grind

end CVTL.MaterialEnthalpy
