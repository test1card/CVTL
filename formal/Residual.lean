import WindowBalance

namespace CVTL.Residual

open Std Lean.Grind CVTL.WindowBalance

variable {F : Type} [Field F] [LE F] [LT F] [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F]

/-- Two-sided absolute error bound, in the units of the error. -/
def Within (error bound : F) : Prop := -bound ≤ error ∧ error ≤ bound

/-- Convert certified energy and arithmetic errors into a bound on the reported
object residual in watts. The denominator is the positive duration actually used. -/
theorem objectResidualBound
    {heater background contact deltaH heaterHat backgroundHat contactHat deltaHHat : F}
    {numerator duration reported eHeater eBackground eContact eDeltaH eNumerator eDivision : F}
    (balance : ObjectBalance heater background contact deltaH)
    (durationPos : 0 < duration)
    (heaterError : Within (heaterHat - heater) eHeater)
    (backgroundError : Within (backgroundHat - background) eBackground)
    (contactError : Within (contactHat - contact) eContact)
    (enthalpyError : Within (deltaHHat - deltaH) eDeltaH)
    (numeratorError : Within (numerator - (heaterHat + backgroundHat - deltaHHat - contactHat)) eNumerator)
    (divisionError : Within (reported - numerator / duration) eDivision) :
    Within reported ((eHeater + eBackground + eContact + eDeltaH + eNumerator) / duration + eDivision) := by
  let energyBound := eHeater + eBackground + eContact + eDeltaH + eNumerator
  have numBound : Within numerator energyBound := by
    unfold Within at *
    unfold ObjectBalance at balance
    dsimp [energyBound]
    grind
  have scale := Preorder.le_of_lt (Field.IsOrdered.inv_pos_iff.mpr durationPos)
  have lower := OrderedRing.mul_le_mul_of_nonneg_right numBound.1 scale
  have upper := OrderedRing.mul_le_mul_of_nonneg_right numBound.2 scale
  change Within reported (energyBound / duration + eDivision)
  unfold Within at divisionError ⊢
  simp only [Field.div_eq_mul_inv] at divisionError ⊢
  grind

end CVTL.Residual
