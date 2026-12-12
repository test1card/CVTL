import ContactDuration
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

namespace CVTL.Identifiability.ContactCalibration

/-- Error of a product using the estimated first factor and the true second
factor. The resulting bound already includes simultaneous errors in both. -/
theorem product_error {c cHat s sHat cMax sMax ec es : ℝ}
    (hc : |cHat| ≤ cMax) (hs : |s| ≤ sMax)
    (dc : |cHat-c| ≤ ec) (ds : |sHat-s| ≤ es) :
    |cHat*sHat - c*s| ≤ cMax*es + sMax*ec := by
  rw [show cHat*sHat-c*s = cHat*(sHat-s)+s*(cHat-c) by ring]
  refine (abs_add_le ..).trans ?_
  rw [abs_mul, abs_mul]
  exact add_le_add (mul_le_mul hc ds (abs_nonneg _) ((abs_nonneg _).trans hc))
    (mul_le_mul hs dc (abs_nonneg _) ((abs_nonneg _).trans hs))

/-- The nonzero denominator is the *estimated* contact-feature contrast.
The bound allows a distinct effective heat capacity and a distinct unknown
initial additive power on each run. -/
theorem initial_gain_error
    {cA cB cHatA cHatB sA sB sHatA sHatB d dHat g bA bB : ℝ}
    {sMaxA sMaxB gMax esA esB ecA ecB eStart eD : ℝ}
    (balance : cA*sA-cB*sB=g*d+(bA-bB)) (nz : dHat ≠ 0)
    (hcA : 0 ≤ cHatA) (hcB : 0 ≤ cHatB)
    (hsA : |sA| ≤ sMaxA) (hsB : |sB| ≤ sMaxB) (hg : |g| ≤ gMax)
    (dsA : |sHatA-sA| ≤ esA) (dsB : |sHatB-sB| ≤ esB)
    (dcA : |cHatA-cA| ≤ ecA) (dcB : |cHatB-cB| ≤ ecB)
    (start : |bA-bB| ≤ eStart) (contrast : |dHat-d| ≤ eD) :
    |(cHatA*sHatA-cHatB*sHatB)/dHat-g| ≤
      (cHatA*esA+cHatB*esB+sMaxA*ecA+sMaxB*ecB+eStart+gMax*eD)/|dHat| := by
  have a := product_error (le_of_eq (abs_of_nonneg hcA)) hsA dcA dsA
  have b := product_error (le_of_eq (abs_of_nonneg hcB)) hsB dcB dsB
  have last : |g*(dHat-d)| ≤ gMax*eD := by
    rw [abs_mul]
    exact mul_le_mul hg contrast (abs_nonneg _) ((abs_nonneg _).trans hg)
  rw [show (cHatA*sHatA-cHatB*sHatB)/dHat-g = (cHatA*sHatA-cHatB*sHatB-g*dHat)/dHat by
    rw [sub_div (cHatA*sHatA-cHatB*sHatB) (g*dHat), mul_div_cancel_right₀ _ nz], abs_div]
  apply div_le_div_of_nonneg_right _ (abs_nonneg _)
  have rearrange : cHatA*sHatA-cHatB*sHatB-g*dHat =
      ((cHatA*sHatA-cA*sA)-(cHatB*sHatB-cB*sB))+(bA-bB)-g*(dHat-d) := by
    linear_combination balance
  rw [rearrange]
  calc
    _ ≤ (|(cHatA*sHatA-cA*sA)-(cHatB*sHatB-cB*sB)| + |bA-bB|) + |g*(dHat-d)| :=
      (abs_sub ..).trans (add_le_add (abs_add_le ..) le_rfl)
    _ ≤ _ := by linarith only [abs_sub (cHatA*sHatA-cA*sA) (cHatB*sHatB-cB*sB), a, b, start, last]

/-- Choose the observation span before sampling. The lower bound dMin for
the measured contact contrast covers the planned repeats. The weighted
endpoint budget is in joules, drift is in watts per second, and offset
uncertainty consumes the available margin in watts. -/
theorem sampled_gain_with_calibration (T dT : Bool → ℝ → ℝ)
    (s y0 yh earlyError lateError L C CHat S eC b : Bool → ℝ)
    {h g d dHat dMin gMax eD eStart U : ℝ} (hh : 0 < h) (hU : 0 ≤ U)
    (dPos : 0 < dMin) (dLower : dMin ≤ |dHat|)
    (hC : ∀ i, 0 ≤ CHat i)
    (continuous : ∀ i, ContinuousOn (T i) (Set.Icc 0 h))
    (derivative : ∀ i t, t ∈ Set.Ioo 0 h → HasDerivAt (T i) (dT i t) t)
    (variation : ∀ i t, t ∈ Set.Ioo 0 h → |dT i t - s i| ≤ L i * t)
    (early : ∀ i, |y0 i - T i 0| ≤ earlyError i)
    (late : ∀ i, |yh i - T i h| ≤ lateError i)
    (balance : C true * s true - C false * s false = g*d + (b true - b false))
    (sCap : ∀ i, |s i| ≤ S i) (gCap : |g| ≤ gMax)
    (cError : ∀ i, |CHat i - C i| ≤ eC i)
    (start : |b true - b false| ≤ eStart) (contrast : |dHat - d| ≤ eD)
    (budget : ContactDuration.cost
        (CHat true * (earlyError true + lateError true) + CHat false * (earlyError false + lateError false))
        ((CHat true * L true + CHat false * L false)/2) h ≤
      U*dMin - (S true * eC true + S false * eC false + eStart + gMax*eD)) :
    |(CHat true*((yh true-y0 true)/h) - CHat false*((yh false-y0 false)/h))/dHat - g| ≤ U := by
  have dHatPos := dPos.trans_le dLower
  have sec (i : Bool) := CoupledContactContrast.secant_error_half (T i) (dT i) hh
    (continuous i) (derivative i) (variation i) (early i) (late i)
  apply (initial_gain_error balance (abs_pos.mp dHatPos) (hC true) (hC false) (sCap true)
    (sCap false) gCap (sec true) (sec false) (cError true) (cError false) start contrast).trans
  apply (div_le_iff₀ dHatPos).2
  have expanded : CHat true * ((lateError true + earlyError true)/h + L true*h/2) +
      CHat false * ((lateError false + earlyError false)/h + L false*h/2) =
      ContactDuration.cost
        (CHat true * (earlyError true + lateError true) + CHat false * (earlyError false + lateError false))
        ((CHat true * L true + CHat false * L false)/2) h := by
    unfold ContactDuration.cost
    ring
  rw [expanded]
  linarith only [budget, mul_le_mul_of_nonneg_left dLower hU]

/-- F is the contact shape evaluated at the mean temperature times the
temperature drop. Shape calibration and temperature error both contribute. -/
theorem feature_error (shape shapeHat : ℝ → ℝ)
    {u v uHat vHat eu ev m k gapMax eShape : ℝ}
    (du : |uHat-u| ≤ eu) (dv : |vHat-v| ≤ ev)
    (magnitude : |shapeHat ((uHat+vHat)/2)| ≤ m) (gap : |u-v| ≤ gapMax)
    (hk : 0 ≤ k)
    (calibration : |shapeHat ((uHat+vHat)/2)-shape ((uHat+vHat)/2)| ≤ eShape)
    (lip : |shape ((uHat+vHat)/2)-shape ((u+v)/2)| ≤
        k*|((uHat+vHat)/2)-((u+v)/2)|) :
    |shapeHat ((uHat+vHat)/2)*(uHat-vHat)-shape ((u+v)/2)*(u-v)| ≤
      m*(eu+ev)+gapMax*(eShape+k*((eu+ev)/2)) := by
  have dgap : |(uHat-vHat)-(u-v)| ≤ eu+ev := by
    rw [show (uHat-vHat)-(u-v)=(uHat-u)-(vHat-v) by ring]
    exact (abs_sub ..).trans (add_le_add du dv)
  have dmean : |(uHat+vHat)/2-(u+v)/2| ≤ (eu+ev)/2 := by
    rw [show (uHat+vHat)/2-(u+v)/2=((uHat-u)+(vHat-v))/2 by ring, abs_div]
    norm_num
    linarith only [abs_add_le (uHat-u) (vHat-v), du, dv]
  have shapeError : |shapeHat ((uHat+vHat)/2)-shape ((u+v)/2)| ≤ eShape+k*((eu+ev)/2) :=
    (abs_sub_le ..).trans (add_le_add calibration (lip.trans (mul_le_mul_of_nonneg_left dmean hk)))
  exact product_error magnitude gap shapeError dgap

/-- The contact contrast is the difference of two calibrated features. -/
theorem contrast_error {fA fB fHatA fHatB eA eB : ℝ}
    (a : |fHatA-fA| ≤ eA) (b : |fHatB-fB| ≤ eB) :
    |(fHatA-fHatB)-(fA-fB)| ≤ eA+eB := by
  rw [show (fHatA-fHatB)-(fA-fB)=(fHatA-fA)-(fHatB-fB) by ring]
  exact (abs_sub ..).trans (add_le_add a b)

/-- Reserve the contrast calibration error before planning the duration. -/
theorem usable_contrast {d dHat dLower eD : ℝ}
    (lower : dLower ≤ |d|) (contrast : |dHat-d| ≤ eD) :
    dLower-eD ≤ |dHat| := by
  have tri := abs_add_le dHat (d-dHat)
  rw [show dHat+(d-dHat)=d by ring, abs_sub_comm d dHat] at tri
  linarith

end CVTL.Identifiability.ContactCalibration
