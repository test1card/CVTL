import NetRemovalMass

namespace CVTL.Identifiability.NetRemovalFeatures
open CVTL.Identifiability.NetRemovalMass

private theorem productError {k K u v e : ℝ} (hk : |k| ≤ K) (he : |u-v| ≤ e) :
    |k*(u-v)| ≤ K*e := by
  rw [abs_mul]
  exact mul_le_mul hk he (abs_nonneg _) ((abs_nonneg _).trans hk)

/-- Project one candidate's window balance onto the fixed feature estimates. -/
theorem effectiveResidual {m g b x z xHat zHat y M G ex ez e : ℝ}
    (hm : |m| ≤ M) (hg : |g| ≤ G) (hx : |x-xHat| ≤ ex) (hz : |z-zHat| ≤ ez)
    (hr : |m*x+g*z-b-y| ≤ e) :
    |m*xHat+g*zHat-b-y| ≤ e+M*ex+G*ez := by
  rw [show m*xHat+g*zHat-b-y = (m*x+g*z-b-y)-m*(x-xHat)-g*(z-zHat) by ring]
  exact (abs_sub ..).trans (add_le_add ((abs_sub ..).trans
    (add_le_add hr (productError hm hx))) (productError hg hz))

/-- The measured balances y and reference features are common across candidates.
Each candidate may have different true features and a different common gain,
background, and mass. Error budgets ex, ez, e are per window per candidate. -/
theorem measuredContrast {ι : Type*} [Fintype ι]
    (w xHat zHat y ex ez e : ι → ℝ) (x z : Bool → ι → ℝ)
    (m g b : Bool → ℝ) (M G : ℝ)
    (const : ∑ i, w i = 0) (gap : ∑ i, w i*zHat i = 0)
    (sep : ∑ i, w i*xHat i ≠ 0)
    (hm : ∀ a, |m a| ≤ M) (hg : ∀ a, |g a| ≤ G)
    (hx : ∀ a i, |x a i-xHat i| ≤ ex i) (hz : ∀ a i, |z a i-zHat i| ≤ ez i)
    (hr : ∀ a i, |m a*x a i+g a*z a i-b a-y i| ≤ e i) :
    |m true-m false| ≤ (∑ i, |w i| *(2*(e i+M*ex i+G*ez i))) / |∑ i, w i*xHat i| := by
  apply contrastMassBound w xHat zHat _ _ (g true-g false) (b true-b false) const gap sep
  intro i
  have one a := effectiveResidual (hm a) (hg a) (hx a i) (hz a i) (hr a i)
  calc
    _ = |(m true*xHat i+g true*zHat i-b true-y i) -
          (m false*xHat i+g false*zHat i-b false-y i)| := by congr 1; ring
    _ ≤ _ := (abs_sub ..).trans (by linarith [one true,one false])

/-- Error of the point estimate obtained by dividing the observed balance
contrast by the estimated specific-enthalpy contrast. -/
theorem estimatorMass {ι : Type*} [Fintype ι]
    (w xHat zHat y ex ez e x z : ι → ℝ) (m g b M G : ℝ)
    (const : ∑ i, w i = 0) (gap : ∑ i, w i*zHat i = 0)
    (sep : ∑ i, w i*xHat i ≠ 0)
    (hm : |m| ≤ M) (hg : |g| ≤ G)
    (hx : ∀ i, |x i-xHat i| ≤ ex i) (hz : ∀ i, |z i-zHat i| ≤ ez i)
    (hr : ∀ i, |m*x i+g*z i-b-y i| ≤ e i) :
    |(∑ i, w i*y i) / (∑ i, w i*xHat i) - m| ≤
      (∑ i, |w i| * (e i+M*ex i+G*ez i)) / |∑ i, w i*xHat i| := by
  let r i := m*xHat i+g*zHat i-b-y i
  have linear : (∑ i, w i*r i) = m*(∑ i, w i*xHat i) - (∑ i, w i*y i) := by
    calc
      _ = ∑ i, (m*(w i*xHat i)+g*(w i*zHat i)-b*w i-w i*y i) := by
        apply Finset.sum_congr rfl
        intro i _
        dsimp [r]
        ring
      _ = _ := by
        simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
          gap, const, mul_zero, add_zero, sub_zero]
  rw [div_sub' sep, mul_comm (∑ i, w i*xHat i) m, ← neg_sub, ← linear, abs_div, abs_neg]
  apply div_le_div_of_nonneg_right _ (abs_nonneg _)
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro i _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (effectiveResidual hm hg (hx i) (hz i) (hr i)) (abs_nonneg _)

/-- A design margin remaining after all window errors bounds every candidate's
true enthalpy contrast. A strictly positive right-hand margin certifies separation. -/
theorem contrastMargin {ι : Type*} [Fintype ι] (w x xHat ex : ι → ℝ)
    (hx : ∀ i, |x i-xHat i| ≤ ex i) :
    |∑ i, w i*xHat i| - (∑ i, |w i| * ex i) ≤ |∑ i, w i*x i| := by
  have diff : (∑ i, w i*xHat i) - (∑ i, w i*x i) = ∑ i, w i*(xHat i-x i) := by
    simp only [mul_sub,Finset.sum_sub_distrib]
  have err : |(∑ i, w i*xHat i)-(∑ i, w i*x i)| ≤ ∑ i, |w i| * ex i := by
    rw [diff]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
    intro i _
    rw [abs_mul,abs_sub_comm (xHat i)]
    exact mul_le_mul_of_nonneg_left (hx i) (abs_nonneg _)
  have triangle := abs_add_le ((∑ i, w i*xHat i)-(∑ i, w i*x i)) (∑ i, w i*x i)
  rw [sub_add_cancel] at triangle
  linarith

/-- Target-specific bounds, with K the heater-minus-known-storage term including
the head contribution. dK bounds the pairwise difference of that term in W. -/
theorem targetNet {m m' M x x' xHat ex ex' K K' dK dm : ℝ}
    (mass : |m'-m| ≤ dm) (hm : |m| ≤ M) (hm' : |m'| ≤ M)
    (hx : |x-xHat| ≤ ex) (hx' : |x'-xHat| ≤ ex') (hk : |K'-K| ≤ dK) :
    |netForMass K' m' x'-netForMass K m x| ≤ dK + dm*|xHat| + M*(ex'+ex) := by
  have p := productError hm hx
  have p' := productError hm' hx'
  have n := netMassBound (known := K) (rise := xHat) mass
  calc
    _ = |((K'-K)+(netForMass K m' xHat-netForMass K m xHat)) -
      m'*(x'-xHat)+m*(x-xHat)| := by unfold netForMass; congr 1; ring
    _ ≤ _ := (abs_add_le ..).trans (add_le_add ((abs_sub ..).trans
      (add_le_add ((abs_add_le ..).trans (add_le_add hk n)) p')) p) |>.trans (le_of_eq (by ring))

/-- Point estimate of net removal using the estimated mass, target rise, and
power minus known storage. The mass cap M applies to the actual candidate. -/
theorem estimatorNet {m mHat M x xHat ex K KHat dK dm : ℝ}
    (mass : |mHat-m| ≤ dm) (hm : |m| ≤ M)
    (hx : |x-xHat| ≤ ex) (hk : |KHat-K| ≤ dK) :
    |netForMass KHat mHat xHat-netForMass K m x| ≤ dK+dm*|xHat|+M*ex := by
  have n := netMassBound (known := K) (rise := xHat) mass
  rw [show netForMass KHat mHat xHat-netForMass K m x =
      ((KHat-K)+(netForMass K mHat xHat-netForMass K m xHat))+m*(x-xHat) by
        unfold netForMass
        ring]
  exact (abs_add_le ..).trans (add_le_add
    ((abs_add_le ..).trans (add_le_add hk n)) (productError hm hx))

/-- Constant specific-enthalpy rise of the existing synthetic ramps cannot
give a nonzero mass denominator for any constant-annihilating contrast. -/
theorem rampDenominator {ι : Type*} [Fintype ι] (w : ι → ℝ) (const : ∑ i, w i = 0) :
    ∑ i, w i*(1/8:ℝ) = 0 := by rw [← Finset.sum_mul,const,zero_mul]

end CVTL.Identifiability.NetRemovalFeatures
