import ContactDuration
import NoiseMoments

/-! Diameter of the gains of two candidate worlds on one common finite design.
The paired observable is a difference of increments, in joules. -/
namespace CVTL.Identifiability.ContactMeanDiameter
noncomputable section
open Set MeasureTheory

/-- On program j, true is the late observation, false the early observation. -/
def contrast (c : Bool → ℝ) (v : Bool → Bool → ℝ) : ℝ :=
  c true*(v true true-v true false)-c false*(v false true-v false false)

def endpoints (T : Bool → ℝ → ℝ) (h : ℝ) (j late : Bool) : ℝ := T j (if late then h else 0)

/-- Constants can differ between worlds and between program/sensor channels.
An offset constant over a given channel's two observations drops out exactly. -/
theorem constantOffset (c : Bool → ℝ) (v : Bool → Bool → ℝ) (offset : Bool → ℝ) :
    contrast c (fun j late => v j late + offset j) = contrast c v := by
  unfold contrast
  ring

/-- Without knowledge of cross-world cancellation, the sum of the two separate
bounds also controls the drift in their derivative difference. -/
theorem differenceDrift {d₁ d₂ s₁ s₂ L₁ L₂ t : ℝ}
    (a : |d₁-s₁| ≤ L₁*t) (b : |d₂-s₂| ≤ L₂*t) :
    |(d₁-d₂)-(s₁-s₂)| ≤ (L₁+L₂)*t := by
  rw [show (d₁-d₂)-(s₁-s₂)=(d₁-s₁)-(d₂-s₂) by ring,add_mul]
  exact (abs_sub ..).trans (add_le_add a b)

/-- Signed error for two different feature contrasts and additive stage powers.
The common heat capacities (or their discrepancies) enter the balances. -/
theorem balanceResidual {m₁ m₂ G₁ G₂ D₁ D₂ D b₁ b₂ K₁ K₂ e₁ e₂ eB : ℝ}
    (h₁ : m₁=G₁*D₁+b₁) (h₂ : m₂=G₂*D₂+b₂)
    (g₁ : |G₁| ≤ K₁) (g₂ : |G₂| ≤ K₂)
    (d₁ : |D₁-D| ≤ e₁) (d₂ : |D₂-D| ≤ e₂) (bg : |b₁-b₂| ≤ eB) :
    |(m₁-m₂)-(G₁-G₂)*D| ≤ K₁*e₁+K₂*e₂+eB := by
  rw [h₁,h₂,show (G₁*D₁+b₁-(G₂*D₂+b₂))-(G₁-G₂)*D =
    (G₁*(D₁-D)-G₂*(D₂-D))+(b₁-b₂) by ring]
  apply (abs_add_le ..).trans
  apply add_le_add _ bg
  apply (abs_sub ..).trans
  rw [abs_mul,abs_mul]
  exact add_le_add (mul_le_mul g₁ d₁ (abs_nonneg _) ((abs_nonneg _).trans g₁))
    (mul_le_mul g₂ d₂ (abs_nonneg _) ((abs_nonneg _).trans g₂))

/-- `u j t` is T₁ⱼ(t)−T₂ⱼ(t), `s j` the difference of true initial slopes.
`meanGap` is the weighted observation increment contrast of world 1 minus world 2.
The bias bound B applies only to the same difference in systematic increments.
M and B have units J, R has units W and the result has units W/K. -/
theorem gainDiameter (u d : Bool → ℝ → ℝ) (c s L : Bool → ℝ)
    {h D G₁ G₂ R meanGap M B : ℝ} (hh : 0 < h) (hd : D ≠ 0)
    (hc : ∀ j, 0 ≤ c j) (cont : ∀ j, ContinuousOn (u j) (Icc 0 h))
    (der : ∀ j t, t ∈ Ioo 0 h → HasDerivAt (u j) (d j t) t)
    (drift : ∀ j t, t ∈ Ioo 0 h → |d j t-s j| ≤ L j*t)
    (balance : |(c true*s true-c false*s false)-(G₁-G₂)*D| ≤ R)
    (mean : |meanGap| ≤ M) (bias : |contrast c (endpoints u h)-meanGap| ≤ B) :
    |G₁-G₂| ≤ ((M+B)/h+(c true*L true+c false*L false)*h/2+R)/|D| := by
  let slope j := (u j h-u j 0)/h
  have sec (j) : |slope j-s j| ≤ L j*h/2 := by
    have bound := CoupledContactContrast.secant_error_half (u j) (d j) hh (cont j) (der j)
      (drift j) (y0 := u j 0) (yh := u j h) (eps0 := 0) (epsh := 0) (by simp) (by simp)
    simpa [slope] using bound
  have mulBound j : |c j*(slope j-s j)| ≤ c j*(L j*h/2) := by
    rw [abs_mul, abs_of_nonneg (hc j)]
    exact mul_le_mul_of_nonneg_left (sec j) (hc j)
  have diff := (abs_sub (c true*(slope true-s true)) (c false*(slope false-s false))).trans
    (add_le_add (mulBound true) (mulBound false))
  have obs : |contrast c (endpoints u h)| ≤ M+B := calc
    _ = |meanGap + (contrast c (endpoints u h)-meanGap)| := by congr 1; ring
    _ ≤ _ := (abs_add_le ..).trans (add_le_add mean bias)
  have scaled : |contrast c (endpoints u h)/h| ≤ (M+B)/h := by
    rw [abs_div,abs_of_pos hh]
    exact div_le_div_of_nonneg_right obs hh.le
  have decomp : (G₁-G₂)*D = contrast c (endpoints u h)/h -
      (c true*(slope true-s true)-c false*(slope false-s false)) -
      ((c true*s true-c false*s false)-(G₁-G₂)*D) := by
    simp only [contrast,endpoints,ite_true, Bool.false_eq_true, ite_false,slope]
    ring
  apply (le_div_iff₀ (abs_pos.mpr hd)).2
  rw [← abs_mul, decomp]
  apply (abs_sub ..).trans
  apply (add_le_add ((abs_sub ..).trans (add_le_add scaled diff)) balance).trans
  exact le_of_eq (by ring)

/-- The expected coordinate vector of each law on the two programs and two times.
Use coordinateMean for concrete integrable centered additive noise, with a
possibly different probability model or scale in each candidate. -/
noncomputable def means (law : Measure ((Bool × Bool) → ℝ)) (j k : Bool) :=
  ∫ y, y (j,k) ∂law

theorem sameLawContrast (law₁ law₂ : Measure ((Bool × Bool) → ℝ))
    (same : law₁=law₂) (c : Bool → ℝ) : contrast c (means law₁)-contrast c (means law₂)=0 := by
  simp [same]

theorem meansOfNoise {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {noise : (Bool × Bool) → Ω → ℝ} (measurableNoise : ∀ i, Measurable (noise i))
    (integrableNoise : ∀ i, Integrable (noise i) μ)
    (centered : ∀ i, (∫ ω, noise i ω ∂μ)=0) (loc : (Bool × Bool) → ℝ) (scale : ℝ) :
    means (NoiseMoments.jointLaw μ noise loc scale) = fun j k => loc (j,k) := by
  funext j k
  exact NoiseMoments.coordinateMean μ measurableNoise loc scale (j,k) (integrableNoise _) (centered _)

/-- Per-program discrepancies of observed mean increments yield a bound in
joules on the one observable relevant to this two-program contrast. -/
theorem incrementBudget (c : Bool → ℝ) (u v : Bool → Bool → ℝ) (gap : Bool → ℝ)
    (hc : ∀ j, 0 ≤ c j)
    (inc : ∀ j, |(u j true-u j false)-(v j true-v j false)| ≤ gap j) :
    |contrast c u-contrast c v| ≤ c true*gap true+c false*gap false := by
  let δ j := (u j true-u j false)-(v j true-v j false)
  have heq : contrast c u-contrast c v=c true*δ true-c false*δ false := by
    unfold contrast δ; ring
  rw [heq]
  apply (abs_sub ..).trans
  rw [abs_mul,abs_mul,abs_of_nonneg (hc true),abs_of_nonneg (hc false)]
  exact add_le_add (mul_le_mul_of_nonneg_left (inc true) (hc true))
    (mul_le_mul_of_nonneg_left (inc false) (hc false))

/-- If the difference between the two worlds' observation means equals the
physical temperature difference plus a time-constant channel offset, the bias
in the relevant observable vanishes exactly. -/
theorem meanContrastUnbiased (c : Bool → ℝ) (u : Bool → ℝ → ℝ)
    (law₁ law₂ : Measure ((Bool × Bool) → ℝ)) (offset : Bool → ℝ) (h : ℝ)
    (link : ∀ j k, means law₁ j k-means law₂ j k=endpoints u h j k+offset j) :
    contrast c (endpoints u h)=contrast c (means law₁)-contrast c (means law₂) := by
  have eq : contrast c (means law₁)-contrast c (means law₂)=
      contrast c (fun j k => means law₁ j k-means law₂ j k) := by unfold contrast; ring
  rw [eq]
  simp_rw [link]
  exact (constantOffset c (endpoints u h) offset).symm

/-- Pairwise partial identification of an initial contact power in watts.
The common joint law can be replaced by a certified mean-gap bound in gainDiameter.
No independence, variance identification, or Gaussian sampling law is required. -/
theorem sameLawGainAndPower (u d : Bool → ℝ → ℝ) (c s L : Bool → ℝ)
    (law₁ law₂ : Measure ((Bool × Bool) → ℝ)) (same : law₁=law₂)
    {h D G₁ G₂ R B F₁ F₂ eF K₂ : ℝ} (hh : 0 < h) (hd : D ≠ 0)
    (hc : ∀ j, 0 ≤ c j) (cont : ∀ j, ContinuousOn (u j) (Icc 0 h))
    (der : ∀ j t, t ∈ Ioo 0 h → HasDerivAt (u j) (d j t) t)
    (drift : ∀ j t, t ∈ Ioo 0 h → |d j t-s j| ≤ L j*t)
    (balance : |(c true*s true-c false*s false)-(G₁-G₂)*D| ≤ R)
    (bias : |contrast c (endpoints u h)-(contrast c (means law₁)-contrast c (means law₂))| ≤ B)
    (feature : |F₁-F₂| ≤ eF) (cap : |G₂| ≤ K₂) :
    let U := (B/h+(c true*L true+c false*L false)*h/2+R)/|D|
    |G₁-G₂| ≤ U ∧ |G₁*F₁-G₂*F₂| ≤ U*|F₁|+K₂*eF := by
  dsimp only
  rw [sameLawContrast law₁ law₂ same c] at bias
  have bound := gainDiameter u d c s L hh hd hc cont der drift balance
    (by norm_num : |(0:ℝ)| ≤ 0) bias
  rw [zero_add] at bound
  exact ⟨bound, ContactDuration.contact_transfer bound cap feature⟩

end
end CVTL.Identifiability.ContactMeanDiameter
