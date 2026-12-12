import ThermalWindow
import CoupledTargets
import Mathlib.Topology.MetricSpace.HausdorffDistance

/-! Conditional identification of the reference cooling Q₂(T)=N(T)+b(T),
where b is the combined reference-relative background in watts on a fixed
one-dimensional design. The same temperature and reference apply across worlds. -/
namespace CVTL.Identifiability.ReferenceAnchors
noncomputable section
open Set

def coneLo (a b t L la lb : ℝ) := max (la-L*(t-a)) (lb-L*(b-t))
def coneHi (a b t L ua ub : ℝ) := min (ua+L*(t-a)) (ub+L*(b-t))

private theorem sumGap {n₁ n₂ b₁ b₂ eN eB : ℝ}
    (net : |n₁-n₂| ≤ eN) (bg : |b₁-b₂| ≤ eB) :
    |(n₁+b₁)-(n₂+b₂)| ≤ eN+eB := by
  rw [show (n₁+b₁)-(n₂+b₂)=(n₁-n₂)+(b₁-b₂) by ring]
  exact (abs_add_le ..).trans (add_le_add net bg)

/-- Use the two-sided cone intersection for *each* admissible background
and take the larger of the two oriented gaps. The two Lipschitz bounds may differ. -/
theorem coneDiameter {a b t L₁ L₂ la ua lb ub n₁ n₂ eN : ℝ} (f g : ℝ → ℝ)
    (ht : t ∈ Icc a b) (net : |n₁-n₂| ≤ eN)
    (lf : ∀ x ∈ Icc a b, ∀ y ∈ Icc a b, |f x-f y| ≤ L₁*|x-y|)
    (lg : ∀ x ∈ Icc a b, ∀ y ∈ Icc a b, |g x-g y| ≤ L₂*|x-y|)
    (fa : f a ∈ Icc la ua) (fb : f b ∈ Icc lb ub)
    (ga : g a ∈ Icc la ua) (gb : g b ∈ Icc lb ub) :
    |(n₁+f t)-(n₂+g t)| ≤ eN+
      max (coneHi a b t L₁ ua ub-coneLo a b t L₂ la lb)
          (coneHi a b t L₂ ua ub-coneLo a b t L₁ la lb) := by
  obtain ⟨fl,fu⟩ := ThermalWindow.cones ht lf fa fb
  obtain ⟨gl,gu⟩ := ThermalWindow.cones ht lg ga gb
  apply sumGap net (abs_le.mpr ⟨?_,?_⟩)
  · have m := le_max_right (coneHi a b t L₁ ua ub-coneLo a b t L₂ la lb)
      (coneHi a b t L₂ ua ub-coneLo a b t L₁ la lb)
    unfold coneHi coneLo at m ⊢
    linarith only [m,fl,gu]
  · have m := le_max_left (coneHi a b t L₁ ua ub-coneLo a b t L₂ la lb)
      (coneHi a b t L₂ ua ub-coneLo a b t L₁ la lb)
    unfold coneHi coneLo at m ⊢
    linarith only [m,gl,fu]

/-- The actual reported cooling interval when a net estimate supplies a band
[lN,uN] in watts. Its midpoint can be used without knowing the true background. -/
theorem targetInterval {a b t L la ua lb ub n lN uN : ℝ} (f : ℝ → ℝ)
    (ht : t ∈ Icc a b) (net : n ∈ Icc lN uN)
    (rate : ∀ x ∈ Icc a b, ∀ y ∈ Icc a b, |f x-f y| ≤ L*|x-y|)
    (fa : f a ∈ Icc la ua) (fb : f b ∈ Icc lb ub) :
    n+f t ∈ Icc (lN+coneLo a b t L la lb) (uN+coneHi a b t L ua ub) := by
  obtain ⟨hl,hu⟩ := ThermalWindow.cones ht rate fa fb
  exact ⟨add_le_add net.1 hl,add_le_add net.2 hu⟩

/-- A single simultaneous interval is a bound on the pairwise discrepancy
of two admissible backgrounds. A plus/minus error has twice that width. -/
theorem sharedInterval {f g l u : ℝ} (hf : f ∈ Icc l u) (hg : g ∈ Icc l u) :
    |f-g| ≤ u-l := abs_le.mpr ⟨by linarith only [hf.1,hg.2],by linarith only [hf.2,hg.1]⟩

/-- If the design target is an absolute error about a reported point, the
midpoint of a common certified interval has radius one half its diameter. -/
theorem midpointRadius {q l u : ℝ} (hq : q ∈ Icc l u) :
    |(l+u)/2-q| ≤ (u-l)/2 := abs_le.mpr ⟨by linarith only [hq.2],by linarith only [hq.1]⟩

/-- A radius-r cover of a temperature domain by observed anchors provides a
uniform diameter bound. w bounds full joint interval widths for the nuisance. -/
theorem coveredDomain {domain anchors : Set ℝ} {w r L₁ L₂ eN : ℝ} (N₁ N₂ f g : ℝ → ℝ)
    (included : anchors ⊆ domain) (cover : ∀ t ∈ domain, ∃ s ∈ anchors, |t-s| ≤ r)
    (net : ∀ t ∈ domain, |N₁ t-N₂ t| ≤ eN)
    (anchor : ∀ s ∈ anchors, |f s-g s| ≤ w)
    (l₁ : 0 ≤ L₁) (l₂ : 0 ≤ L₂)
    (lf : ∀ x ∈ domain, ∀ y ∈ domain, |f x-f y| ≤ L₁*|x-y|)
    (lg : ∀ x ∈ domain, ∀ y ∈ domain, |g x-g y| ≤ L₂*|x-y|) :
    ∀ t ∈ domain, |(N₁ t+f t)-(N₂ t+g t)| ≤ eN+w+(L₁+L₂)*r := by
  intro t ht
  obtain ⟨s,hs,near⟩ := cover t ht
  have first := (lf t ht s (included hs)).trans (mul_le_mul_of_nonneg_left near l₁)
  have last := (lg t ht s (included hs)).trans (mul_le_mul_of_nonneg_left near l₂)
  have gap : |f t-g t| ≤ w+(L₁+L₂)*r := by
    rw [show f t-g t=((f t-f s)+(f s-g s))-(g t-g s) by ring]
    have bound := (abs_sub ..).trans (add_le_add ((abs_add_le ..).trans (add_le_add first (anchor s hs))) last)
    exact bound.trans (le_of_eq (by ring))
  exact (sumGap (net t ht) gap).trans (le_of_eq (by ring))

/-- Between two adjacent anchors the covering radius is at most half the gap.
For a grid that omits an endpoint, a tail needs its own covering bound. -/
theorem bracketCover {a b t : ℝ} (ht : t ∈ Icc a b) :
    |t-a| ≤ (b-a)/2 ∨ |t-b| ≤ (b-a)/2 := by
  rw [abs_of_nonneg (sub_nonneg.mpr ht.1), abs_of_nonpos (sub_nonpos.mpr ht.2)]
  by_cases h : t-a ≤ (b-a)/2
  · exact Or.inl h
  · exact Or.inr (by linarith)

/-- A sufficient maximum gap for target *diameter* U in watts. -/
theorem permittedGap {gap L₁ L₂ eN w U : ℝ} (pos : 0 < L₁+L₂) :
    eN+w+(L₁+L₂)*(gap/2) ≤ U ↔ gap ≤ 2*(U-eN-w)/(L₁+L₂) := by
  rw [le_div_iff₀ pos]
  constructor <;> intro h <;> linarith

/-- An empty interior between two anchors attains that covering radius. -/
theorem gapMidpoint {anchors : Set ℝ} {a b : ℝ} (ab : a ≤ b) (left : a ∈ anchors)
    (clear : ∀ s ∈ anchors, s ≤ a ∨ b ≤ s) :
    Metric.infDist ((a+b)/2) anchors=(b-a)/2 := by
  apply le_antisymm
  · have upper := Metric.infDist_le_dist_of_mem (x := (a+b)/2) left
    rw [Real.dist_eq,abs_of_nonneg (by linarith : 0 ≤ (a+b)/2-a)] at upper
    linarith
  · apply (Metric.le_infDist ⟨a,left⟩).mpr
    intro s hs
    rw [Real.dist_eq]
    rcases clear s hs with sa|bs
    · exact (show (b-a)/2 ≤ (a+b)/2-s by linarith).trans (le_abs_self _)
    · exact (show (b-a)/2 ≤ -((a+b)/2-s) by linarith).trans (neg_le_abs _)

private theorem distSlope (anchors : Set ℝ) (x y : ℝ) :
    |Metric.infDist x anchors-Metric.infDist y anchors| ≤ |x-y| := by
  simpa only [Real.dist_eq,NNReal.coe_one,one_mul] using
    (Metric.lipschitz_infDist_pt anchors).dist_le_mul x y

/-- Both backgrounds interpolate the very same anchors of a base calibration.
The available slopes k₁,k₂ are *slack* above the base's own bound L₀.
With an identical N, their target separation is exactly their nuisance separation. -/
theorem anchorWitness (anchors : Set ℝ) (base N : ℝ → ℝ) {L₀ k₁ k₂ : ℝ}
    (h₁ : 0 ≤ k₁) (h₂ : 0 ≤ k₂) (rate : ∀ x y, |base x-base y| ≤ L₀*|x-y|) :
    let f := fun t => base t+k₁*Metric.infDist t anchors
    let g := fun t => base t-k₂*Metric.infDist t anchors
    (∀ a ∈ anchors, f a=base a ∧ g a=base a) ∧
    (∀ x y, |f x-f y| ≤ (L₀+k₁)*|x-y|) ∧
    (∀ x y, |g x-g y| ≤ (L₀+k₂)*|x-y|) ∧
    (∀ t, |(N t+f t)-(N t+g t)|=(k₁+k₂)*Metric.infDist t anchors) := by
  dsimp only
  refine ⟨fun a ha => by simp [Metric.infDist_zero_of_mem ha], ?_, ?_, ?_⟩
  · intro x y
    rw [show base x+k₁*Metric.infDist x anchors-(base y+k₁*Metric.infDist y anchors)=
      (base x-base y)+k₁*(Metric.infDist x anchors-Metric.infDist y anchors) by ring,add_mul]
    apply (abs_add_le ..).trans
    rw [abs_mul,abs_of_nonneg h₁]
    exact add_le_add (rate x y) (mul_le_mul_of_nonneg_left (distSlope anchors x y) h₁)
  · intro x y
    rw [show base x-k₂*Metric.infDist x anchors-(base y-k₂*Metric.infDist y anchors)=
      (base x-base y)-k₂*(Metric.infDist x anchors-Metric.infDist y anchors) by ring,add_mul]
    apply (abs_sub ..).trans
    rw [abs_mul,abs_of_nonneg h₂]
    exact add_le_add (rate x y) (mul_le_mul_of_nonneg_left (distSlope anchors x y) h₂)
  · intro t
    rw [show N t+(base t+k₁*Metric.infDist t anchors)-(N t+(base t-k₂*Metric.infDist t anchors))
      =(k₁+k₂)*Metric.infDist t anchors by ring, abs_of_nonneg (mul_nonneg (add_nonneg h₁ h₂) Metric.infDist_nonneg)]

/-- For exact constant anchors, fixed N, and no anchor in an open gap,
two admissible backgrounds attain the full half-gap-times-total-slope bound.
This does not require the unknown background itself to be constant. -/
theorem sharpGap (anchors : Set ℝ) (N : ℝ → ℝ) {a b level L₁ L₂ : ℝ}
    (l₁ : 0 ≤ L₁) (l₂ : 0 ≤ L₂) (ab : a ≤ b) (left : a ∈ anchors) (right : b ∈ anchors)
    (clear : ∀ s ∈ anchors, s ≤ a ∨ b ≤ s) :
    ∃ f g : ℝ → ℝ,
      (∀ s ∈ anchors, f s=level ∧ g s=level) ∧
      (∀ x y, |f x-f y| ≤ L₁*|x-y|) ∧ (∀ x y, |g x-g y| ≤ L₂*|x-y|) ∧
      |(N ((a+b)/2)+f ((a+b)/2))-(N ((a+b)/2)+g ((a+b)/2))|=(L₁+L₂)*((b-a)/2) ∧
      f a=g a ∧ f b=g b := by
  obtain ⟨atAnchors,lf,lg,sep⟩ := anchorWitness anchors (fun _ => level) N l₁ l₂
    (L₀:=0) (by intro x y; simp)
  refine ⟨_,_,atAnchors,?_,?_,?_,(atAnchors a left).1.trans (atAnchors a left).2.symm,
    (atAnchors b right).1.trans (atAnchors b right).2.symm⟩
  · simpa only [zero_add] using lf
  · simpa only [zero_add] using lg
  · exact (sep _).trans (congrArg (fun z => (L₁+L₂)*z) (gapMidpoint ab left clear))

/-- The coupled RHS gauge can use a shift that varies along an externally
specified temperature schedule; both its stage background and lift must be
allowed to shift together. The target-energy result alone does not impose this. -/
theorem scheduledGauge (m : ℝ → CoupledTargets.Model) (p : CoupledTargets.Fit)
    (path : ℝ → CoupledTargets.State) (times : Set ℝ) (T c : ℝ → ℝ) :
    CoupledTargets.Solves (fun t => CoupledTargets.shiftCalibration (m t) (c (T t))) p path times ↔
    CoupledTargets.Solves m p path times := by
  simp only [CoupledTargets.Solves,(CoupledTargets.calibration_gauge ..).1]

end
end CVTL.Identifiability.ReferenceAnchors
