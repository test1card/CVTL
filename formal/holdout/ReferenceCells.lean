import ReferenceWindow
import ThermometerSupport
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-! Time-cell integration of a reference-relative background in watts.
Each calibration and foreground reading refers to the same temperature coordinate
and reference regime. Energy integrates elapsed time in seconds. -/

namespace CVTL.Identifiability.ReferenceCells
open Set MeasureTheory CVTL.Holdout.ThermometerSupport
open scoped NNReal

/-- Multiple anchors constrain the same true background at the foreground temperature.
Each anchor temperature and watt reading lie in simultaneous calibration intervals. -/
theorem anchorIntersection {ι : Type*} (A : Finset ι) (present : A.Nonempty)
    (f : ℝ → ℝ) (s a b l u : ι → ℝ) {t p q L : ℝ}
    (foreground : t ∈ Icc p q) (nonneg : 0 ≤ L)
    (locations : ∀ i ∈ A, s i ∈ Icc (a i) (b i))
    (calibrations : ∀ i ∈ A, f (s i) ∈ Icc (l i) (u i))
    (transport : ∀ i ∈ A, |f t - f (s i)| ≤ L*|t-s i|) :
    f t ∈ Icc (A.sup' present (fun i => l i - L*max (q-a i) (b i-p)))
      (A.inf' present (fun i => u i + L*max (q-a i) (b i-p))) := by
  have bound (i) (hi : i ∈ A) := ReferenceWindow.transportAnchor f (calibrations i hi)
    (transport i hi) nonneg (ReferenceWindow.bandDistance foreground (locations i hi))
  exact ⟨Finset.sup'_le _ _ (fun i hi => (bound i hi).1),
    Finset.le_inf' _ _ (fun i hi => (bound i hi).2)⟩

/-- Apply a local calibration slope to a qualifying foreground band and anchor
temperature bands, all on the same calibrated domain. -/
theorem anchorIntersectionOn {ι : Type*} (A : Finset ι) (present : A.Nonempty)
    (f T : ℝ → ℝ) (s a b l u : ι → ℝ) {t p q : ℝ} {K : NNReal} {domain : Set ℝ}
    (foreground : T t ∈ Icc p q) (foregroundDomain : Icc p q ⊆ domain)
    (locations : ∀ i ∈ A, s i ∈ Icc (a i) (b i))
    (anchorDomains : ∀ i ∈ A, Icc (a i) (b i) ⊆ domain)
    (calibrations : ∀ i ∈ A, f (s i) ∈ Icc (l i) (u i))
    (rate : LipschitzOnWith K f domain) :
    f (T t) ∈ Icc (A.sup' present (fun i => l i - K*max (q-a i) (b i-p)))
      (A.inf' present (fun i => u i + K*max (q-a i) (b i-p))) := by
  apply anchorIntersection A present f s a b l u foreground K.coe_nonneg locations calibrations
  intro i hi
  simpa only [Real.dist_eq] using
    rate.dist_le_mul (T t) (foregroundDomain foreground) (s i) (anchorDomains i hi (locations i hi))

/-- Sum signed joule intervals already established for the integral on each cell.
The per-cell bounds may combine several certificates for the same integral. -/
theorem sumCellEnergy (time lo hi : ℕ → ℝ) (background : ℝ → ℝ) (n : ℕ)
    (integrable : ∀ j < n, IntervalIntegrable background volume (time j) (time (j+1)))
    (cell : ∀ j < n, (∫ t in time j..time (j+1), background t) ∈ Icc (lo j) (hi j)) :
    (∫ t in time 0..time n, background t) ∈
      Icc (∑ j ∈ Finset.range n, lo j) (∑ j ∈ Finset.range n, hi j) := by
  rw [← intervalIntegral.sum_integral_adjacent_intervals integrable]
  exact ⟨Finset.sum_le_sum (fun j hj => (cell j (Finset.mem_range.mp hj)).1),
    Finset.sum_le_sum (fun j hj => (cell j (Finset.mem_range.mp hj)).2)⟩

/-- Integrating the signed correction over adjacent elapsed-time cells gives
a joule interval. The temperature trace and the background may vary within cells;
only the watt enclosures and integrability are needed here. -/
theorem windowEnergy (time lo hi : ℕ → ℝ) (background : ℝ → ℝ) (n : ℕ)
    (ordered : ∀ j < n, time j ≤ time (j+1))
    (integrable : ∀ j < n, IntervalIntegrable background volume (time j) (time (j+1)))
    (band : ∀ j < n, ∀ t ∈ Icc (time j) (time (j+1)), background t ∈ Icc (lo j) (hi j)) :
    (∫ t in time 0..time n, background t) ∈
      Icc (∑ j ∈ Finset.range n, (time (j+1) - time j)*lo j)
          (∑ j ∈ Finset.range n, (time (j+1) - time j)*hi j) := by
  have cell (j) (hj : j < n) :
      (∫ t in time j..time (j+1), background t) ∈
        Icc ((time (j+1) - time j)*lo j) ((time (j+1) - time j)*hi j) := by
    constructor
    · simpa only [intervalIntegral.integral_const, smul_eq_mul] using
        intervalIntegral.integral_mono_on (ordered j hj) (intervalIntegrable_const)
          (integrable j hj) (fun t ht => (band j hj t ht).1)
    · simpa only [intervalIntegral.integral_const, smul_eq_mul] using
        intervalIntegral.integral_mono_on (ordered j hj) (integrable j hj)
          intervalIntegrable_const (fun t ht => (band j hj t ht).2)
  exact sumCellEnergy time _ _ background n integrable cell

/-- The anchor reading is in watts at the true temperature `s i`; its
nominal temperature differs by at most `η i` kelvins. Transport to each
nominal location, then enclose the background at any calibrated temperature. -/
theorem nominalAnchorEnvelope {ι : Type*} (A : Finset ι) (present : A.Nonempty)
    (f : ℝ → ℝ) (s nominal η lo hi : ι → ℝ) {K : ℝ≥0} {domain : Set ℝ}
    (rate : LipschitzOnWith K f domain)
    (trueLocations : ∀ i ∈ A, s i ∈ domain) (nominalLocations : ∀ i ∈ A, nominal i ∈ domain)
    (locationError : ∀ i ∈ A, |nominal i-s i| ≤ η i)
    (readings : ∀ i ∈ A, f (s i) ∈ Icc (lo i) (hi i)) {t : ℝ} (ht : t ∈ domain) :
    f t ∈ Icc (lower A present nominal (fun i => lo i - K*η i) K t)
      (upper A present nominal (fun i => hi i + K*η i) K t) := by
  apply boundsOn A present nominal _ _ K rate nominalLocations _ ht
  intro i hiA
  apply ReferenceWindow.transportAnchor f (readings i hiA) _ K.coe_nonneg (locationError i hiA)
  simpa only [Real.dist_eq] using
    rate.dist_le_mul (nominal i) (nominalLocations i hiA) (s i) (trueLocations i hiA)

end CVTL.Identifiability.ReferenceCells
