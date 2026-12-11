import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Tactic
open Set MeasureTheory intervalIntegral

namespace CVTL.Quadrature
theorem momentRemainder {ι : Type*} [Fintype ι] (w x : ι → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hx : ∀ i, x i ∈ Icc 0 1)
    (K : Finset ℕ) (c : ℕ → ℝ) (f : ℝ → ℝ)
    (hf : IntervalIntegrable f volume 0 1) {ε : ℝ}
    (hε : ∀ u ∈ Icc (0:ℝ) 1, |f u - ∑ k ∈ K, c k * u^k| ≤ ε) :
    |(∫ u in (0:ℝ)..1, f u) - ∑ i, w i * f (x i)| ≤
      ε * (1 + ∑ i, w i) +
      ∑ k ∈ K, |c k| * |1 / ((k:ℝ)+1) - ∑ i, w i * (x i)^k| := by
  let p := fun u : ℝ => ∑ k ∈ K, c k * u^k
  let Q := fun g : ℝ → ℝ => ∑ i, w i * g (x i)
  have hp : Continuous p := by dsimp [p]; fun_prop
  have E : |(∫ u in (0:ℝ)..1, f u) - ∫ u in (0:ℝ)..1, p u| ≤ ε := by
    rw [← integral_sub hf (hp.intervalIntegrable _ _)]
    refine (abs_integral_le_integral_abs zero_le_one).trans ?_
    have h := integral_mono_on zero_le_one (hf.sub (hp.intervalIntegrable _ _)).abs
      (intervalIntegrable_const (c := ε)) hε
    simpa [p] using h
  have D : |Q f - Q p| ≤ ε * ∑ i, w i := by
    dsimp [Q]
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs ..).trans (Finset.sum_le_sum (fun i _ => ?_))
    rw [← mul_sub, abs_mul, abs_of_nonneg (hw i), mul_comm ε]
    exact mul_le_mul_of_nonneg_left (hε _ (hx i)) (hw i)
  have Ip : (∫ u in (0:ℝ)..1, p u) = ∑ k ∈ K, c k * (1 / ((k:ℝ)+1)) := by
    dsimp [p]
    rw [integral_finsetSum (fun k _ => Continuous.intervalIntegrable (by fun_prop) _ _)]
    simp [intervalIntegral.integral_const_mul, integral_pow]
  have Qp : Q p = ∑ k ∈ K, c k * ∑ i, w i * (x i)^k := by
    dsimp [Q,p]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => by ring
  have P : |(∫ u in (0:ℝ)..1, p u) - Q p| ≤
      ∑ k ∈ K, |c k| * |1 / ((k:ℝ)+1) - ∑ i, w i * (x i)^k| := by
    rw [Ip,Qp,← Finset.sum_sub_distrib]
    simpa only [← mul_sub, abs_mul] using
      (Finset.abs_sum_le_sum_abs
        (fun k => c k * (1 / ((k:ℝ)+1)) - c k * ∑ i, w i * (x i)^k) K)
  change |(∫ u in (0:ℝ)..1, f u) - Q f| ≤ _
  rw [abs_sub_comm] at D
  linarith only [E, D, P, abs_sub_le (∫ u in (0:ℝ)..1, f u) (∫ u in (0:ℝ)..1, p u) (Q p),
    abs_sub_le (∫ u in (0:ℝ)..1, f u) (Q p) (Q f)]
end CVTL.Quadrature
