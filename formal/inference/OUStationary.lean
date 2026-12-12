import OUFinite
import OUOrder

namespace CVTL.Inference.OUFinite
noncomputable section
open Matrix
open CVTL.Inference.OUEvent
open CVTL.Inference.OUOrder
open CVTL.Inference.OUBlock
variable {C : Type} [Fintype C] [DecidableEq C]

def channel : (es : List (Event C)) → Slots es → C
  | [], i => nomatch i
  | (_,_)::_, .inl i => i.val
  | (_,_)::es, .inr i => channel es i

def row : (es : List (Event C)) → Slots es → ℕ
  | [], i => nomatch i
  | (_,_)::_, .inl _ => 0
  | (_,_)::es, .inr i => row es i + 1

def gaps (τ : ℝ) (times : ℕ → ℝ) : List (Event C) → Prop
  | [] => True
  | (_,φ)::es => φ = rowDecay τ (times 0) (times 1) ∧ gaps τ (fun n => times (n+1)) es

private theorem next_mono {t : ℕ → ℝ} (ht : Monotone t) : Monotone (fun n => t (n+1)) :=
  fun _ _ h => ht (Nat.add_le_add_right h 1)

omit [Fintype C] in
/-- The response at any retained slot transports its own channel across the
elapsed physical time, even if intermediate events had a different mask. -/
theorem response_entry (τ : ℝ) (t : ℕ → ℝ) (ht : Monotone t) (es : List (Event C))
    (ok : gaps τ t es) (i : Slots es) (c : C) :
    response es i c = rowDecay τ (t 0) (t (row es i)) * (if channel es i = c then 1 else 0) := by
  induction es generalizing t with
  | nil => exact nomatch i
  | cons ev es ih =>
    obtain ⟨s,φ⟩ := ev
    obtain ⟨gap,rest⟩ := ok
    cases i with
    | inl i =>
      change (if i.val = c then (1:ℝ) else 0) = rowDecay τ (t 0) (t 0) * _
      simp [rowDecay,channel]
      rfl
    | inr i =>
      change φ * response es i c = rowDecay τ (t 0) (t (row es i + 1)) * _
      rw [ih _ (next_mono ht) rest, gap, ← mul_assoc, ordered_compose (ht (by omega : 0 ≤ 1))
        (ht (by omega : 1 ≤ row es i + 1))]
      rfl

omit [Fintype C] [DecidableEq C] in
theorem forecast_stationary (Q : Matrix C C ℝ) (φ : ℝ) : forecastCov Q Q φ = Q := by
  rw [forecastCov, ← add_smul, add_sub_cancel, one_smul]

private theorem left_cross (τ : ℝ) (t : ℕ → ℝ) (ht : Monotone t) (es : List (Event C))
    (ok : gaps τ (fun n => t (n+1)) es) (Q : Matrix C C ℝ) (s : Finset C) (i : s) (j : Slots es) :
    ((H (· ∈ s)) * Q * (rowDecay τ (t 0) (t 1) • response es).transpose) i j =
      rowDecay τ (t 0) (t (row es j+1)) * Q i.val (channel es j) := by
  rw [Matrix.mul_apply]
  simp only [selector_mul, Matrix.transpose_apply, Matrix.smul_apply, smul_eq_mul,
    response_entry τ (fun n => t (n+1)) (next_mono ht) es ok]
  rw [← ordered_compose (τ := τ) (ht (by omega : 0 ≤ 1)) (ht (by omega : 1 ≤ row es j + 1))]
  simp [mul_ite, mul_comm]

/-- At stationary start the dense covariance for retained (event,channel)
slots is exactly the OU stationary kernel plus white noise for equal event IDs.
Distinct event IDs may have the same timestamp. -/
theorem stationary_entry {τ : ℝ} (hτ : 0 < τ) (t : ℕ → ℝ) (ht : Monotone t)
    (Q R : Matrix C C ℝ) (qs : Q.transpose = Q) (es : List (Event C))
    (ok : gaps τ t es) (i j : Slots es) :
    covariance Q R Q es i j =
      stationaryDecay τ (t (row es i)) (t (row es j)) * Q (channel es i) (channel es j) +
      (if row es i = row es j then R (channel es i) (channel es j) else 0) := by
  induction es generalizing t with
  | nil => exact nomatch i
  | cons ev es ih =>
    obtain ⟨s,φ⟩ := ev
    obtain ⟨gap,rest⟩ := ok
    rw [event_cov, forecast_stationary]
    rcases i with i|i <;> rcases j with j|j
    · simp [row, channel, kept, stationaryDecay]
    · change ((H (· ∈ s)) * Q * (φ • response es).transpose) i j = _
      rw [gap,left_cross τ t ht es rest]
      simp [row,channel, (rowDecay_eq_iff hτ).2 (ht (Nat.zero_le _))]
    · change ((φ • response es) * Q * (H (· ∈ s)).transpose) i j = _
      have tr := congrArg (fun M : Matrix s (Slots es) ℝ => M j i)
        (Matrix.transpose_mul ((φ • response es) * Q) (H (· ∈ s)).transpose)
      simp only [Matrix.transpose_apply, Matrix.transpose_mul, Matrix.transpose_transpose, qs] at tr
      rw [tr, ← Matrix.mul_assoc, gap, left_cross τ t ht es rest]
      have sym := congrArg (fun M : Matrix C C ℝ => M j.val (channel es i)) qs
      change Q (channel es i) j.val = Q j.val (channel es i) at sym
      simp [row, channel, sym, (rowDecay_eq_iff hτ).2 (ht (Nat.zero_le _)), stationaryDecay, abs_sub_comm (t (row es i+1)) (t 0)]
    · change covariance Q R Q es i j = _
      simpa only [row, channel, Nat.add_right_cancel_iff] using ih (fun n => t (n+1)) (next_mono ht) rest i j

omit [Fintype C] [DecidableEq C] in
theorem gaps_range {τ : ℝ} (hτ : 0 < τ) (t : ℕ → ℝ) (es : List (Event C)) (ok : gaps τ t es) :
    ∀ ev ∈ es, 0 ≤ ev.2 ∧ ev.2 ≤ 1 := by
  induction es generalizing t with
  | nil => simp
  | cons ev es ih =>
    obtain ⟨s,φ⟩ := ev
    obtain ⟨eq,rest⟩ := ok
    intro k hk
    rcases List.mem_cons.mp hk with rfl|hm
    · change 0 ≤ φ ∧ φ ≤ 1
      rw [eq]
      exact ⟨(Real.exp_pos _).le, Real.exp_le_one_iff.mpr
        (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (le_max_right ..)) hτ.le)⟩
    · exact ih _ rest _ hm

/-- Stationary, equicorrelated OU plus same-event equicorrelated white noise.
This finite dense covariance is indexed by the retained (event,channel) slots.
scheduling/coalescing precedes this theorem; t maps event IDs to their physical event times. -/
theorem stationary_likelihood {q w ρ τ : ℝ} (hq : 0 ≤ q) (hw : 0 < w) (hρ : 0 ≤ ρ)
    (upper : ρ < 1) (hτ : 0 < τ) (t : ℕ → ℝ) (sorted : Monotone t)
    (es : List (Event C)) (ok : gaps τ t es) (y : Slots es → ℝ) :
    let Q : Matrix C C ℝ := q • equicorr ρ
    let R : Matrix C C ℝ := w • equicorr ρ
    let K : Matrix (Slots es) (Slots es) ℝ := fun i j =>
      stationaryDecay τ (t (row es i)) (t (row es j)) * Q (channel es i) (channel es j) +
      (if row es i = row es j then R (channel es i) (channel es j) else 0)
    IsUnit K.det ∧ density K y = scan Q R es Q 0 y := by
  let Q : Matrix C C ℝ := q • equicorr ρ
  let R : Matrix C C ℝ := w • equicorr ρ
  have qs : Q.transpose = Q := by simp [Q, Matrix.transpose_smul, equicorr_symmetric]
  have adm := white_admissible hq hw hρ upper es (gaps_range hτ t es ok) Q qs
    (form_scale (equicorr_nonneg hρ upper) hq)
  have f := finite_likelihood Q R es Q 0 y adm
  rw [Matrix.mulVec_zero, sub_zero] at f
  have eq := Matrix.ext (stationary_entry hτ t sorted Q R qs es ok)
  rw [eq] at f
  exact f

end
end CVTL.Inference.OUFinite
