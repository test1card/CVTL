import OUStationary

namespace CVTL.Inference.OUStream
noncomputable section
open Matrix
open CVTL.Inference.OUEvent
open CVTL.Inference.OUBlock
open CVTL.Inference.OUFinite
open CVTL.Inference.OUOrder
variable {C : Type} [Fintype C] [DecidableEq C]

/-- Entries are already assigned to the grouped event by the schedule. Times denote
event times. available is the intersection of structural presence and the user mask. -/
structure Raw (C : Type) where
  time : ℝ
  available : Finset C
  obs : C → ℝ

def advance (τ : ℝ) (r : Raw C) (rs : List (Raw C)) : ℝ :=
  rowDecay τ r.time ((rs.head?.map Raw.time).getD r.time)

def events (τ : ℝ) : List (Raw C) → List (Event C)
  | [] => []
  | r::rs => (r.available,advance τ r rs) :: events τ rs

def obs (τ : ℝ) : (rs : List (Raw C)) → Slots (events τ rs) → ℝ
  | [], i => nomatch i
  | r::_, .inl i => r.obs i.val
  | _::rs, .inr i => obs τ rs i

/-- Like the scan's seen/last_t/posterior. A missing event cannot become the last observed time. -/
abbrev State (C : Type) := Option (ℝ × (C → ℝ) × Matrix C C ℝ)

def predict (Q : Matrix C C ℝ) (τ t : ℝ) : State C → (C → ℝ) × Matrix C C ℝ
  | none => (0,Q)
  | some (last,m,P) => (rowDecay τ last t • m, forecastCov Q P (rowDecay τ last t))

/-- Per-event score uses the padded inverse quadratic and determinant, with
normalization by the number of present channels. OUEvent.cholesky_outputs supplies
the exact triangular-solve and log-diagonal interpretation. -/
def update (Q R : Matrix C C ℝ) (τ : ℝ) (r : Raw C) (st : State C) : ℝ × State C :=
  let (m,P) := predict Q τ r.time st
  let p := (· ∈ r.available)
  let M := pad p (P+R)
  let e := (D p).mulVec (r.obs-m)
  let K := P*D p*M⁻¹
  let U := P-K*(P*D p).transpose
  (-(e ⬝ᵥ M⁻¹.mulVec e + Real.log M.det + r.available.card*Real.log (2*Real.pi))/2,
   some (r.time,m+K.mulVec e,(2:ℝ)⁻¹ • (U+U.transpose)))

def filterScan (Q R : Matrix C C ℝ) (τ : ℝ) : List (Raw C) → State C → ℝ
  | [], _ => 0
  | r::rs, st => if r.available.Nonempty then
      let (d,st') := update Q R τ r st
      d+filterScan Q R τ rs st'
    else filterScan Q R τ rs st

theorem skip_empty (Q R : Matrix C C ℝ) (τ : ℝ) (rs : List (Raw C)) (st : State C) :
    filterScan Q R τ rs st = filterScan Q R τ (rs.filter (fun r => decide r.available.Nonempty)) st := by
  induction rs generalizing st with
  | nil => rfl
  | cons r rs ih => by_cases h : r.available.Nonempty <;> simp [h, filterScan, ih]

theorem selected (s : Finset C) (x : C → ℝ) :
    (H (· ∈ s)).mulVec x = fun i => x i.val := by
  ext i
  simp [H, Matrix.mulVec, dotProduct]

theorem update_agrees (Q R P : Matrix C C ℝ) (τ : ℝ) (r : Raw C) (st : State C)
    (m : C → ℝ) (pr : predict Q τ r.time st = (m,P)) (ps : P.transpose = P) (rs : R.transpose = R)
    (unit : IsUnit (small r.available P R).det) :
    let e := (fun i : r.available => r.obs i.val) - (H (· ∈ r.available)).mulVec m
    update Q R τ r st = (density (small r.available P R) e,
      some (r.time,m+(gain r.available P R).mulVec e,post r.available P R)) := by
  let s := r.available
  let p : C → Prop := (· ∈ s)
  let : DecidablePred p := fun x => inferInstanceAs (Decidable (x ∈ s))
  have inst : Subtype.fintype p = Finset.Subtype.fintype s := Subsingleton.elim _ _
  have un : IsUnit (@Matrix.det (Subtype p) _ (Subtype.fintype p) ℝ _ (kept p (P+R))) := by rw [inst]; exact unit
  have hm := mean_update p P (P+R) un m (r.obs-m)
  have hc := covariance_update p P (P+R) un
  have hq := quadratic p (P+R) un (r.obs-m)
  have hl := log_det p (P+R)
  have sym := (covariance_symmetric p P (P+R) ps (pad_symmetric p (by rw [Matrix.transpose_add,ps,rs]))).2
  rw [inst] at hm hc hq hl
  have sel : (H p).mulVec (r.obs-m) =
      (fun i : s => r.obs i.val) - (H (· ∈ s)).mulVec m := by
    rw [Matrix.mulVec_sub, selected]
  rw [sel] at hm hq
  simp only [update, pr]
  change ((-(_ + _ + (s.card:ℝ)*_) / 2), some (r.time,_,_)) = _
  rw [hm, sym, hc, hq, hl]
  simp [density, small, s, p, gain, post]

private theorem scan_cons (Q R P : Matrix C C ℝ) (τ : ℝ) (r : Raw C)
    (rs : List (Raw C)) (m : C → ℝ) :
    let e := (fun i : r.available => r.obs i.val) - (H (· ∈ r.available)).mulVec m
    let φ := advance τ r rs
    scan Q R (events τ (r::rs)) P m (obs τ (r::rs)) =
      density (small r.available P R) e +
      scan Q R (events τ rs) (forecastCov Q (post r.available P R) φ)
        (φ • (m+(gain r.available P R).mulVec e)) (obs τ rs) := rfl

/-- Identity of the full-channel, padded filter with the retained rectangular
filter, including the choice of the last retained posterior and time. -/
theorem scan_agrees (Q R : Matrix C C ℝ) (τ : ℝ) (rs : List (Raw C))
    (rsym : R.transpose = R) (all : ∀ r ∈ rs, r.available.Nonempty) (st : State C)
    (P : Matrix C C ℝ) (m : C → ℝ)
    (head : ∀ r tail, rs = r::tail → predict Q τ r.time st = (m,P))
    (ok : admissible Q R (events τ rs) P) :
    filterScan Q R τ rs st = scan Q R (events τ rs) P m (obs τ rs) := by
  induction rs generalizing st P m with
  | nil => rfl
  | cons r rs ih =>
    obtain ⟨ps,hs,u,rest⟩ := ok
    have pr := head r rs rfl
    have up := update_agrees Q R P τ r st m pr ps rsym u
    rw [filterScan, ite_eq_left (all r (by simp)), up, scan_cons]
    simp only
    rw [add_right_inj]
    apply ih (fun k h => all k (List.mem_cons_of_mem _ h)) _ _ _ _ rest
    intro k ks h
    subst rs
    rfl

def timeAt (default : ℝ) : List (Raw C) → ℕ → ℝ
  | [], _ => default
  | r::_, 0 => r.time
  | r::rs, n+1 => timeAt r.time rs n

omit [Fintype C] [DecidableEq C] in
theorem packed_gaps (τ fallback : ℝ) (rs : List (Raw C)) : gaps τ (timeAt fallback rs) (events τ rs) := by
  induction rs generalizing fallback with
  | nil => trivial
  | cons r rs ih =>
    constructor
    · cases rs <;> rfl
    · exact ih r.time

omit [Fintype C] [DecidableEq C] in
theorem time_order (fallback : ℝ) (rs : List (Raw C)) (h : rs.Pairwise (fun a b => a.time ≤ b.time)) :
    Monotone (timeAt fallback rs) := by
  induction rs generalizing fallback with
  | nil => exact monotone_const
  | cons r rs ih =>
    obtain ⟨earlier,rest⟩ := List.pairwise_cons.mp h
    apply monotone_nat_of_le_succ
    intro n
    cases n with
    | zero => cases rs with
              | nil => exact le_rfl
              | cons k ks => exact earlier k (by simp)
    | succ n => exact ih r.time rest (Nat.le_succ n)

omit [Fintype C] [DecidableEq C] in
/-- The sum of per-event normalized scores equals the source's final normalization
using the total squared whitened norm, summed log determinants and observed count. -/
theorem sum_scores (terms : List (ℝ × ℝ × ℕ)) :
    (terms.map (fun x => -(x.1+x.2.1+x.2.2*Real.log (2*Real.pi))/2)).sum =
      -((terms.map (·.1)).sum + (terms.map (·.2.1)).sum +
        (terms.map (·.2.2)).sum * Real.log (2*Real.pi))/2 := by
  induction terms with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, Nat.cast_add]
    rw [ih]
    ring

/-- On exact real event inputs the padded grouped filter has the normalized
density of the observed slots of the stationary OU plus white covariance.
The row indicator refers to event identity, also when two times coincide. -/
theorem normalized_likelihood {q w ρ τ : ℝ} (hq : 0 ≤ q) (hw : 0 < w) (hρ : 0 ≤ ρ)
    (upper : ρ < 1) (hτ : 0 < τ) (rows : List (Raw C))
    (sorted : (rows.filter (fun r => decide r.available.Nonempty)).Pairwise (fun a b => a.time ≤ b.time)) :
    let rs := rows.filter (fun r => decide r.available.Nonempty)
    let es := events τ rs
    let t := timeAt 0 rs
    let Q : Matrix C C ℝ := q • equicorr ρ
    let R : Matrix C C ℝ := w • equicorr ρ
    let K : Matrix (Slots es) (Slots es) ℝ := fun i j =>
      stationaryDecay τ (t (row es i)) (t (row es j)) * Q (channel es i) (channel es j) +
      (if row es i = row es j then R (channel es i) (channel es j) else 0)
    IsUnit K.det ∧ filterScan Q R τ rows none = density K (obs τ rs) := by
  let rs := rows.filter (fun r => decide r.available.Nonempty)
  let es := events τ rs
  let Q : Matrix C C ℝ := q • equicorr ρ
  let R : Matrix C C ℝ := w • equicorr ρ
  have qs : Q.transpose = Q := by simp [Q, Matrix.transpose_smul, equicorr_symmetric]
  have rsym : R.transpose = R := by simp [R, Matrix.transpose_smul, equicorr_symmetric]
  have g := packed_gaps τ 0 rs
  have h := stationary_likelihood hq hw hρ upper hτ _ (time_order 0 rs sorted) es g (obs τ rs)
  refine ⟨h.1, ?_⟩
  rw [skip_empty]
  apply Eq.trans _ h.2.symm
  have all : ∀ r ∈ rs, r.available.Nonempty := by
    intro r hr
    exact of_decide_eq_true (List.mem_filter.mp hr).2
  exact scan_agrees Q R τ rs rsym all none Q 0 (fun _ _ _ => rfl)
    (white_admissible hq hw hρ upper es (gaps_range hτ _ es g) Q qs (form_scale (equicorr_nonneg hρ upper) hq))

end
end CVTL.Inference.OUStream
