import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# Window Error Convexity & Shortest Sufficient Window Optimality (OED2 M5)

Formalizes the continuous window error model
`U(L) = A / L + B + D * L` (`A ≥ 0, B ≥ 0, D ≥ 0, L > 0`)
evaluated on a finite uniform feasible grid `L_k = L_min + k * q` (`k : Fin (n + 1)`).

Key proved properties:
1. Discrete convexity / nondecreasing forward differences (`windowError_forwardDiff_mono`,
   `windowError_forwardDiff_le_of_le`): `U(L_{k+1}) - U(L_k) ≤ U(L_{k+2}) - U(L_{k+1})`;
2. Global optimality from a local discrete slope sign change (`windowError_local_min_is_global`),
   directly backing binary-search minimization in `windows.py` and `cooldown_adaptive.py`;
3. Existence and exact minimality of the shortest sufficient window (`shortest_sufficient_exists_and_minimal`):
   `L* ≤ L` for every feasible `L` meeting `U(L) ≤ target`;
4. Soundness of the `budget_unreachable` / `unresolved` verdict when every grid window
   exceeds `target` (`budget_unreachable_sound`).
-/

namespace CVTL.AdaptiveOED.WindowOptimality

noncomputable section

/-- Continuous surrogate window error model `U(L) = A / L + B + D * L`. -/
structure WindowErrorModel where
  A : ℝ
  B : ℝ
  D : ℝ
  hA : 0 ≤ A
  hB : 0 ≤ B
  hD : 0 ≤ D

/-- Evaluate `U(L) = A / L + B + D * L`. -/
def WindowErrorModel.eval (m : WindowErrorModel) (L : ℝ) : ℝ :=
  m.A / L + m.B + m.D * L

/-- Uniform discrete feasible grid `L_k = L_min + k * q` for `k ∈ {0, ..., n}`. -/
structure WindowGrid (n : ℕ) where
  lMin : ℝ
  q : ℝ
  hlMin : 0 < lMin
  hq : 0 < q

/-- Grid window duration `L_k = L_min + k * q`. -/
def WindowGrid.point {n : ℕ} (g : WindowGrid n) (k : ℕ) : ℝ :=
  g.lMin + (k : ℝ) * g.q

theorem WindowGrid.point_pos {n : ℕ} (g : WindowGrid n) (k : ℕ) :
    0 < g.point k := by
  unfold WindowGrid.point
  have h1 : 0 ≤ (k : ℝ) * g.q := mul_nonneg (Nat.cast_nonneg k) g.hq.le
  linarith [g.hlMin]

theorem WindowGrid.point_succ {n : ℕ} (g : WindowGrid n) (k : ℕ) :
    g.point (k + 1) = g.point k + g.q := by
  unfold WindowGrid.point
  push_cast
  ring

theorem WindowGrid.point_mono {n : ℕ} (g : WindowGrid n) {k₁ k₂ : ℕ} (h : k₁ ≤ k₂) :
    g.point k₁ ≤ g.point k₂ := by
  unfold WindowGrid.point
  have hcast : (k₁ : ℝ) ≤ (k₂ : ℝ) := Nat.cast_le.mpr h
  nlinarith [g.hq]

theorem WindowGrid.point_strictMono {n : ℕ} (g : WindowGrid n) {k₁ k₂ : ℕ} (h : k₁ < k₂) :
    g.point k₁ < g.point k₂ := by
  unfold WindowGrid.point
  have hcast : (k₁ : ℝ) < (k₂ : ℝ) := Nat.cast_lt.mpr h
  nlinarith [g.hq]

/-- Discrete forward difference `ΔU(k) = U(L_{k+1}) - U(L_k)`. -/
def forwardDiff {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n) (k : ℕ) : ℝ :=
  m.eval (g.point (k + 1)) - m.eval (g.point k)

/-- Closed-form expression for the discrete forward difference:
    `ΔU(k) = -(A * q) / (L_k * L_{k+1}) + D * q`. -/
lemma forwardDiff_eq {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n) (k : ℕ) :
    forwardDiff m g k = -(m.A * g.q) / (g.point k * g.point (k + 1)) + m.D * g.q := by
  unfold forwardDiff WindowErrorModel.eval
  have h0 : g.point k ≠ 0 := (g.point_pos k).ne'
  have h1 : g.point (k + 1) ≠ 0 := (g.point_pos (k + 1)).ne'
  rw [g.point_succ k] at h1 ⊢
  field_simp [h0, h1]
  ring

/-- Discrete convexity: forward differences of `U(L_k)` are nondecreasing:
    `U(L_{k+1}) - U(L_k) ≤ U(L_{k+2}) - U(L_{k+1})`. -/
theorem windowError_forwardDiff_mono {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n) (k : ℕ) :
    forwardDiff m g k ≤ forwardDiff m g (k + 1) := by
  rw [forwardDiff_eq, forwardDiff_eq]
  have hp0 : 0 < g.point k := g.point_pos k
  have hp1 : 0 < g.point (k + 1) := g.point_pos (k + 1)
  have hp2 : 0 < g.point (k + 2) := g.point_pos (k + 2)
  have hden0 : 0 < g.point k * g.point (k + 1) := mul_pos hp0 hp1
  have hden1 : 0 < g.point (k + 1) * g.point (k + 2) := mul_pos hp1 hp2
  have hlt : g.point k ≤ g.point (k + 2) := g.point_mono (by omega)
  have hden_le : g.point k * g.point (k + 1) ≤ g.point (k + 1) * g.point (k + 2) := by
    nlinarith
  have hinv :
      (g.point (k + 1) * g.point (k + 2))⁻¹ ≤ (g.point k * g.point (k + 1))⁻¹ :=
    inv_anti₀ hden0 hden_le
  have hAq : 0 ≤ m.A * g.q := mul_nonneg m.hA g.hq.le
  have hdiv :
      (m.A * g.q) / (g.point (k + 1) * g.point (k + 2)) ≤
        (m.A * g.q) / (g.point k * g.point (k + 1)) := by
    simpa [div_eq_mul_inv] using mul_le_mul_of_nonneg_left hinv hAq
  have hneg :
      -(m.A * g.q) / (g.point k * g.point (k + 1)) ≤
        -(m.A * g.q) / (g.point (k + 1) * g.point (k + 2)) := by
    rw [neg_div, neg_div]
    linarith
  linarith

/-- Forward differences are monotone over arbitrary index pairs `k₁ ≤ k₂`. -/
theorem windowError_forwardDiff_le_of_le {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    {k₁ k₂ : ℕ} (h : k₁ ≤ k₂) :
    forwardDiff m g k₁ ≤ forwardDiff m g k₂ := by
  induction h with
  | refl => exact le_rfl
  | step _ ih => exact le_trans ih (windowError_forwardDiff_mono m g _)

/-- If `ΔU(j) ≤ 0` for all `j < kStar`, then `U` is nonincreasing up to `kStar`. -/
private lemma eval_le_of_le_left {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    {kStar k : ℕ} (hk : k ≤ kStar)
    (hLeft : ∀ j, j < kStar → forwardDiff m g j ≤ 0) :
    m.eval (g.point kStar) ≤ m.eval (g.point k) := by
  induction hk with
  | refl => exact le_rfl
  | @step r hkr ih =>
      have hr : r < r + 1 := Nat.lt_succ_self r
      have hstep : m.eval (g.point (r + 1)) - m.eval (g.point r) ≤ 0 := hLeft r hr
      have ih' := ih (fun j hj => hLeft j (Nat.lt_trans hj hr))
      linarith

/-- If `0 ≤ ΔU(j)` for all `j ≥ kStar`, then `U` is nondecreasing from `kStar` onward. -/
private lemma eval_le_of_ge_right {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    {kStar k : ℕ} (hk : kStar ≤ k)
    (hRight : ∀ j, kStar ≤ j → 0 ≤ forwardDiff m g j) :
    m.eval (g.point kStar) ≤ m.eval (g.point k) := by
  induction hk with
  | refl => exact le_rfl
  | @step r hkr ih =>
      have hstep : 0 ≤ m.eval (g.point (r + 1)) - m.eval (g.point r) := hRight r hkr
      linarith

/-- Global optimality from a local discrete slope sign change:
    if `kStar` has `ΔU(kStar - 1) ≤ 0` (or `kStar = 0`) and `0 ≤ ΔU(kStar)` (or `kStar = n`),
    then `kStar` is a global minimizer of `U(L_k)` over the entire grid `Fin (n + 1)`. -/
theorem windowError_local_min_is_global {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    (kStar : Fin (n + 1))
    (hLeft : kStar.1 = 0 ∨ forwardDiff m g (kStar.1 - 1) ≤ 0)
    (hRight : kStar.1 = n ∨ 0 ≤ forwardDiff m g kStar.1) :
    ∀ k : Fin (n + 1), m.eval (g.point kStar.1) ≤ m.eval (g.point k.1) := by
  intro k
  by_cases hle : k.1 ≤ kStar.1
  · apply eval_le_of_le_left m g hle
    intro j hj
    rcases hLeft with hz | hneg
    · omega
    · have hjk : j ≤ kStar.1 - 1 := by omega
      exact le_trans (windowError_forwardDiff_le_of_le m g hjk) hneg
  · have hge : kStar.1 ≤ k.1 := by omega
    rcases hRight with htop | hpos
    · exfalso
      have hklt : k.1 ≤ n := Nat.le_of_lt_succ k.2
      omega
    · apply eval_le_of_ge_right m g hge
      intro j hj
      exact le_trans hpos (windowError_forwardDiff_le_of_le m g hj)

/-! ### Shortest sufficient window selection and `budget_unreachable` soundness -/

/-- Recursive scan from index `i` up to `n` for the first feasible grid point meeting `target`. -/
def scanSufficient {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n) (target : ℝ)
    (i : ℕ) : Option (Fin (n + 1)) :=
  if h : i ≤ n then
    if Classical.propDecidable (m.eval (g.point i) ≤ target) |>.decide then
      some ⟨i, Nat.lt_succ_of_le h⟩
    else
      if i < n then scanSufficient m g target (i + 1) else none
  else
    none
termination_by n + 1 - i

/-- Shortest sufficient feasible window on `Fin (n + 1)`. -/
def shortestSufficient {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n) (target : ℝ) :
    Option (Fin (n + 1)) :=
  scanSufficient m g target 0

private lemma scanSufficient_some {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    (target : ℝ) (i : ℕ) (kStar : Fin (n + 1))
    (hres : scanSufficient m g target i = some kStar) :
    i ≤ kStar.1 ∧
      m.eval (g.point kStar.1) ≤ target ∧
      ∀ k : Fin (n + 1), i ≤ k.1 → m.eval (g.point k.1) ≤ target → kStar.1 ≤ k.1 := by
  unfold scanSufficient at hres
  split_ifs at hres with hle hmet hlt
  · injection hres with heq
    subst heq
    have hm : m.eval (g.point i) ≤ target := of_decide_eq_true hmet
    exact ⟨le_rfl, hm, fun k hik _ => hik⟩
  · have hm : ¬ (m.eval (g.point i) ≤ target) := mt decide_eq_true hmet
    have ih := scanSufficient_some m g target (i + 1) kStar hres
    refine ⟨Nat.le_trans (Nat.le_succ i) ih.1, ih.2.1, fun k hik hkmet => ?_⟩
    by_cases heqi : k.1 = i
    · exfalso
      rw [heqi] at hkmet
      exact hm hkmet
    · exact ih.2.2 k (by omega) hkmet
termination_by n + 1 - i

private lemma scanSufficient_none {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    (target : ℝ) (i : ℕ) (hres : scanSufficient m g target i = none) :
    ∀ k : Fin (n + 1), i ≤ k.1 → target < m.eval (g.point k.1) := by
  unfold scanSufficient at hres
  split_ifs at hres with hle hmet hlt
  · have hm : ¬ (m.eval (g.point i) ≤ target) := mt decide_eq_true hmet
    have ih := scanSufficient_none m g target (i + 1) hres
    intro k hik
    by_cases heqi : k.1 = i
    · rw [heqi]
      exact lt_of_not_ge hm
    · exact ih k (by omega)
  · have hm : ¬ (m.eval (g.point i) ≤ target) := mt decide_eq_true hmet
    intro k hik
    have hkn : k.1 ≤ n := Nat.le_of_lt_succ k.2
    have heqi : k.1 = i := by omega
    rw [heqi]
    exact lt_of_not_ge hm
  · intro k hik
    have hkn : k.1 ≤ n := Nat.le_of_lt_succ k.2
    omega
termination_by n + 1 - i

/-- Exact minimality of `shortestSufficient`: when it returns `some k*`, `k*` meets `target`
    and has minimal index and shortest duration `L_{k*} ≤ L_k` among all sufficient windows. -/
theorem shortestSufficient_minimal {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    (target : ℝ) {kStar : Fin (n + 1)}
    (hres : shortestSufficient m g target = some kStar) :
    m.eval (g.point kStar.1) ≤ target ∧
      ∀ k : Fin (n + 1), m.eval (g.point k.1) ≤ target →
        kStar.1 ≤ k.1 ∧ g.point kStar.1 ≤ g.point k.1 := by
  have h := scanSufficient_some m g target 0 kStar hres
  refine ⟨h.2.1, fun k hk => ?_⟩
  have hidx : kStar.1 ≤ k.1 := h.2.2 k (Nat.zero_le _) hk
  exact ⟨hidx, g.point_mono hidx⟩

/-- Existence and exact minimality of the shortest sufficient window whenever at least one
    feasible grid window satisfies `U(L_k) ≤ target`. -/
theorem shortest_sufficient_exists_and_minimal {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    (target : ℝ) (hex : ∃ k : Fin (n + 1), m.eval (g.point k.1) ≤ target) :
    ∃ kStar : Fin (n + 1),
      shortestSufficient m g target = some kStar ∧
      m.eval (g.point kStar.1) ≤ target ∧
      ∀ k : Fin (n + 1), m.eval (g.point k.1) ≤ target →
        g.point kStar.1 ≤ g.point k.1 := by
  cases hres : shortestSufficient m g target with
  | none =>
      exfalso
      obtain ⟨k, hk⟩ := hex
      have hgt := scanSufficient_none m g target 0 hres k (Nat.zero_le _)
      linarith
  | some kStar =>
      have hmin := shortestSufficient_minimal m g target hres
      exact ⟨kStar, rfl, hmin.1, fun k hk => (hmin.2 k hk).2⟩

/-- Soundness of the `budget_unreachable` / `unresolved` verdict:
    `shortestSufficient` returns `none` if and only if EVERY feasible grid window strictly
    exceeds `target` (equivalently `min_k U(L_k) > target`). -/
theorem budget_unreachable_sound {n : ℕ} (m : WindowErrorModel) (g : WindowGrid n)
    (target : ℝ) :
    shortestSufficient m g target = none ↔
      ∀ k : Fin (n + 1), target < m.eval (g.point k.1) := by
  constructor
  · intro hnone k
    exact scanSufficient_none m g target 0 hnone k (Nat.zero_le _)
  · intro hall
    cases hres : shortestSufficient m g target with
    | none => rfl
    | some kStar =>
        exfalso
        have hle := (shortestSufficient_minimal m g target hres).1
        have hgt := hall kStar
        linarith

end

end CVTL.AdaptiveOED.WindowOptimality
