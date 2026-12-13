import Std

/-! A finite-horizon adaptive experiment at one fixed target regime. The monad
can be a probability law: both policy randomization and conditional sensor
noise are propagated by bind. History contains every action and observation,
newest first. A halt is distinguishable from exhausting the horizon. -/
namespace CVTL.AdaptiveOED.Gauge

structure World (R : Type) where
  q₂ : R
  background : R

variable {R : Type} [Lean.Grind.CommRing R]

def net (w : World R) := w.q₂ - w.background

def shift (w : World R) (c : R) : World R := ⟨w.q₂ + c, w.background + c⟩

theorem shift_net (w : World R) (c : R) : net (shift w c) = net w := by
  unfold net shift
  grind

abbrev History (A Y : Type) := List (A × Y)

inductive Outcome (A Y : Type) where
  | exhausted (history : History A Y)
  | stopped (history : History A Y)

variable {A Y : Type} {M : Type → Type} [Monad M]

/-- At each decision epoch the policy can halt or draw the next action. -/
def run (policy : History A Y → M (Option A))
    (sensor : History A Y → A → M Y) : Nat → History A Y → M (Outcome A Y)
  | 0, h => pure (.exhausted h)
  | n + 1, h => do
    match ← policy h with
    | none => pure (.stopped h)
    | some a =>
      let y ← sensor h a
      run policy sensor n ((a, y) :: h)

/-- The physical hypothesis concerns conditional observation laws at each
possible history/action, including histories selected by the policy. Equality
of uncontrolled marginals alone would not give this result. -/
theorem adaptive_invariance (policy : History A Y → M (Option A))
    (sensor : World R → History A Y → A → M Y)
    (throughNet : ∀ u v, net u = net v → ∀ h a, sensor u h a = sensor v h a)
    (w : World R) (c : R) (n : Nat) (h : History A Y) :
    run policy (sensor (shift w c)) n h = run policy (sensor w) n h := by
  have eq : sensor (shift w c) = sensor w := by
    funext hist act
    exact throughNet _ _ (shift_net w c) hist act
  rw [eq]

variable [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [Lean.Grind.OrderedRing R]

/-- Pathwise bound for any single reported interval covering both gauge
partners. Coverage of each world with some probability is a different claim. -/
theorem covering_width (w : World R) (c lo hi : R)
    (left : lo ≤ w.q₂ ∧ w.q₂ ≤ hi)
    (right : lo ≤ (shift w c).q₂ ∧ (shift w c).q₂ ≤ hi) :
    c ≤ hi - lo ∧ -c ≤ hi - lo := by
  change lo ≤ w.q₂ + c ∧ w.q₂ + c ≤ hi at right
  grind

end CVTL.AdaptiveOED.Gauge
