import ContactTube

namespace CVTL.Identifiability.IntervalEuler
open Set CVTL.Identifiability.ContactTube

/-- Single validated Euler step from an unknown starting point in a known box.
The local derivative enclosure applies on that box plus a coordinate padding.
Strict room controls the full continuous step before the endpoint is advanced. -/
theorem step {ι : Type*} [Finite ι] (u d : ι → ℝ → ℝ)
    (lo hi dl du vmax pad : ι → ℝ) {h : ℝ} (hh : 0 < h)
    (initial : ∀ i, u i 0 ∈ Icc (lo i) (hi i))
    (cont : ∀ i, ContinuousOn (u i) (Icc 0 h))
    (der : ∀ i t, t ∈ Ioo 0 h → HasDerivAt (u i) (d i t) t)
    (bounds : ∀ t ∈ Ioo 0 h, (∀ i, u i t ∈ Icc (lo i-pad i) (hi i+pad i)) →
      ∀ i, d i t ∈ Icc (dl i) (du i))
    (norm : ∀ i x, x ∈ Icc (dl i) (du i) → |x| ≤ vmax i)
    (nonneg : ∀ i, 0 ≤ vmax i) (room : ∀ i, vmax i*h < pad i) :
    ∀ i, u i h ∈ Icc (lo i+h*dl i) (hi i+h*du i) := by
  let v i t := u i t-u i 0
  have box t (incr : ∀ i, |v i t| ≤ pad i) :
      ∀ i, u i t ∈ Icc (lo i-pad i) (hi i+pad i) := by
    intro i
    have e := abs_le.mp (incr i)
    dsimp [v] at e
    exact ⟨by linarith only [e.1,(initial i).1], by linarith only [e.2,(initial i).2]⟩
  have stay := first_exit v d pad vmax (fun i => sub_self _)
    (fun i => (cont i).sub continuousOn_const)
    (fun i t ht => (der i t ht).sub_const _) nonneg room
    (fun t ht incr i => norm i _ (bounds t ht (box t incr) i))
  intro i
  obtain ⟨s,hs,eq⟩ := exists_hasDerivAt_eq_slope (u i) (d i) hh (cont i) (der i)
  have interval := bounds s hs (box s (fun j => (stay s ⟨hs.1.le,hs.2.le⟩ j).le)) i
  rw [eq,sub_zero] at interval
  exact ⟨by linarith only [(le_div_iff₀ hh).mp interval.1,(initial i).1],
         by linarith only [(div_le_iff₀ hh).mp interval.2,(initial i).2]⟩
end CVTL.Identifiability.IntervalEuler
