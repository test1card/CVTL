import ColdSpline
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
Exact real arithmetic for the contact-flux RHS in sciml/model.py:546–559,
blob 0675b2b51106c40609d8e3711d2b8941dece69f9. The log-temperature argument
in sciml/physics.py:228–229 is log(max(t,1)); extension knots are 2 and 330 K.
The hypotheses concern the actual decoded contact temperature and the processed
stage-2 boundary temperature at this RHS evaluation. An experiment-wide use
requires these bounds along the trajectory. Nothing here checks solver stages.
-/
namespace CVTL.ColdSpline
noncomputable section

def clippedEdge (t₂ tc edge : ℝ) : ℝ :=
  min (max edge (min t₂ tc)) (max t₂ tc)

def panelTemperature (t₂ tc : ℝ) (edges : ℝ × ℝ) (z : ℝ) : ℝ :=
  let a := clippedEdge t₂ tc edges.1
  let b := clippedEdge t₂ tc edges.2
  a + (b - a) * z

def logTemperature (t : ℝ) : ℝ := Real.log (max t 1)

def panelQuery (t₂ tc : ℝ) (edges node : ℝ × ℝ) : ℝ × ℝ :=
  let sign : ℝ := if t₂ ≤ tc then 1 else -1
  let width := clippedEdge t₂ tc edges.2 - clippedEdge t₂ tc edges.1
  (sign * width * node.2, logTemperature (panelTemperature t₂ tc edges node.1))

/-- Every consecutive pair of edges, every quadrature node, and both signed
    tails. node.1 is the GL fraction and node.2 its weight. -/
def contactQueries (t₂ tc : ℝ) (edges : List ℝ) (nodes : List (ℝ × ℝ)) : List (ℝ × ℝ) :=
  (edges.zip edges.tail).flatMap (fun panel => nodes.map (panelQuery t₂ tc panel)) ++
    [(min tc 2 - min t₂ 2, logTemperature 2), (max tc 330 - max t₂ 330, logTemperature 330)]

private theorem clippedRange (t₂ tc edge : ℝ) :
    min t₂ tc ≤ clippedEdge t₂ tc edge ∧ clippedEdge t₂ tc edge ≤ max t₂ tc := by
  exact ⟨le_min (le_max_right ..) ((min_le_left ..).trans (le_max_left ..)), min_le_right ..⟩

/-- No edge-ordering hypothesis is needed, and collapsed panels are included. -/
theorem panelRange (t₂ tc : ℝ) (edges : ℝ × ℝ) {z : ℝ} (hz : z ∈ Set.Icc 0 1) :
    min t₂ tc ≤ panelTemperature t₂ tc edges z ∧ panelTemperature t₂ tc edges z ≤ max t₂ tc := by
  obtain ⟨la, au⟩ := clippedRange t₂ tc edges.1
  obtain ⟨lb, bu⟩ := clippedRange t₂ tc edges.2
  unfold panelTemperature
  constructor
  · nlinarith only [mul_nonneg (sub_nonneg.mpr la) (sub_nonneg.mpr hz.2),
      mul_nonneg (sub_nonneg.mpr lb) hz.1]
  · nlinarith only [mul_nonneg (sub_nonneg.mpr au) (sub_nonneg.mpr hz.2),
      mul_nonneg (sub_nonneg.mpr bu) hz.1]

theorem coldPanelLog {t₂ tc : ℝ} (h₂ : t₂ ∈ Set.Ioc 0 15) (hc : tc ∈ Set.Ioc 0 15)
    (edges : ℝ × ℝ) {z : ℝ} (hz : z ∈ Set.Icc 0 1) :
    0 < panelTemperature t₂ tc edges z ∧
    logTemperature (panelTemperature t₂ tc edges z) ≤ Real.log 15 := by
  obtain ⟨lo, hi⟩ := panelRange t₂ tc edges hz
  have pos := lt_of_lt_of_le (lt_min h₂.1 hc.1) lo
  exact ⟨pos, Real.log_le_log (lt_of_lt_of_le pos (le_max_left ..))
    (max_le (hi.trans (max_le h₂.2 hc.2)) (by norm_num))⟩

theorem coldContactSupport {t₂ tc : ℝ} (h₂ : t₂ ∈ Set.Ioc 0 15) (hc : tc ∈ Set.Ioc 0 15)
    (edges : List ℝ) (nodes : List (ℝ × ℝ)) (gl : ∀ n ∈ nodes, n.1 ∈ Set.Icc 0 1) :
    ∀ p ∈ contactQueries t₂ tc edges nodes, p.1 = 0 ∨ p.2 ≤ Real.log 15 := by
  intro p hp
  rcases List.mem_append.mp hp with panel | tail
  · obtain ⟨edges', _, within⟩ := List.mem_flatMap.mp panel
    obtain ⟨n, hn, rfl⟩ := List.mem_map.mp within
    exact Or.inr (coldPanelLog h₂ hc edges' (gl n hn)).2
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at tail
    rcases tail with rfl | rfl
    · right
      apply Real.log_le_log <;> norm_num
    · left
      have htc : tc ≤ 330 := hc.2.trans (by norm_num)
      have ht₂ : t₂ ≤ 330 := h₂.2.trans (by norm_num)
      simp [max_eq_right htc, max_eq_right ht₂]

theorem coldCompositeFlux (base : ℝ → ℝ) {t₂ tc : ℝ} (h₂ : t₂ ∈ Set.Ioc 0 15)
    (hc : tc ∈ Set.Ioc 0 15) (edges : List ℝ) (nodes : List (ℝ × ℝ))
    (gl : ∀ n ∈ nodes, n.1 ∈ Set.Icc 0 1) (h w amplitude : ℝ) :
    flux (fun x => base x + amplitude * displacement (Real.log 15) h w x)
      (contactQueries t₂ tc edges nodes) = flux base (contactQueries t₂ tc edges nodes) :=
  fluxInvariant base (Real.log 15) h w amplitude _ (coldContactSupport h₂ hc edges nodes gl)

end
end CVTL.ColdSpline
