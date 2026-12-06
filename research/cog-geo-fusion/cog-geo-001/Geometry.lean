import Mathlib

/- Candidate formalization; not checked in this environment. -/
namespace CogGeo

def width (lo hi : ℝ) : ℝ := hi - lo

def marginal (lo hi z : ℝ) : ℝ := max 0 (z-hi) + max 0 (lo-z)

theorem width_update (lo hi z : ℝ) :
    width (min lo z) (max hi z) - width lo hi = marginal lo hi z := by
  unfold width marginal
  rcases le_total z hi with h | h
  · rw [max_eq_left h, max_eq_left (sub_nonpos.mpr h)]
    rcases le_total lo z with h' | h'
    · rw [min_eq_left h', max_eq_left (sub_nonpos.mpr h')]
      ring
    · rw [min_eq_right h', max_eq_right (sub_nonneg.mpr h')]
      ring
  · rw [max_eq_right h, max_eq_right (sub_nonneg.mpr h)]
    rcases le_total lo z with h' | h'
    · rw [min_eq_left h', max_eq_left (sub_nonpos.mpr h')]
      ring
    · rw [min_eq_right h', max_eq_right (sub_nonneg.mpr h')]
      ring

theorem marginal_nonneg (lo hi z : ℝ) : 0 ≤ marginal lo hi z := by
  unfold marginal
  exact add_nonneg (le_max_left 0 (z-hi)) (le_max_left 0 (lo-z))

theorem interior_zero (lo hi z : ℝ) (h₁ : lo ≤ z) (h₂ : z ≤ hi) :
    marginal lo hi z = 0 := by
  unfold marginal
  rw [max_eq_left (sub_nonpos.mpr h₂), max_eq_left (sub_nonpos.mpr h₁)]
  ring

end CogGeo
