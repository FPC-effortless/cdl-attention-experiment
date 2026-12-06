import Mathlib

-- Draft: no Lean toolchain was available for checking.
namespace CogGeoFusion

-- Extending a valid real interval cannot reduce its width.
theorem width_delta (lo hi z : ℝ) (h : lo ≤ hi) :
    max hi z - min lo z - (hi - lo) = max (z - hi) 0 + max (lo - z) 0 := by
  by_cases hzlo : z ≤ lo
  · have hzhi : z ≤ hi := le_trans hzlo h
    rw [max_eq_left hzhi, min_eq_right hzlo, max_eq_right (sub_nonpos.mpr hzhi), max_eq_left (sub_nonneg.mpr hzlo)]
    ring
  · have hloz : lo ≤ z := le_of_not_ge hzlo
    by_cases hzhi : z ≤ hi
    · rw [max_eq_left hzhi, min_eq_left hloz, max_eq_right (sub_nonpos.mpr hzhi), max_eq_right (sub_nonpos.mpr hloz)]
      ring
    · have hhiz : hi ≤ z := le_of_not_ge hzhi
      rw [max_eq_right hhiz, min_eq_left hloz, max_eq_left (sub_nonneg.mpr hhiz), max_eq_right (sub_nonpos.mpr hloz)]
      ring

-- Causality at block boundaries: a publication at block b is not visible
-- to readers in the same block. The implementation enforces this scheduling.
def visible (published readBlock : Nat) : Prop := published < readBlock

theorem not_visible_same_block (b : Nat) : ¬ visible b b := by
  exact Nat.lt_irrefl b

end CogGeoFusion
