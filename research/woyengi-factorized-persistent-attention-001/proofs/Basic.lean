import Mathlib

namespace FACPA

/-- A convex mixture of two normalized finite distributions is normalized. -/
theorem convex_mix_normalized
    {n : ℕ} (p q : Fin n → ℝ) (a : ℝ)
    (hp : ∑ i : Fin n, p i = 1)
    (hq : ∑ i : Fin n, q i = 1) :
    (∑ i : Fin n, (a * p i + (1 - a) * q i)) = 1 := by
  calc
    (∑ i : Fin n, (a * p i + (1 - a) * q i))
        = a * (∑ i : Fin n, p i) + (1 - a) * (∑ i : Fin n, q i) := by
          simp [Finset.sum_add_distrib, Finset.mul_sum]
    _ = 1 := by rw [hp, hq]; ring

/-- A convex mixture of nonnegative distributions is pointwise nonnegative. -/
theorem convex_mix_nonnegative
    {n : ℕ} (p q : Fin n → ℝ) (a : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (ha_lo : 0 ≤ a) (ha_hi : a ≤ 1) :
    ∀ i, 0 ≤ a * p i + (1 - a) * q i := by
  intro i
  exact add_nonneg (mul_nonneg ha_lo (hp i))
    (mul_nonneg (sub_nonneg.mpr ha_hi) (hq i))

/-- Convex interpolation preserves a scalar interval. -/
theorem convex_update_interval
    (old target lo hi a : ℝ)
    (hold_lo : lo ≤ old) (hold_hi : old ≤ hi)
    (htarget_lo : lo ≤ target) (htarget_hi : target ≤ hi)
    (ha_lo : 0 ≤ a) (ha_hi : a ≤ 1) :
    lo ≤ (1 - a) * old + a * target ∧
    (1 - a) * old + a * target ≤ hi := by
  constructor
  · have h1 : 0 ≤ (1 - a) * (old - lo) :=
      mul_nonneg (sub_nonneg.mpr ha_hi) (sub_nonneg.mpr hold_lo)
    have h2 : 0 ≤ a * (target - lo) :=
      mul_nonneg ha_lo (sub_nonneg.mpr htarget_lo)
    nlinarith
  · have h1 : 0 ≤ (1 - a) * (hi - old) :=
      mul_nonneg (sub_nonneg.mpr ha_hi) (sub_nonneg.mpr hold_hi)
    have h2 : 0 ≤ a * (hi - target) :=
      mul_nonneg ha_lo (sub_nonneg.mpr htarget_hi)
    nlinarith

/-- Zero write gain is an exact no-op. -/
theorem zero_write_identity (old target : ℝ) :
    (1 - 0) * old + 0 * target = old := by ring

end FACPA
