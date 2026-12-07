import Lean

/-!
Core algebraic checks for affine scans and direct-address overwrite.
All algebraic laws needed for affine composition are explicit fields of `AffineOps`.
No external axioms or Mathlib imports are used.
-/

universe u v ux us

structure AffineOps (A : Type u) (V : Type v) where
  oneA : A
  mulA : A → A → A
  addV : V → V → V
  zeroV : V
  act : A → V → V
  mulA_assoc : ∀ a b c, mulA (mulA a b) c = mulA a (mulA b c)
  oneA_mul : ∀ a, mulA oneA a = a
  mulA_one : ∀ a, mulA a oneA = a
  addV_assoc : ∀ a b c, addV (addV a b) c = addV a (addV b c)
  addV_zero : ∀ a, addV a zeroV = a
  zeroV_add : ∀ a, addV zeroV a = a
  act_add : ∀ a x y, act a (addV x y) = addV (act a x) (act a y)
  act_zero : ∀ a, act a zeroV = zeroV
  act_one : ∀ x, act oneA x = x
  act_mul : ∀ a b x, act (mulA a b) x = act a (act b x)

/-- Left-to-right state evolution, with each item applied to the current state. -/
def runList {X : Type ux} {S : Type us} (step : X → S → S) : S → List X → S
  | s, [] => s
  | s, x :: xs => runList step (step x s) xs

structure AffinePair {A : Type u} {V : Type v} (O : AffineOps A V) where
  lin : A
  off : V

namespace AffinePair

variable {A : Type u} {V : Type v} (O : AffineOps A V)

def compose (later earlier : AffinePair O) : AffinePair O :=
  ⟨O.mulA later.lin earlier.lin,
   O.addV (O.act later.lin earlier.off) later.off⟩

def identity : AffinePair O := ⟨O.oneA, O.zeroV⟩

def apply (p : AffinePair O) (s : V) : V := O.addV (O.act p.lin s) p.off

theorem compose_assoc (x y z : AffinePair O) :
    compose O (compose O x y) z = compose O x (compose O y z) := by
  cases x with | mk xa xb =>
  cases y with | mk ya yb =>
  cases z with | mk za zb =>
  simp only [compose]
  congr 1
  · exact O.mulA_assoc xa ya za
  · simp only [O.act_mul, O.act_add, O.addV_assoc]

theorem compose_identity_left (x : AffinePair O) :
    compose O (identity O) x = x := by
  cases x with | mk a b =>
  simp only [compose, identity, O.oneA_mul, O.act_one, O.addV_zero]

theorem compose_identity_right (x : AffinePair O) :
    compose O x (identity O) = x := by
  cases x with | mk a b =>
  simp only [compose, identity, O.mulA_one, O.act_zero, O.zeroV_add]

theorem compose_apply (later earlier : AffinePair O) (s : V) :
    apply O (compose O later earlier) s = apply O later (apply O earlier s) := by
  cases later with | mk a b =>
  cases earlier with | mk c d =>
  simp only [apply, compose, O.act_mul, O.act_add, O.addV_assoc]

/-- Ordered chunk summary: each later pair is composed on the left. -/
def foldPairs (O : AffineOps A V) : List (AffinePair O) → AffinePair O
  | [] => identity O
  | x :: xs => compose O (foldPairs O xs) x

theorem identity_apply (s : V) : apply O (identity O) s = s := by
  simp [apply, identity, O.act_one, O.addV_zero]

theorem foldPairs_apply (xs : List (AffinePair O)) (s : V) :
    apply O (foldPairs O xs) s =
      runList (X := AffinePair O) (S := V) (fun (p : AffinePair O) (st : V) => apply O p st) s xs := by
  induction xs generalizing s with
  | nil => exact identity_apply O s
  | cons x xs ih =>
      simp only [foldPairs, compose_apply]
      rw [ih]
      rfl

theorem foldPairs_append (xs ys : List (AffinePair O)) :
    foldPairs O (xs ++ ys) = compose O (foldPairs O ys) (foldPairs O xs) := by
  induction xs with
  | nil =>
      simp only [List.nil_append, foldPairs]
      exact (compose_identity_right O (foldPairs O ys)).symm
  | cons x xs ih =>
      simp only [List.cons_append, foldPairs]
      rw [ih]
      exact compose_assoc O (foldPairs O ys) (foldPairs O xs) x

inductive AffineTree (O : AffineOps A V) where
  | leaf : AffinePair O → AffineTree O
  | node : AffineTree O → AffineTree O → AffineTree O

def treeSummary (O : AffineOps A V) : AffineTree O → AffinePair O
  | .leaf p => p
  | .node left right => compose O (treeSummary O right) (treeSummary O left)

def flattenTree (O : AffineOps A V) : AffineTree O → List (AffinePair O)
  | .leaf p => [p]
  | .node left right => flattenTree O left ++ flattenTree O right

theorem treeSummary_eq_foldPairs (tree : AffineTree O) :
    treeSummary O tree = foldPairs O (flattenTree O tree) := by
  induction tree with
  | leaf p =>
      change p = foldPairs O [p]
      simp [foldPairs, compose_identity_left]
  | node left right ihLeft ihRight =>
      change compose O (treeSummary O right) (treeSummary O left) =
        foldPairs O (flattenTree O left ++ flattenTree O right)
      rw [ihLeft, ihRight]
      exact (foldPairs_append O (flattenTree O left) (flattenTree O right)).symm

end AffinePair

theorem runList_append {X : Type ux} {S : Type us} (step : X → S → S) (s : S)
    (xs ys : List X) :
    runList step s (xs ++ ys) = runList step (runList step s xs) ys := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
      simp only [List.cons_append, runList]
      exact ih (step x s)

theorem runList_singleton {X : Type ux} {S : Type us} (step : X → S → S) (s : S) (x : X) :
    runList step s [x] = step x s := rfl

theorem runList_two {X : Type ux} {S : Type us} (step : X → S → S) (s : S) (x y : X) :
    runList step s [x, y] = step y (step x s) := rfl

/-- A direct-address store (finite when K is finite). `write` overwrites exactly one address. -/
def write {K V : Type} [DecidableEq K] (m : K → V) (k : K) (v : V) : K → V :=
  fun q => if q = k then v else m q

theorem read_after_write_same {K V : Type} [DecidableEq K]
    (m : K → V) (k : K) (v : V) : write m k v k = v := by
  simp [write]

theorem read_after_write_other {K V : Type} [DecidableEq K]
    (m : K → V) (k q : K) (v : V) (h : q ≠ k) : write m k v q = m q := by
  simp [write, h]

theorem write_same_address_overwrites {K V : Type} [DecidableEq K]
    (m : K → V) (k : K) (v w : V) : write (write m k v) k w = write m k w := by
  funext q
  by_cases h : q = k
  · subst q
    simp [write]
  · simp [write, h]

theorem write_distinct_commute {K V : Type} [DecidableEq K]
    (m : K → V) (i j : K) (a b : V) (h : i ≠ j) :
    write (write m i a) j b = write (write m j b) i a := by
  funext q
  by_cases hqi : q = i
  · subst q
    simp [write, h]
  · by_cases hqj : q = j
    · subst q
      simp [write, h, Ne.symm h]
    · simp [write, hqi, hqj]

theorem write_preserves_disjoint_reads {K V : Type} [DecidableEq K]
    (m : K → V) (writes reads : K) (v : V) (h : reads ≠ writes) :
    write m writes v reads = m reads := by
  exact read_after_write_other m writes reads v h

/-- Apply a finite sequence of writes in order. -/
def applyWrites {K V : Type} [DecidableEq K] (m : K → V) :
    List (K × V) → K → V
  | [] => m
  | (k, v) :: rest => applyWrites (write m k v) rest

theorem applyWrites_preserves_unwritten_query {K V : Type} [DecidableEq K]
    (m : K → V) (writes : List (K × V)) (q : K)
    (h : ∀ kv, kv ∈ writes → kv.1 ≠ q) : applyWrites m writes q = m q := by
  induction writes generalizing m with
  | nil => rfl
  | cons kv rest ih =>
      have hkv : kv.1 ≠ q := h kv (by simp)
      have hrest : ∀ x, x ∈ rest → x.1 ≠ q := by
        intro x hx
        exact h x (by simp [hx])
      simp only [applyWrites]
      rw [ih (write m kv.1 kv.2) hrest]
      exact read_after_write_other m kv.1 q kv.2 hkv.symm


/-- Concrete affine instance over naturals: (a,b) acts as s ↦ a*s+b. -/
def natAffineOps : AffineOps Nat Nat where
  oneA := 1
  mulA := Nat.mul
  addV := Nat.add
  zeroV := 0
  act := Nat.mul
  mulA_assoc := Nat.mul_assoc
  oneA_mul := Nat.one_mul
  mulA_one := Nat.mul_one
  addV_assoc := Nat.add_assoc
  addV_zero := Nat.add_zero
  zeroV_add := Nat.zero_add
  act_add := Nat.mul_add
  act_zero := Nat.mul_zero
  act_one := Nat.one_mul
  act_mul := Nat.mul_assoc

theorem nat_affine_composition_example :
    AffinePair.apply natAffineOps
      (AffinePair.compose natAffineOps ⟨2, 1⟩ ⟨3, 4⟩) 5 = 39 := by
  rfl

/-- A one-bit state cannot injectively encode three distinct histories. -/
theorem no_injective_three_histories_into_one_bit (f : Fin 3 → Bool) :
    ¬ (∀ ⦃x y : Fin 3⦄, f x = f y → x = y) := by
  intro hinj
  have h01 : (0 : Fin 3) ≠ 1 := by decide
  have h02 : (0 : Fin 3) ≠ 2 := by decide
  have h12 : (1 : Fin 3) ≠ 2 := by decide
  cases h0 : f 0 <;> cases h1 : f 1 <;> cases h2 : f 2 <;>
    first
    | exact h01 (hinj (h0.trans h1.symm))
    | exact h02 (hinj (h0.trans h2.symm))
    | exact h12 (hinj (h1.trans h2.symm))

/-- Exact rational values on the fixed denominator 64 grid. All operations
below preserve this grid for the selected weights and values. -/
abbrev QVal := Nat
abbrev QVec := QVal × QVal

def q (n d : Nat) : QVal := n * 64 / d
def qAdd (x y : QVal) : QVal := x + y
def qMul (x y : QVal) : QVal := x * y / 64
def qCompl (x : QVal) : QVal := 64 - x
def qAddVec (x y : QVec) : QVec := (qAdd x.1 y.1, qAdd x.2 y.2)
def qScale (x : QVal) (v : QVec) : QVec := (qMul x v.1, qMul x v.2)
def slotUpdate (w : QVal) (p v : QVec) : QVec :=
  qAddVec (qScale (qCompl w) p) (qScale w v)
def confUpdate (w c : QVal) : QVal := qAdd (qMul (qCompl w) c) w

def w1 : QVal := q 1 2
def w2 : QVal := q 1 4
def vA1 : QVec := (q 1 2, q 0 1)
def vA2 : QVec := (q 0 1, q 3 4)
def vB1 : QVec := (q 0 1, q 1 2)
def vB2 : QVec := (q 3 4, q 0 1)
def zeroVec : QVec := (q 0 1, q 0 1)
def pA : QVec := slotUpdate w2 (slotUpdate w1 zeroVec vA1) vA2
def pB : QVec := slotUpdate w2 (slotUpdate w1 zeroVec vB1) vB2
def c2 : QVal := confUpdate w2 (confUpdate w1 (q 0 1))
def stateA : QVec × QVal := (pA, c2)
def stateB : QVec × QVal := (pB, c2)

theorem scaled_AB_state_collision : stateA = stateB := by decide

theorem scaled_AB_slot_value : pA = (q 3 16, q 3 16) := by decide

theorem scaled_AB_confidence : c2 = q 5 8 := by decide

theorem scaled_latest_values_differ : vA2 ≠ vB2 := by decide

theorem decoder_cannot_recover_both_latest_values (decode : QVec × QVal → QVec) :
    ¬ (decode stateA = vA2 ∧ decode stateB = vB2) := by
  intro h
  have hs : decode stateA = decode stateB := congrArg decode scaled_AB_state_collision
  exact scaled_latest_values_differ
    (h.1.symm.trans (hs.trans h.2))

#print axioms AffinePair.compose_assoc
#print axioms AffinePair.compose_identity_left
#print axioms AffinePair.compose_identity_right
#print axioms AffinePair.compose_apply
#print axioms AffinePair.identity_apply
#print axioms AffinePair.foldPairs_apply
#print axioms AffinePair.foldPairs_append
#print axioms AffinePair.treeSummary_eq_foldPairs
#print axioms runList_append
#print axioms runList_singleton
#print axioms runList_two
#print axioms read_after_write_same
#print axioms read_after_write_other
#print axioms write_same_address_overwrites
#print axioms write_distinct_commute
#print axioms write_preserves_disjoint_reads
#print axioms applyWrites_preserves_unwritten_query
#print axioms natAffineOps

#print axioms nat_affine_composition_example
#print axioms no_injective_three_histories_into_one_bit
#print axioms scaled_AB_state_collision
#print axioms scaled_AB_slot_value
#print axioms scaled_AB_confidence
#print axioms scaled_latest_values_differ
#print axioms decoder_cannot_recover_both_latest_values
