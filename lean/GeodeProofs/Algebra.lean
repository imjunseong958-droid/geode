/-!
# GeodeProofs.Algebra

Self-contained ordered-field and finite-dimensional linear-algebra foundation for GEODE 0006
formal verification. Uses only Lean 4 core (`Init` + `Lean.Grind.Field` / `OrderedRing`) with
zero external dependencies and zero custom axioms; `Rat` provides a concrete non-vacuity witness.
-/

namespace GeodeProofs

open Lean.Grind

/-- Bundle of Lean 4 core ordered-field constraints (instantiated by `Rat` and modeling `ℝ`). -/
abbrev IsOrderedField (K : Type) [Field K] [LE K] [LT K]
    [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K] : Prop := True

section Scalars

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

theorem sq_nonneg (x : K) : (0 : K) ≤ x * x := by
  cases Std.IsLinearOrder.le_total (0 : K) x with
  | inl h => exact OrderedRing.mul_nonneg h h
  | inr h =>
    have hneg : (0 : K) ≤ -x := by grind
    have hmul : (0 : K) ≤ (-x) * (-x) := OrderedRing.mul_nonneg hneg hneg
    grind

omit [Std.LawfulOrderLT K] in
theorem mul_pos_of_pos {a b : K} (ha : (0 : K) < a) (hb : (0 : K) < b) : (0 : K) < a * b :=
  OrderedRing.mul_pos ha hb

theorem sq_pos_of_ne_zero {x : K} (hx : x ≠ 0) : (0 : K) < x * x := by
  cases Std.IsLinearOrder.le_total (0 : K) x with
  | inl h =>
    have hpos : (0 : K) < x := by grind
    exact OrderedRing.mul_pos hpos hpos
  | inr h =>
    have hneg : (0 : K) < -x := by grind
    have hmul : (0 : K) < (-x) * (-x) := OrderedRing.mul_pos hneg hneg
    grind

theorem sq_eq_zero_iff {x : K} : x * x = 0 ↔ x = 0 := by
  constructor
  · intro h
    by_cases hx : x = 0
    · exact hx
    · have hpos := sq_pos_of_ne_zero hx
      grind
  · intro h
    subst h
    grind

omit [Std.LawfulOrderLT K] in
theorem zero_lt_one_of_ordered : (0 : K) < 1 :=
  OrderedRing.zero_lt_one

theorem two_pos : (0 : K) < (2 : K) := by
  have h1 : (0 : K) < 1 := OrderedRing.zero_lt_one
  grind

theorem two_ne_zero : (2 : K) ≠ 0 := by
  have h2 : (0 : K) < (2 : K) := two_pos
  grind

theorem half_pos : (0 : K) < (1 : K) / 2 := by
  have h2 : (0 : K) < (2 : K) := two_pos
  have hne : (2 : K) ≠ 0 := two_ne_zero
  cases Std.IsLinearOrder.le_total (0 : K) ((1 : K) / 2) with
  | inl h =>
    by_cases hz : (1 : K) / 2 = 0
    · have : (1 : K) = 0 := by grind
      have h1 : (0 : K) < 1 := OrderedRing.zero_lt_one
      grind
    · grind
  | inr h =>
    have hneg : (0 : K) ≤ -((1 : K) / 2) := by grind
    have hmul : (0 : K) ≤ (2 : K) * (-((1 : K) / 2)) :=
      OrderedRing.mul_nonneg (by grind) hneg
    have h1 : (0 : K) < 1 := OrderedRing.zero_lt_one
    grind

theorem eq_zero_of_eq_neg {a : K} (h : a = -a) : a = 0 := by
  have h2 : (2 : K) ≠ 0 := two_ne_zero
  have hsum : (2 : K) * a = 0 := by grind
  have hmul : ((1 : K) / 2) * ((2 : K) * a) = ((1 : K) / 2) * 0 := by rw [hsum]
  grind

theorem add_nonneg_eq_zero_left {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a + b = 0) : a = 0 := by
  grind

theorem add_nonneg_eq_zero_right {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a + b = 0) : b = 0 := by
  grind

theorem mul_left_cancel_zero {a b : K} (ha : a ≠ 0) (hab : a * b = 0) : b = 0 := by
  have h : ((1 : K) / a) * (a * b) = ((1 : K) / a) * 0 := by rw [hab]
  grind

theorem add_pos_of_pos_of_nonneg {a b : K} (ha : (0 : K) < a) (hb : (0 : K) ≤ b) : (0 : K) < a + b := by
  grind

theorem add_pos_of_nonneg_of_pos {a b : K} (ha : (0 : K) ≤ a) (hb : (0 : K) < b) : (0 : K) < a + b := by
  grind

end Scalars

section FiniteSumsField

variable {K : Type} [Field K]

/-- Finite sum `∑_{i : Fin n} f i` defined by structural recursion on `n`. -/
def finSum : {n : Nat} → (Fin n → K) → K
  | 0, _ => 0
  | _ + 1, f => finSum (fun i => f i.castSucc) + f (Fin.last _)

theorem finSum_zero (n : Nat) : finSum (fun (_ : Fin n) => (0 : K)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum, ih]
    grind

theorem finSum_congr {n : Nat} {f g : Fin n → K} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem finSum_add {n : Nat} (f g : Fin n → K) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih =>
    simp only [finSum, ih]
    grind

theorem finSum_neg {n : Nat} (f : Fin n → K) :
    finSum (fun i => -f i) = -finSum f := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih =>
    simp only [finSum, ih]
    grind

theorem finSum_sub {n : Nat} (f g : Fin n → K) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih =>
    simp only [finSum, ih]
    grind

theorem finSum_smul_left {n : Nat} (c : K) (f : Fin n → K) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih =>
    simp only [finSum, ih]
    grind

theorem finSum_smul_right {n : Nat} (f : Fin n → K) (c : K) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih =>
    simp only [finSum, ih]
    grind

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → K) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    symm
    exact finSum_zero n
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← finSum_add]

theorem finSum_ite_eq {n : Nat} (i : Fin n) (f : Fin n → K) :
    finSum (fun j => if i = j then f j else 0) = f i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    simp only [finSum]
    refine Fin.lastCases ?_ ?_ i
    · have h0 : finSum (fun j : Fin n => if Fin.last n = j.castSucc then f j.castSucc else 0) = 0 := by
        refine Eq.trans (finSum_congr (fun j => ?_)) (finSum_zero n)
        have hne : Fin.last n ≠ j.castSucc := by
          intro heq
          have hval := congrArg Fin.val heq
          simp only [Fin.val_last, Fin.val_castSucc] at hval
          omega
        simp [hne]
      rw [h0]
      simp only [↓reduceIte]
      grind
    · intro k
      have hne : k.castSucc ≠ Fin.last n := by
        intro heq
        have hval := congrArg Fin.val heq
        simp only [Fin.val_last, Fin.val_castSucc] at hval
        omega
      have hsub : finSum (fun j : Fin n => if k.castSucc = j.castSucc then f j.castSucc else 0) =
          f k.castSucc := by
        refine Eq.trans (finSum_congr (fun j => ?_)) (ih k (fun j => f j.castSucc))
        by_cases h : k = j
        · subst h; simp
        · have h2 : k.castSucc ≠ j.castSucc := fun hc => h (Fin.castSucc_inj.mp hc)
          simp [h, h2]
      rw [hsub]
      simp only [hne, ↓reduceIte]
      grind

end FiniteSumsField

section FiniteSumsOrdered

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

theorem finSum_nonneg {n : Nat} {f : Fin n → K} (hf : ∀ i, (0 : K) ≤ f i) :
    (0 : K) ≤ finSum f := by
  induction n with
  | zero =>
    simp only [finSum]
    exact Std.IsPreorder.le_refl 0
  | succ n ih =>
    simp only [finSum]
    have h1 := ih (fun i => hf i.castSucc)
    have h2 := hf (Fin.last n)
    grind

theorem finSum_le_finSum {n : Nat} {f g : Fin n → K} (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  have hdiff : (0 : K) ≤ finSum (fun i => g i - f i) :=
    finSum_nonneg (fun i => by have := h i; grind)
  rw [finSum_sub] at hdiff
  grind

theorem finSum_eq_zero_iff_of_nonneg {n : Nat} {f : Fin n → K} (hf : ∀ i, (0 : K) ≤ f i) :
    finSum f = 0 ↔ ∀ i, f i = 0 := by
  constructor
  · induction n with
    | zero => intro _ i; exact Fin.elim0 i
    | succ n ih =>
      intro hsum i
      simp only [finSum] at hsum
      have h1 : (0 : K) ≤ finSum (fun j => f j.castSucc) := finSum_nonneg (fun j => hf j.castSucc)
      have h2 : (0 : K) ≤ f (Fin.last n) := hf (Fin.last n)
      have h1z : finSum (fun j => f j.castSucc) = 0 := add_nonneg_eq_zero_left h1 h2 hsum
      have h2z : f (Fin.last n) = 0 := add_nonneg_eq_zero_right h1 h2 hsum
      refine Fin.lastCases ?_ ?_ i
      · exact h2z
      · intro j
        exact ih (fun k => hf k.castSucc) h1z j
  · intro h
    rw [finSum_congr h, finSum_zero]

end FiniteSumsOrdered

section LinearAlgebraField

variable {K : Type} [Field K]

abbrev Vec (K : Type) (n : Nat) := Fin n → K
abbrev Mat (K : Type) (m n : Nat) := Fin m → Fin n → K

def vZero {n : Nat} : Vec K n := fun _ => 0
def vAdd {n : Nat} (x y : Vec K n) : Vec K n := fun i => x i + y i
def vSub {n : Nat} (x y : Vec K n) : Vec K n := fun i => x i - y i
def vNeg {n : Nat} (x : Vec K n) : Vec K n := fun i => -x i
def vSmul {n : Nat} (c : K) (x : Vec K n) : Vec K n := fun i => c * x i

def dot {n : Nat} (x y : Vec K n) : K := finSum (fun i => x i * y i)
def normSq {n : Nat} (x : Vec K n) : K := dot x x

def matVec {m n : Nat} (A : Mat K m n) (x : Vec K n) : Vec K m :=
  fun i => finSum (fun j => A i j * x j)

def transpose {m n : Nat} (A : Mat K m n) : Mat K n m :=
  fun i j => A j i

omit [Field K] in
theorem transpose_transpose {m n : Nat} (A : Mat K m n) : transpose (transpose A) = A := by
  funext i j
  rfl

def matMul {m k n : Nat} (A : Mat K m k) (B : Mat K k n) : Mat K m n :=
  fun i j => finSum (fun r => A i r * B r j)

def matAdd {m n : Nat} (A B : Mat K m n) : Mat K m n := fun i j => A i j + B i j
def matSub {m n : Nat} (A B : Mat K m n) : Mat K m n := fun i j => A i j - B i j
def matSmul {m n : Nat} (c : K) (A : Mat K m n) : Mat K m n := fun i j => c * A i j
def matId {n : Nat} : Mat K n n := fun i j => if i = j then 1 else 0

def quadForm {n : Nat} (A : Mat K n n) (x : Vec K n) : K := dot x (matVec A x)

def IsSym {n : Nat} (A : Mat K n n) : Prop := ∀ i j, A i j = A j i
def IsSkew {n : Nat} (A : Mat K n n) : Prop := ∀ i j, A i j = -A j i

def IsInverse {n : Nat} (A Ainv : Mat K n n) : Prop :=
  (∀ x : Vec K n, matVec A (matVec Ainv x) = x) ∧
  (∀ x : Vec K n, matVec Ainv (matVec A x) = x)

theorem dot_comm {n : Nat} (x y : Vec K n) : dot x y = dot y x := by
  unfold dot
  exact finSum_congr (fun i => by grind)

theorem dot_add_left {n : Nat} (x y z : Vec K n) : dot (vAdd x y) z = dot x z + dot y z := by
  unfold dot vAdd
  rw [← finSum_add]
  exact finSum_congr (fun i => by grind)

theorem dot_add_right {n : Nat} (x y z : Vec K n) : dot x (vAdd y z) = dot x y + dot x z := by
  rw [dot_comm, dot_add_left, dot_comm y x, dot_comm z x]

theorem dot_sub_left {n : Nat} (x y z : Vec K n) : dot (vSub x y) z = dot x z - dot y z := by
  unfold dot vSub
  rw [← finSum_sub]
  exact finSum_congr (fun i => by grind)

theorem dot_sub_right {n : Nat} (x y z : Vec K n) : dot x (vSub y z) = dot x y - dot x z := by
  rw [dot_comm, dot_sub_left, dot_comm y x, dot_comm z x]

theorem dot_neg_left {n : Nat} (x y : Vec K n) : dot (vNeg x) y = -dot x y := by
  unfold dot vNeg
  rw [← finSum_neg]
  exact finSum_congr (fun i => by grind)

theorem dot_neg_right {n : Nat} (x y : Vec K n) : dot x (vNeg y) = -dot x y := by
  rw [dot_comm, dot_neg_left, dot_comm]

theorem dot_smul_left {n : Nat} (c : K) (x y : Vec K n) : dot (vSmul c x) y = c * dot x y := by
  unfold dot vSmul
  rw [← finSum_smul_left]
  exact finSum_congr (fun i => by grind)

theorem dot_smul_right {n : Nat} (c : K) (x y : Vec K n) : dot x (vSmul c y) = c * dot x y := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem dot_zero_left {n : Nat} (y : Vec K n) : dot vZero y = 0 := by
  unfold dot vZero
  exact Eq.trans (finSum_congr (fun i => by grind)) (finSum_zero n)

theorem dot_zero_right {n : Nat} (x : Vec K n) : dot x vZero = 0 := by
  rw [dot_comm, dot_zero_left]

theorem dot_matVec_transpose {m n : Nat} (A : Mat K m n) (x : Vec K m) (y : Vec K n) :
    dot x (matVec A y) = dot (matVec (transpose A) x) y := by
  unfold dot matVec transpose
  calc
    finSum (fun i => x i * finSum (fun j => A i j * y j))
      = finSum (fun i => finSum (fun j => x i * (A i j * y j))) :=
        finSum_congr (fun i => (finSum_smul_left (x i) _).symm)
    _ = finSum (fun j => finSum (fun i => x i * (A i j * y j))) := finSum_comm _
    _ = finSum (fun j => finSum (fun i => (A i j * x i) * y j)) :=
        finSum_congr (fun j => finSum_congr (fun i => by grind))
    _ = finSum (fun j => finSum (fun i => A i j * x i) * y j) :=
        finSum_congr (fun j => finSum_smul_right _ (y j))

theorem dot_matVec_sym {n : Nat} {A : Mat K n n} (hSym : IsSym A) (x y : Vec K n) :
    dot x (matVec A y) = dot (matVec A x) y := by
  rw [dot_matVec_transpose]
  have htr : transpose A = A := by
    funext i j
    exact (hSym j i)
  rw [htr]

theorem matVec_add {m n : Nat} (A : Mat K m n) (x y : Vec K n) :
    matVec A (vAdd x y) = vAdd (matVec A x) (matVec A y) := by
  funext i
  unfold matVec vAdd
  rw [← finSum_add]
  exact finSum_congr (fun j => by grind)

theorem matVec_sub {m n : Nat} (A : Mat K m n) (x y : Vec K n) :
    matVec A (vSub x y) = vSub (matVec A x) (matVec A y) := by
  funext i
  unfold matVec vSub
  rw [← finSum_sub]
  exact finSum_congr (fun j => by grind)

theorem matVec_neg {m n : Nat} (A : Mat K m n) (x : Vec K n) :
    matVec A (vNeg x) = vNeg (matVec A x) := by
  funext i
  unfold matVec vNeg
  rw [← finSum_neg]
  exact finSum_congr (fun j => by grind)

theorem matVec_smul {m n : Nat} (A : Mat K m n) (c : K) (x : Vec K n) :
    matVec A (vSmul c x) = vSmul c (matVec A x) := by
  funext i
  unfold matVec vSmul
  rw [← finSum_smul_left]
  exact finSum_congr (fun j => by grind)

theorem matVec_zero {m n : Nat} (A : Mat K m n) :
    matVec A vZero = vZero := by
  funext i
  unfold matVec vZero
  exact Eq.trans (finSum_congr (fun j => by grind)) (finSum_zero n)

theorem matVec_matAdd {m n : Nat} (A B : Mat K m n) (x : Vec K n) :
    matVec (matAdd A B) x = vAdd (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matAdd vAdd
  rw [← finSum_add]
  exact finSum_congr (fun j => by grind)

theorem matVec_matSub {m n : Nat} (A B : Mat K m n) (x : Vec K n) :
    matVec (matSub A B) x = vSub (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matSub vSub
  rw [← finSum_sub]
  exact finSum_congr (fun j => by grind)

theorem matVec_matSmul {m n : Nat} (c : K) (A : Mat K m n) (x : Vec K n) :
    matVec (matSmul c A) x = vSmul c (matVec A x) := by
  funext i
  unfold matVec matSmul vSmul
  rw [← finSum_smul_left]
  exact finSum_congr (fun j => by grind)

theorem matVec_matMul {m k n : Nat} (A : Mat K m k) (B : Mat K k n) (x : Vec K n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  unfold matVec matMul
  calc
    finSum (fun j => finSum (fun r => A i r * B r j) * x j)
      = finSum (fun j => finSum (fun r => (A i r * B r j) * x j)) :=
        finSum_congr (fun j => (finSum_smul_right _ (x j)).symm)
    _ = finSum (fun r => finSum (fun j => (A i r * B r j) * x j)) := finSum_comm _
    _ = finSum (fun r => finSum (fun j => A i r * (B r j * x j))) :=
        finSum_congr (fun r => finSum_congr (fun j => by grind))
    _ = finSum (fun r => A i r * finSum (fun j => B r j * x j)) :=
        finSum_congr (fun r => finSum_smul_left (A i r) _)

theorem matVec_id {n : Nat} (x : Vec K n) : matVec matId x = x := by
  funext i
  unfold matVec matId
  have h : finSum (fun j => (if i = j then (1 : K) else 0) * x j) =
           finSum (fun j => if i = j then x j else 0) := by
    refine finSum_congr (fun j => ?_)
    split <;> grind
  rw [h, finSum_ite_eq]

/-- Standard basis vector `e_r` (`1` at coordinate `r`, `0` elsewhere). -/
def stdBasis {n : Nat} (r : Fin n) : Vec K n :=
  fun k => if r = k then 1 else 0

/-- Matrix entry extraction via standard basis vectors: `<e_r, M e_c> = M r c`. -/
theorem dot_stdBasis_matVec {n : Nat} (M : Mat K n n) (r c : Fin n) :
    dot (stdBasis r) (matVec M (stdBasis c)) = M r c := by
  unfold dot matVec stdBasis
  have hinner : ∀ a : Fin n,
      finSum (fun b => M a b * (if c = b then (1 : K) else 0)) = M a c := by
    intro a
    refine Eq.trans (finSum_congr (fun b => ?_)) (finSum_ite_eq c (fun b => M a b))
    split <;> grind
  refine Eq.trans (finSum_congr (fun a => ?_)) (finSum_ite_eq r (fun a => M a c))
  rw [hinner a]
  split <;> grind

theorem isSkew_sub_transpose {n : Nat} (A : Mat K n n) : IsSkew (matSub A (transpose A)) := by
  intro i j
  unfold matSub transpose
  grind

theorem isSym_gram {m n : Nat} (L : Mat K m n) : IsSym (matMul L (transpose L)) := by
  intro i j
  unfold matMul transpose
  exact finSum_congr (fun r => by grind)

theorem quadForm_gram {m n : Nat} (L : Mat K m n) (x : Vec K m) :
    quadForm (matMul L (transpose L)) x = normSq (matVec (transpose L) x) := by
  unfold quadForm normSq
  rw [matVec_matMul, dot_matVec_transpose]

theorem isSym_inv {n : Nat} {A Ainv : Mat K n n} (hSym : IsSym A) (hInv : IsInverse A Ainv) :
    IsSym Ainv := by
  intro i j
  rw [← dot_stdBasis_matVec Ainv i j, ← dot_stdBasis_matVec Ainv j i]
  have h1 : dot (stdBasis i) (matVec Ainv (stdBasis j)) =
      dot (matVec A (matVec Ainv (stdBasis i))) (matVec Ainv (stdBasis j)) := by
    rw [hInv.1 (stdBasis i)]
  rw [h1, ← dot_matVec_sym hSym, hInv.1 (stdBasis j), dot_comm]

end LinearAlgebraField

section LinearAlgebraOrdered

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

def IsPSD {n : Nat} (A : Mat K n n) : Prop := ∀ x : Vec K n, (0 : K) ≤ quadForm A x
def IsSPD {n : Nat} (A : Mat K n n) : Prop :=
  IsSym A ∧ ∀ x : Vec K n, x ≠ vZero → (0 : K) < quadForm A x

theorem normSq_nonneg {n : Nat} (x : Vec K n) : (0 : K) ≤ normSq x :=
  finSum_nonneg (fun i => sq_nonneg (x i))

theorem normSq_eq_zero_iff {n : Nat} (x : Vec K n) : normSq x = 0 ↔ x = vZero := by
  unfold normSq dot vZero
  rw [finSum_eq_zero_iff_of_nonneg (fun i => sq_nonneg (x i))]
  constructor
  · intro h
    funext i
    exact (sq_eq_zero_iff.mp (h i))
  · intro h i
    rw [h]
    grind

theorem normSq_pos_of_ne_zero {n : Nat} {x : Vec K n} (hx : x ≠ vZero) : (0 : K) < normSq x := by
  have hge := normSq_nonneg x
  have hne : normSq x ≠ 0 := by
    intro hz
    exact hx ((normSq_eq_zero_iff x).mp hz)
  grind

theorem isPSD_of_isSPD {n : Nat} {A : Mat K n n} (h : IsSPD A) : IsPSD A := by
  intro x
  by_cases hx : x = vZero
  · subst hx
    unfold quadForm
    rw [matVec_zero, dot_zero_left]
    exact Std.IsPreorder.le_refl 0
  · have hpos := h.2 x hx
    grind

theorem quadForm_eq_zero_of_isSPD {n : Nat} {A : Mat K n n} (h : IsSPD A) {x : Vec K n}
    (hz : quadForm A x = 0) : x = vZero := by
  by_cases hx : x = vZero
  · exact hx
  · have hpos := h.2 x hx
    grind

theorem quadForm_skew_eq_zero {n : Nat} {J : Mat K n n} (hSkew : IsSkew J) (x : Vec K n) :
    quadForm J x = 0 := by
  unfold quadForm
  have h1 : dot x (matVec J x) = dot (matVec (transpose J) x) x := dot_matVec_transpose J x x
  have htr : matVec (transpose J) x = vNeg (matVec J x) := by
    funext i
    unfold matVec transpose vNeg
    rw [← finSum_neg]
    exact finSum_congr (fun j => by rw [hSkew j i]; grind)
  rw [htr, dot_neg_left, dot_comm (matVec J x) x] at h1
  exact eq_zero_of_eq_neg h1

theorem isPSD_gram {m n : Nat} (L : Mat K m n) : IsPSD (matMul L (transpose L)) := by
  intro x
  rw [quadForm_gram]
  exact normSq_nonneg _

theorem isSPD_gram_shift {m n : Nat} (L : Mat K m n) {eps : K} (heps : (0 : K) < eps) :
    IsSPD (matAdd (matMul L (transpose L)) (matSmul eps matId)) := by
  constructor
  · intro i j
    unfold matAdd matSmul matId
    have hgs := isSym_gram L i j
    by_cases hij : i = j
    · subst hij; grind
    · have hji : j ≠ i := Ne.symm hij
      simp [hij, hji, hgs]
  · intro x hx
    unfold quadForm
    rw [matVec_matAdd, matVec_matSmul, matVec_id, dot_add_right, dot_smul_right]
    have h1 : (0 : K) ≤ dot x (matVec (matMul L (transpose L)) x) := isPSD_gram L x
    have h2 : (0 : K) < normSq x := normSq_pos_of_ne_zero hx
    have h3 : (0 : K) < eps * dot x x := OrderedRing.mul_pos heps h2
    grind

omit [LE K] [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K] in
theorem isSPD_inv {n : Nat} {A Ainv : Mat K n n} (hSPD : IsSPD A) (hInv : IsInverse A Ainv) :
    IsSPD Ainv := by
  constructor
  · exact isSym_inv hSPD.1 hInv
  · intro x hx
    unfold quadForm
    have hy_ne : matVec Ainv x ≠ vZero := by
      intro hy
      have hxx := hInv.1 x
      rw [hy, matVec_zero] at hxx
      exact hx hxx.symm
    have hpos := hSPD.2 (matVec Ainv x) hy_ne
    unfold quadForm at hpos
    rw [hInv.1 x, dot_comm] at hpos
    exact hpos

end LinearAlgebraOrdered

/-- Non-vacuity witness: Lean 4 core `Rat` satisfies every ordered-field constraint. -/
theorem rat_ordered_field_inhabited : IsOrderedField Rat := trivial

end GeodeProofs
