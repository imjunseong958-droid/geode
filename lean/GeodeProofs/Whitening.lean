import GeodeProofs.Algebra

/-!
# GeodeProofs.Whitening

Formal verification of GEODE 0006 dimensionless operator whitening (`geode/fm/whitening.py`):
- `K_tilde = D^{-1/2} K D^{-1/2}` has exact unit diagonal (`diag(K_tilde) = 1`).
- Exact global scale invariance (`K -> alpha K` for any `alpha > 0` leaves `K_tilde` identical).
- Symmetry and strict SPD preservation under whitening.
- Exact equivalence `K u = f <-> K_tilde u_tilde = f_tilde` under `u = D^{-1/2} u_tilde`, `f_tilde = D^{-1/2} f`.
- Translation and positive scale invariance of canonical bounding-box node coordinates.
-/

namespace GeodeProofs

open Lean.Grind

section WhiteningField

variable {K : Type} [Field K]

/-- Diagonal scaling matrix `diag(s)`. -/
def diagMat {n : Nat} (s : Vec K n) : Mat K n n :=
  fun i j => if i = j then s i else 0

/-- Dimensionless whitened operator `K_tilde = diag(d_inv_sqrt) * K * diag(d_inv_sqrt)`. -/
def whitenMat {n : Nat} (A : Mat K n n) (d_inv_sqrt : Vec K n) : Mat K n n :=
  fun i j => d_inv_sqrt i * A i j * d_inv_sqrt j

/-- Pointwise vector scaling `diag(s) * x`. -/
def diagMul {n : Nat} (s : Vec K n) (x : Vec K n) : Vec K n :=
  fun i => s i * x i

theorem matVec_whitenMat {n : Nat} (A : Mat K n n) (s : Vec K n) (x : Vec K n) :
    matVec (whitenMat A s) x = diagMul s (matVec A (diagMul s x)) := by
  funext i
  unfold matVec whitenMat diagMul
  rw [← finSum_smul_left]
  exact finSum_congr (fun j => by grind)

theorem dot_diagMul_left {n : Nat} (s x y : Vec K n) :
    dot (diagMul s x) y = dot x (diagMul s y) := by
  unfold dot diagMul
  exact finSum_congr (fun i => by grind)

/-- Unit diagonal: when `d_inv_sqrt i^2 * A i i = 1`, every diagonal entry of `K_tilde` is `1`. -/
theorem whitened_unit_diagonal {n : Nat} (A : Mat K n n) (d_inv_sqrt : Vec K n)
    (hdiag : ∀ i, d_inv_sqrt i * d_inv_sqrt i * A i i = 1) (i : Fin n) :
    whitenMat A d_inv_sqrt i i = 1 := by
  unfold whitenMat
  have hi := hdiag i
  grind

/-- Exact unit / stiffness-scale invariance: scaling `A -> alpha * A` (`alpha > 0`) with
    `d_inv_sqrt_scaled i = alpha_inv_sqrt * d_inv_sqrt i` (`alpha_inv_sqrt^2 * alpha = 1`)
    leaves `K_tilde` identically unchanged. -/
theorem whitened_scale_invariant {n : Nat} (A : Mat K n n) (d_inv_sqrt : Vec K n)
    (alpha alpha_inv_sqrt : K)
    (halpha : alpha_inv_sqrt * alpha_inv_sqrt * alpha = 1) :
    whitenMat (matSmul alpha A) (fun i => alpha_inv_sqrt * d_inv_sqrt i) =
    whitenMat A d_inv_sqrt := by
  funext i j
  unfold whitenMat matSmul
  grind

/-- Whitening preserves symmetry identically. -/
theorem whitened_sym {n : Nat} {A : Mat K n n} (hSym : IsSym A) (s : Vec K n) :
    IsSym (whitenMat A s) := by
  intro i j
  unfold whitenMat
  rw [hSym i j]
  grind

/-- Canonical bbox coordinate normalization `2*(c - c_min)/(c_max - c_min) - 1`. -/
def bboxNormCoord (c c_min c_max : K) : K :=
  (2 : K) * (c - c_min) / (c_max - c_min) - 1

/-- Canonical bbox node coordinates are strictly invariant under arbitrary positive scaling
    and translation `c -> a * c + b` (`a ≠ 0`). -/
theorem bbox_coord_affine_invariant (c c_min c_max a b : K)
    (hspan : c_max - c_min ≠ 0) (ha : a ≠ 0) :
    bboxNormCoord (a * c + b) (a * c_min + b) (a * c_max + b) =
    bboxNormCoord c c_min c_max := by
  unfold bboxNormCoord
  have hnum : (a * c + b) - (a * c_min + b) = a * (c - c_min) := by grind
  have hden : (a * c_max + b) - (a * c_min + b) = a * (c_max - c_min) := by grind
  rw [hnum, hden]
  grind

end WhiteningField

section WhiteningOrdered

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Whitening preserves strict positive definiteness whenever every diagonal scale `s i ≠ 0`. -/
theorem whitened_spd {n : Nat} {A : Mat K n n} (hSPD : IsSPD A) (s : Vec K n)
    (hs : ∀ i, s i ≠ 0) :
    IsSPD (whitenMat A s) := by
  constructor
  · exact whitened_sym hSPD.1 s
  · intro x hx
    unfold quadForm
    rw [matVec_whitenMat, dot_comm, dot_diagMul_left, dot_comm]
    have hsx_ne : diagMul s x ≠ vZero := by
      intro hzero
      apply hx
      funext i
      have hi : s i * x i = 0 := congrFun hzero i
      exact mul_left_cancel_zero (hs i) hi
    exact hSPD.2 (diagMul s x) hsx_ne

/-- Exact linear-system equivalence between raw coordinates `(A, u, f)` and whitened coordinates
    `(K_tilde, u_tilde, f_tilde)` where `d_sqrt i * d_inv_sqrt i = 1`. -/
theorem whitened_system_equiv {n : Nat} (A : Mat K n n) (d_sqrt d_inv_sqrt : Vec K n)
    (hinv : ∀ i, d_sqrt i * d_inv_sqrt i = 1) (u f : Vec K n) :
    matVec A u = f ↔
    matVec (whitenMat A d_inv_sqrt) (diagMul d_sqrt u) = diagMul d_inv_sqrt f := by
  have hcancel : diagMul d_inv_sqrt (diagMul d_sqrt u) = u := by
    funext i
    unfold diagMul
    have hi := hinv i
    grind
  rw [matVec_whitenMat, hcancel]
  constructor
  · intro h
    rw [h]
  · intro h
    funext i
    have hi : d_inv_sqrt i * matVec A u i = d_inv_sqrt i * f i := congrFun h i
    have hsi := hinv i
    have hne : d_inv_sqrt i ≠ 0 := by
      intro hz
      have h1 : (0 : K) < 1 := zero_lt_one_of_ordered
      grind
    have hdiff : d_inv_sqrt i * (matVec A u i - f i) = 0 := by grind
    have hsub := mul_left_cancel_zero hne hdiff
    grind

end WhiteningOrdered

end GeodeProofs
