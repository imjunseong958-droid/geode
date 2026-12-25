import GeodeProofs.Algebra

/-!
# GeodeProofs.BnnDeflation

Formal verification of GEODE 0006 Balanced Neumann-Neumann (BNN) SPD Smoothed Deflation and
Skew-Dirac coupled operator structure (`geode/fm/deflation.py`):
- Exact Galerkin orthogonality `V^T P r = 0` and idempotence `P^2 = P` of `P = I - K V E^{-1} V^T`.
- Exact equivalence between the textbook BNN formula `P^T M_loc^{-1} P r + V E^{-1} V^T r` and the
  implemented single-pass expression `z + V (c1 - c2)` in `BnnDeflatedOperator.apply_whitened`.
- Strict symmetry and strict positive definiteness of `M_BNN^{-1}` for any SPD `K`, full-rank
  Galerkin matrix `E = V^T K V`, and any SPD local preconditioner `M_loc^{-1}` (Nabben & Vuik 2006).
- Exact single-step convergence on the deflation subspace: `M_BNN^{-1} (K V c) = V c`.
- Exact quadratic skew cancellation in Skew-Dirac block operators `[[A, B^T], [-B, C]]`.
-/

namespace GeodeProofs

open Lean.Grind

section BnnDeflationField

variable {K : Type} [Field K]

/-- Coarse Galerkin matrix `E = V^T K V`. -/
def galerkinMat {n r : Nat} (A : Mat K n n) (V : Mat K n r) : Mat K r r :=
  matMul (transpose V) (matMul A V)

/-- Residual deflation projector `P r = r - K V E^{-1} V^T r`. -/
def bnnProj {n r : Nat} (A : Mat K n n) (V : Mat K n r) (Einv : Mat K r r) (x : Vec K n) :
    Vec K n :=
  vSub x (matVec A (matVec V (matVec Einv (matVec (transpose V) x))))

/-- Adjoint projector `P^T z = z - V E^{-1} (K V)^T z`. -/
def bnnProjT {n r : Nat} (A : Mat K n n) (V : Mat K n r) (Einv : Mat K r r) (z : Vec K n) :
    Vec K n :=
  vSub z (matVec V (matVec Einv (matVec (transpose (matMul A V)) z)))

/-- Textbook Balanced Neumann-Neumann (BNN) preconditioner action:
    `M_BNN^{-1} r = P^T M_loc^{-1} (P r) + V E^{-1} V^T r`. -/
def bnnApply {n r : Nat} (A : Mat K n n) (V : Mat K n r) (Einv : Mat K r r)
    (MlocInv : Mat K n n) (x : Vec K n) : Vec K n :=
  vAdd (bnnProjT A V Einv (matVec MlocInv (bnnProj A V Einv x)))
       (matVec V (matVec Einv (matVec (transpose V) x)))

/-- Exact single-pass implementation in `geode/fm/deflation.py:BnnDeflatedOperator.apply_whitened`:
    `c1 = E^{-1} V^T r`, `p_r = r - (K V) c1`, `z = M_loc^{-1} p_r`,
    `c2 = E^{-1} (K V)^T z`, `out = z + V (c1 - c2)`. -/
def bnnApplyImpl {n r : Nat} (A : Mat K n n) (V : Mat K n r) (Einv : Mat K r r)
    (MlocInv : Mat K n n) (x : Vec K n) : Vec K n :=
  let KV := matMul A V
  let c1 := matVec Einv (matVec (transpose V) x)
  let p_r := vSub x (matVec KV c1)
  let z := matVec MlocInv p_r
  let c2 := matVec Einv (matVec (transpose KV) z)
  vAdd z (matVec V (vSub c1 c2))

/-- The implementation `z + V (c1 - c2)` is algebraically identical to `P^T M_loc^{-1} P r + V E^{-1} V^T r`. -/
theorem bnn_apply_matches_implementation {n r : Nat} (A : Mat K n n) (V : Mat K n r)
    (Einv : Mat K r r) (MlocInv : Mat K n n) (x : Vec K n) :
    bnnApplyImpl A V Einv MlocInv x = bnnApply A V Einv MlocInv x := by
  unfold bnnApplyImpl bnnApply bnnProjT bnnProj
  dsimp only
  rw [matVec_matMul A V, matVec_sub V]
  funext i
  unfold vAdd vSub
  grind

/-- Exact Galerkin orthogonality: `V^T (P x) = 0` for every residual `x`. -/
theorem bnn_galerkin_orthogonality {n r : Nat} {A : Mat K n n} {V : Mat K n r} {Einv : Mat K r r}
    (hEinv : IsInverse (galerkinMat A V) Einv) (x : Vec K n) :
    matVec (transpose V) (bnnProj A V Einv x) = vZero := by
  unfold bnnProj
  rw [matVec_sub]
  have hE : matVec (transpose V) (matVec A (matVec V (matVec Einv (matVec (transpose V) x)))) =
            matVec (galerkinMat A V) (matVec Einv (matVec (transpose V) x)) := by
    unfold galerkinMat
    rw [matVec_matMul, matVec_matMul]
  rw [hE, hEinv.1]
  funext i
  unfold vSub vZero
  grind

/-- Idempotence of the deflation projector: `P (P x) = P x`. -/
theorem bnn_proj_idempotent {n r : Nat} {A : Mat K n n} {V : Mat K n r} {Einv : Mat K r r}
    (hEinv : IsInverse (galerkinMat A V) Einv) (x : Vec K n) :
    bnnProj A V Einv (bnnProj A V Einv x) = bnnProj A V Einv x := by
  calc
    bnnProj A V Einv (bnnProj A V Einv x)
      = vSub (bnnProj A V Einv x)
          (matVec A (matVec V (matVec Einv (matVec (transpose V) (bnnProj A V Einv x))))) := rfl
    _ = vSub (bnnProj A V Einv x) vZero := by
        rw [bnn_galerkin_orthogonality hEinv x, matVec_zero, matVec_zero, matVec_zero]
    _ = bnnProj A V Einv x := by
        funext i; unfold vSub vZero; grind

/-- Exact adjoint identity: `<z, P x> = <P^T z, x>` for symmetric `E^{-1}`. -/
theorem bnn_proj_adjoint {n r : Nat} {A : Mat K n n} {V : Mat K n r} {Einv : Mat K r r}
    (hEsym : IsSym Einv) (z x : Vec K n) :
    dot z (bnnProj A V Einv x) = dot (bnnProjT A V Einv z) x := by
  unfold bnnProj bnnProjT
  rw [dot_sub_right, dot_sub_left]
  congr 1
  calc
    dot z (matVec A (matVec V (matVec Einv (matVec (transpose V) x))))
      = dot z (matVec (matMul A V) (matVec Einv (matVec (transpose V) x))) := by
        rw [matVec_matMul]
    _ = dot (matVec (transpose (matMul A V)) z) (matVec Einv (matVec (transpose V) x)) := by
        rw [dot_matVec_transpose]
    _ = dot (matVec Einv (matVec (transpose (matMul A V)) z)) (matVec (transpose V) x) := by
        rw [dot_matVec_sym hEsym]
    _ = dot (matVec (transpose (transpose V)) (matVec Einv (matVec (transpose (matMul A V)) z))) x := by
        rw [dot_matVec_transpose (transpose V)]
    _ = dot (matVec V (matVec Einv (matVec (transpose (matMul A V)) z))) x := by
        rw [transpose_transpose]

/-- Symmetry of the Galerkin matrix `E = V^T K V` when `K` is symmetric. -/
theorem isSym_galerkin {n r : Nat} {A : Mat K n n} (hSym : IsSym A) (V : Mat K n r) :
    IsSym (galerkinMat A V) := by
  intro i j
  rw [← dot_stdBasis_matVec (galerkinMat A V) i j, ← dot_stdBasis_matVec (galerkinMat A V) j i]
  unfold galerkinMat
  rw [matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
  rw [dot_matVec_transpose (transpose V), dot_matVec_transpose (transpose V), transpose_transpose]
  rw [dot_matVec_sym hSym, dot_comm]

/-- `M_BNN^{-1}` is strictly symmetric: `<x, M_BNN^{-1} y> = <M_BNN^{-1} x, y>`. -/
theorem bnn_symmetric {n r : Nat} {A : Mat K n n} {V : Mat K n r} {Einv : Mat K r r}
    {MlocInv : Mat K n n}
    (hAsym : IsSym A) (hEinv : IsInverse (galerkinMat A V) Einv) (hMsym : IsSym MlocInv)
    (x y : Vec K n) :
    dot x (bnnApply A V Einv MlocInv y) = dot (bnnApply A V Einv MlocInv x) y := by
  have hEsym : IsSym Einv := isSym_inv (isSym_galerkin hAsym V) hEinv
  unfold bnnApply
  rw [dot_add_right, dot_add_left]
  have h1 : dot x (bnnProjT A V Einv (matVec MlocInv (bnnProj A V Einv y))) =
            dot (bnnProjT A V Einv (matVec MlocInv (bnnProj A V Einv x))) y := by
    calc
      dot x (bnnProjT A V Einv (matVec MlocInv (bnnProj A V Einv y)))
        = dot (bnnProjT A V Einv (matVec MlocInv (bnnProj A V Einv y))) x := dot_comm _ _
      _ = dot (matVec MlocInv (bnnProj A V Einv y)) (bnnProj A V Einv x) :=
          (bnn_proj_adjoint hEsym _ _).symm
      _ = dot (bnnProj A V Einv x) (matVec MlocInv (bnnProj A V Einv y)) := dot_comm _ _
      _ = dot (matVec MlocInv (bnnProj A V Einv x)) (bnnProj A V Einv y) :=
          dot_matVec_sym hMsym _ _
      _ = dot (bnnProjT A V Einv (matVec MlocInv (bnnProj A V Einv x))) y :=
          bnn_proj_adjoint hEsym _ _
  have h2 : dot x (matVec V (matVec Einv (matVec (transpose V) y))) =
            dot (matVec V (matVec Einv (matVec (transpose V) x))) y := by
    calc
      dot x (matVec V (matVec Einv (matVec (transpose V) y)))
        = dot (matVec (transpose V) x) (matVec Einv (matVec (transpose V) y)) :=
          dot_matVec_transpose V _ _
      _ = dot (matVec Einv (matVec (transpose V) x)) (matVec (transpose V) y) :=
          dot_matVec_sym hEsym _ _
      _ = dot (matVec (transpose (transpose V)) (matVec Einv (matVec (transpose V) x))) y :=
          dot_matVec_transpose (transpose V) _ _
      _ = dot (matVec V (matVec Einv (matVec (transpose V) x))) y := by
          rw [transpose_transpose]
  rw [h1, h2]

/-- Exact quadratic form of `M_BNN^{-1}`:
    `<x, M_BNN^{-1} x> = <P x, M_loc^{-1} (P x)> + <V^T x, E^{-1} (V^T x)>`. -/
theorem bnn_quadForm {n r : Nat} {A : Mat K n n} {V : Mat K n r} {Einv : Mat K r r}
    {MlocInv : Mat K n n}
    (hAsym : IsSym A) (hEinv : IsInverse (galerkinMat A V) Einv) (x : Vec K n) :
    dot x (bnnApply A V Einv MlocInv x) =
    quadForm MlocInv (bnnProj A V Einv x) + quadForm Einv (matVec (transpose V) x) := by
  have hEsym : IsSym Einv := isSym_inv (isSym_galerkin hAsym V) hEinv
  unfold bnnApply quadForm
  rw [dot_add_right]
  have h1 : dot x (bnnProjT A V Einv (matVec MlocInv (bnnProj A V Einv x))) =
            dot (bnnProj A V Einv x) (matVec MlocInv (bnnProj A V Einv x)) := by
    rw [dot_comm, ← bnn_proj_adjoint hEsym, dot_comm]
  have h2 : dot x (matVec V (matVec Einv (matVec (transpose V) x))) =
            dot (matVec (transpose V) x) (matVec Einv (matVec (transpose V) x)) := by
    rw [dot_matVec_transpose V]
  rw [h1, h2]

/-- Exact single-step convergence on the deflation subspace:
    For every `u = V c ∈ Range(V)`, `M_BNN^{-1} (K u) = u` identically. -/
theorem bnn_exact_on_deflation_subspace {n r : Nat} {A : Mat K n n} {V : Mat K n r}
    {Einv : Mat K r r} {MlocInv : Mat K n n}
    (hEinv : IsInverse (galerkinMat A V) Einv) (c : Vec K r) :
    bnnApply A V Einv MlocInv (matVec A (matVec V c)) = matVec V c := by
  have hEstep : matVec Einv (matVec (transpose V) (matVec A (matVec V c))) = c := by
    have hmul : matVec (transpose V) (matVec A (matVec V c)) = matVec (galerkinMat A V) c := by
      unfold galerkinMat
      rw [matVec_matMul, matVec_matMul]
    rw [hmul, hEinv.2]
  have hPzero : bnnProj A V Einv (matVec A (matVec V c)) = vZero := by
    unfold bnnProj
    rw [hEstep]
    funext i
    unfold vSub vZero
    grind
  unfold bnnApply
  rw [hPzero, matVec_zero]
  have hPTzero : bnnProjT A V Einv vZero = vZero := by
    unfold bnnProjT
    rw [matVec_zero, matVec_zero, matVec_zero]
    funext i; unfold vSub vZero; grind
  rw [hPTzero, hEstep]
  funext i
  unfold vAdd vZero
  grind

/-- Exact skew cancellation in Skew-Dirac coupled operators `K = [[A, B^T], [-B, C]]`
    (`geode/fm/deflation.py:SkewDiracDeflatedGmres`):
    `<u, A u + B^T v> + <v, -B u + C v> = <u, A u> + <v, C v>`,
    so the symmetric part of the coupled operator is strictly SPD whenever `A, C` are SPD,
    regardless of coupling strength `B`. -/
theorem skew_dirac_quadratic_cancellation {na nc : Nat}
    (A : Mat K na na) (C : Mat K nc nc) (B : Mat K nc na)
    (u : Vec K na) (v : Vec K nc) :
    dot u (vAdd (matVec A u) (matVec (transpose B) v)) +
    dot v (vAdd (vNeg (matVec B u)) (matVec C v)) =
    quadForm A u + quadForm C v := by
  unfold quadForm
  rw [dot_add_right, dot_add_right, dot_neg_right]
  have hcross : dot u (matVec (transpose B) v) = dot v (matVec B u) := by
    rw [dot_matVec_transpose (transpose B), transpose_transpose, dot_comm]
  rw [hcross]
  grind

end BnnDeflationField

section BnnDeflationOrdered

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Nabben & Vuik (2006) SPD Theorem for GEODE's `BnnDeflatedOperator`:
    For ANY SPD operator `K`, ANY full-column-rank basis `V` (so `E = V^T K V` is SPD with inverse
    `E^{-1}`), and ANY SPD local preconditioner `M_loc^{-1}`, `M_BNN^{-1}` is strictly positive
    definite on all of `K^n`: `<x, M_BNN^{-1} x> > 0` for every `x ≠ 0`. -/
theorem bnn_spd {n r : Nat} {A : Mat K n n} {V : Mat K n r} {Einv : Mat K r r}
    {MlocInv : Mat K n n}
    (hASPD : IsSPD A) (hESPD : IsSPD (galerkinMat A V))
    (hEinv : IsInverse (galerkinMat A V) Einv) (hMSPD : IsSPD MlocInv)
    {x : Vec K n} (hx : x ≠ vZero) :
    (0 : K) < dot x (bnnApply A V Einv MlocInv x) := by
  rw [bnn_quadForm hASPD.1 hEinv x]
  have hEinvSPD : IsSPD Einv := isSPD_inv hESPD hEinv
  have h1 : (0 : K) ≤ quadForm MlocInv (bnnProj A V Einv x) := isPSD_of_isSPD hMSPD _
  have h2 : (0 : K) ≤ quadForm Einv (matVec (transpose V) x) := isPSD_of_isSPD hEinvSPD _
  by_cases hVx : matVec (transpose V) x = vZero
  · have hPx : bnnProj A V Einv x = x := by
      unfold bnnProj
      rw [hVx, matVec_zero, matVec_zero, matVec_zero]
      funext i; unfold vSub vZero; grind
    rw [hPx]
    exact add_pos_of_pos_of_nonneg (hMSPD.2 x hx) h2
  · exact add_pos_of_nonneg_of_pos h1 (hEinvSPD.2 (matVec (transpose V) x) hVx)

end BnnDeflationOrdered

end GeodeProofs
