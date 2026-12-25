import GeodeProofs.Algebra

/-!
# GeodeProofs.MoriZwanzig

Formal verification of GEODE 0006 Topology-Agnostic Mori-Zwanzig (`z_c`) GENERIC Passive Closure
(`geode/closure/mori_zwanzig.py`):
- Structural matrix guarantees for arbitrary learned parameters:
    `Q_z = L_Q L_Q^T + spd_floor * I` is strictly SPD (`spd_floor > 0`),
    `J_z = A_J - A_J^T` is skew-symmetric (`<w, J_z w> = 0`),
    `R_z = L_Rz L_Rz^T + diss_floor * I` (`diss_floor >= 0`) and `R_p = L_Rp L_Rp^T` are symmetric PSD.
- Exact adjoint identity `<B v, w> = <v, B^T w>` for the nonlocal degree-weighted graph coupling
  operator over ANY undirected graph `(src, dst, w_e)` and arbitrary node/state dimensions.
- Exactness of the Gonzalez (1996) discrete gradient: `<g_bar, q1 - q0> = U(q1) - U(q0)`.
- Exact discrete Hamiltonian energy balance and unconditional structural passivity:
    `H(q1, p1, z1) - H(q0, p0, z0) = -h (<v_mid, R_p v_mid> + <Q_z z_mid, R_z Q_z z_mid>) <= 0`
  for EVERY timestep `h >= 0` and ALL learned weights.
- Unconditional invertibility (injectivity) of the internal midpoint resolvent
  `A_z = I - (h/2)(J_z - R_z) Q_z` for all `h >= 0`.
-/

namespace GeodeProofs

open Lean.Grind

section MoriZwanzigField

variable {K : Type} [Field K]

/-- Node-field inner product `∑_{i : Fin N} <x i, y i>`. -/
def fieldDot {N d : Nat} (x y : Fin N → Vec K d) : K :=
  finSum (fun i => dot (x i) (y i))

/-- Nonlocal graph velocity-to-memory coupling `(B v)[i]` matching `MoriZwanzigClosure._apply_B`:
    `(B v)[i] = B_loc v[i] + ∑_{e} w_e * (1_{i = src e} - 1_{i = dst e}) * B_nbr (v[src e] - v[dst e])`. -/
def graphApplyB {N E d dz : Nat} (B_loc B_nbr : Mat K dz d)
    (src dst : Fin E → Fin N) (w_e : Fin E → K)
    (v : Fin N → Vec K d) : Fin N → Vec K dz :=
  fun i k =>
    matVec B_loc (v i) k +
    finSum (fun e =>
      w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
      matVec B_nbr (vSub (v (src e)) (v (dst e))) k)

/-- Nonlocal graph adjoint coupling `(B^T w)[i]` matching `MoriZwanzigClosure._apply_BT`:
    `(B^T w)[i] = B_loc^T w[i] + ∑_{e} w_e * (1_{i = src e} - 1_{i = dst e}) * B_nbr^T (w[src e] - w[dst e])`. -/
def graphApplyBT {N E d dz : Nat} (B_loc B_nbr : Mat K dz d)
    (src dst : Fin E → Fin N) (w_e : Fin E → K)
    (w : Fin N → Vec K dz) : Fin N → Vec K d :=
  fun i k =>
    matVec (transpose B_loc) (w i) k +
    finSum (fun e =>
      w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
      matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k)

/-- Helper: summing `(1_{i = u} - 1_{i = v}) * f i` over all nodes `i` equals `f u - f v`. -/
theorem finSum_node_incidence {N : Nat} (u v : Fin N) (f : Fin N → K) :
    finSum (fun i => ((if i = u then (1 : K) else 0) - (if i = v then (1 : K) else 0)) * f i) =
    f u - f v := by
  have hsplit : finSum (fun i =>
      ((if i = u then (1 : K) else 0) - (if i = v then (1 : K) else 0)) * f i) =
      finSum (fun i => if u = i then f i else 0) -
      finSum (fun i => if v = i then f i else 0) := by
    rw [← finSum_sub]
    refine finSum_congr (fun i => ?_)
    by_cases hiu : i = u <;> by_cases hiv : i = v
    · subst hiu; subst hiv; simp only [↓reduceIte]; grind
    · subst hiu; have hvi : v ≠ i := Ne.symm hiv; simp only [↓reduceIte, hiv, hvi]; grind
    · subst hiv; have hui : u ≠ i := Ne.symm hiu; simp only [↓reduceIte, hiu, hui]; grind
    · have hui : u ≠ i := Ne.symm hiu
      have hvi : v ≠ i := Ne.symm hiv
      simp only [hiu, hiv, hui, hvi, ↓reduceIte]; grind
  rw [hsplit, finSum_ite_eq u f, finSum_ite_eq v f]

/-- Exact graph coupling adjoint identity `<B v, w> == <v, B^T w>` for ANY undirected graph
    `(src, dst, w_e)`, ANY node count `N`, ANY edge count `E`, and ANY dimensions `(d, dz)`. -/
theorem mz_graph_coupling_adjoint {N E d dz : Nat} (B_loc B_nbr : Mat K dz d)
    (src dst : Fin E → Fin N) (w_e : Fin E → K)
    (v : Fin N → Vec K d) (w : Fin N → Vec K dz) :
    fieldDot (graphApplyB B_loc B_nbr src dst w_e v) w =
    fieldDot v (graphApplyBT B_loc B_nbr src dst w_e w) := by
  have hB : fieldDot (graphApplyB B_loc B_nbr src dst w_e v) w =
      finSum (fun i => dot (matVec B_loc (v i)) (w i)) +
      finSum (fun e =>
        w_e e * dot (matVec B_nbr (vSub (v (src e)) (v (dst e))))
                    (vSub (w (src e)) (w (dst e)))) := by
    unfold fieldDot graphApplyB dot
    have hsplit : finSum (fun i => finSum (fun k =>
        (matVec B_loc (v i) k +
          finSum (fun e => w_e e * ((if i = src e then (1 : K) else 0) -
            (if i = dst e then (1 : K) else 0)) *
            matVec B_nbr (vSub (v (src e)) (v (dst e))) k)) * w i k)) =
        finSum (fun i => finSum (fun k => matVec B_loc (v i) k * w i k)) +
        finSum (fun i => finSum (fun k => finSum (fun e =>
          w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec B_nbr (vSub (v (src e)) (v (dst e))) k * w i k))) := by
      rw [← finSum_add]
      refine finSum_congr (fun i => ?_)
      rw [← finSum_add]
      refine finSum_congr (fun k => ?_)
      rw [finSum_smul_right]
      grind
    rw [hsplit]
    congr 1
    calc
      finSum (fun i => finSum (fun k => finSum (fun e =>
          w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec B_nbr (vSub (v (src e)) (v (dst e))) k * w i k)))
        = finSum (fun i => finSum (fun e => finSum (fun k =>
          w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec B_nbr (vSub (v (src e)) (v (dst e))) k * w i k))) :=
            finSum_congr (fun i => finSum_comm _)
      _ = finSum (fun e => finSum (fun i => finSum (fun k =>
          w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec B_nbr (vSub (v (src e)) (v (dst e))) k * w i k))) := finSum_comm _
      _ = finSum (fun e => finSum (fun k => finSum (fun i =>
          w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec B_nbr (vSub (v (src e)) (v (dst e))) k * w i k))) :=
            finSum_congr (fun e => finSum_comm _)
      _ = finSum (fun e => w_e e * finSum (fun k =>
          matVec B_nbr (vSub (v (src e)) (v (dst e))) k * (w (src e) k - w (dst e) k))) := by
            refine finSum_congr (fun e => ?_)
            rw [← finSum_smul_left]
            refine finSum_congr (fun k => ?_)
            have hfac : finSum (fun i =>
                w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
                matVec B_nbr (vSub (v (src e)) (v (dst e))) k * w i k) =
                (w_e e * matVec B_nbr (vSub (v (src e)) (v (dst e))) k) *
                finSum (fun i =>
                  ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) * w i k) := by
              rw [← finSum_smul_left]
              exact finSum_congr (fun i => by grind)
            rw [hfac, finSum_node_incidence]
            grind
      _ = finSum (fun e => w_e e * finSum (fun k =>
          matVec B_nbr (vSub (v (src e)) (v (dst e))) k * vSub (w (src e)) (w (dst e)) k)) := by
            rfl
  have hBT : fieldDot v (graphApplyBT B_loc B_nbr src dst w_e w) =
      finSum (fun i => dot (v i) (matVec (transpose B_loc) (w i))) +
      finSum (fun e =>
        w_e e * dot (vSub (v (src e)) (v (dst e)))
                    (matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))))) := by
    unfold fieldDot graphApplyBT dot
    have hsplit : finSum (fun i => finSum (fun k =>
        v i k * (matVec (transpose B_loc) (w i) k +
          finSum (fun e => w_e e * ((if i = src e then (1 : K) else 0) -
            (if i = dst e then (1 : K) else 0)) *
            matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k)))) =
        finSum (fun i => finSum (fun k => v i k * matVec (transpose B_loc) (w i) k)) +
        finSum (fun i => finSum (fun k => finSum (fun e =>
          v i k * (w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k)))) := by
      rw [← finSum_add]
      refine finSum_congr (fun i => ?_)
      rw [← finSum_add]
      refine finSum_congr (fun k => ?_)
      rw [finSum_smul_left]
      grind
    rw [hsplit]
    congr 1
    calc
      finSum (fun i => finSum (fun k => finSum (fun e =>
          v i k * (w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k))))
        = finSum (fun i => finSum (fun e => finSum (fun k =>
          v i k * (w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k)))) :=
            finSum_congr (fun i => finSum_comm _)
      _ = finSum (fun e => finSum (fun i => finSum (fun k =>
          v i k * (w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k)))) := finSum_comm _
      _ = finSum (fun e => finSum (fun k => finSum (fun i =>
          v i k * (w_e e * ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) *
          matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k)))) :=
            finSum_congr (fun e => finSum_comm _)
      _ = finSum (fun e => w_e e * finSum (fun k =>
          (v (src e) k - v (dst e) k) *
          matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k)) := by
            refine finSum_congr (fun e => ?_)
            rw [← finSum_smul_left]
            refine finSum_congr (fun k => ?_)
            have hfac : finSum (fun i =>
                v i k * (w_e e * ((if i = src e then (1 : K) else 0) -
                  (if i = dst e then (1 : K) else 0)) *
                matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k)) =
                (w_e e * matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k) *
                finSum (fun i =>
                  ((if i = src e then (1 : K) else 0) - (if i = dst e then (1 : K) else 0)) * v i k) := by
              rw [← finSum_smul_left]
              exact finSum_congr (fun i => by grind)
            rw [hfac, finSum_node_incidence]
            grind
      _ = finSum (fun e => w_e e * finSum (fun k =>
          vSub (v (src e)) (v (dst e)) k *
          matVec (transpose B_nbr) (vSub (w (src e)) (w (dst e))) k)) := by
            rfl
  rw [hB, hBT]
  congr 1
  · refine finSum_congr (fun i => ?_)
    rw [dot_comm, dot_matVec_transpose B_loc, dot_comm]
  · refine finSum_congr (fun e => ?_)
    rw [dot_comm (matVec B_nbr _), dot_matVec_transpose B_nbr, dot_comm]

/-- Total Mori-Zwanzig Hamiltonian `H(q, p, z) = 1/2 p^T M^{-1} p + U(q) + 1/2 z^T Q_z z`. -/
def mzHamiltonian {nq nz : Nat} (Minv : Mat K nq nq) (U : Vec K nq → K) (Qz : Mat K nz nz)
    (q p : Vec K nq) (z : Vec K nz) : K :=
  ((1 : K) / 2) * quadForm Minv p + U q + ((1 : K) / 2) * quadForm Qz z

end MoriZwanzigField

section MoriZwanzigOrdered

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Storage metric `Q_z = L_Q L_Q^T + spdFloor * I` is strictly SPD whenever `spdFloor > 0`. -/
theorem mz_Qz_spd {dz : Nat} (L_Q : Mat K dz dz) {spdFloor : K} (hFloor : (0 : K) < spdFloor) :
    IsSPD (matAdd (matMul L_Q (transpose L_Q)) (matSmul spdFloor matId)) :=
  isSPD_gram_shift L_Q hFloor

/-- Precession generator `J_z = A_J - A_J^T` is skew-symmetric and energy-neutral. -/
theorem mz_Jz_skew_and_neutral {dz : Nat} (A_J : Mat K dz dz) :
    IsSkew (matSub A_J (transpose A_J)) ∧
    ∀ w : Vec K dz, quadForm (matSub A_J (transpose A_J)) w = 0 := by
  have hSkew := isSkew_sub_transpose A_J
  exact ⟨hSkew, fun w => quadForm_skew_eq_zero hSkew w⟩

/-- Dissipation matrix `R_z = L_Rz L_Rz^T + dissFloor * I` is symmetric PSD for any `dissFloor >= 0`. -/
theorem mz_Rz_sym_psd {dz : Nat} (L_Rz : Mat K dz dz) {dissFloor : K}
    (hFloor : (0 : K) ≤ dissFloor) :
    IsSym (matAdd (matMul L_Rz (transpose L_Rz)) (matSmul dissFloor matId)) ∧
    IsPSD (matAdd (matMul L_Rz (transpose L_Rz)) (matSmul dissFloor matId)) := by
  constructor
  · intro i j
    unfold matAdd matSmul matId
    have hgs := isSym_gram L_Rz i j
    by_cases hij : i = j
    · subst hij; grind
    · have hji : j ≠ i := Ne.symm hij
      simp [hij, hji, hgs]
  · intro x
    unfold quadForm
    rw [matVec_matAdd, matVec_matSmul, matVec_id, dot_add_right, dot_smul_right]
    have h1 : (0 : K) ≤ dot x (matVec (matMul L_Rz (transpose L_Rz)) x) := isPSD_gram L_Rz x
    have h2 : (0 : K) ≤ dissFloor * normSq x := OrderedRing.mul_nonneg hFloor (normSq_nonneg x)
    unfold normSq at h2
    grind

/-- Resolved-velocity Rayleigh damping `R_p = L_Rp L_Rp^T` is symmetric PSD. -/
theorem mz_Rp_sym_psd {d : Nat} (L_Rp : Mat K d d) :
    IsSym (matMul L_Rp (transpose L_Rp)) ∧ IsPSD (matMul L_Rp (transpose L_Rp)) :=
  ⟨isSym_gram L_Rp, isPSD_gram L_Rp⟩

/-- Gonzalez (1996) discrete gradient (`geode/closure/mori_zwanzig.py:_gonzalez_discrete_grad`). -/
noncomputable def gonzalezDiscreteGrad {n : Nat} (U : Vec K n → K)
    (gMid : Vec K n) (q0 q1 : Vec K n) : Vec K n :=
  open Classical in
  let dq := vSub q1 q0
  let n2 := normSq dq
  if n2 = 0 then
    gMid
  else
    vAdd gMid (vSmul (((U q1 - U q0) - dot gMid dq) / n2) dq)

/-- Exactness of Gonzalez (1996) discrete gradient:
    `<g_bar, q1 - q0> == U(q1) - U(q0)` identically for EVERY potential `U` and states `q0, q1`. -/
theorem gonzalez_discrete_grad_exact {n : Nat} (U : Vec K n → K)
    (gMid q0 q1 : Vec K n) :
    dot (gonzalezDiscreteGrad U gMid q0 q1) (vSub q1 q0) = U q1 - U q0 := by
  unfold gonzalezDiscreteGrad
  dsimp only
  split
  · rename_i hzero
    have hdq : vSub q1 q0 = vZero := (normSq_eq_zero_iff (vSub q1 q0)).mp hzero
    have hqeq : q1 = q0 := by
      funext i
      have hi : q1 i - q0 i = 0 := congrFun hdq i
      grind
    rw [hdq, dot_zero_right, hqeq]
    grind
  · rename_i hne
    rw [dot_add_left, dot_smul_left]
    change dot gMid (vSub q1 q0) +
      ((U q1 - U q0 - dot gMid (vSub q1 q0)) / normSq (vSub q1 q0)) * normSq (vSub q1 q0) =
      U q1 - U q0
    grind

/-- Midpoint identity for any symmetric quadratic form:
    `1/2 x1^T A x1 - 1/2 x0^T A x0 = <A (1/2 (x0 + x1)), x1 - x0>`. -/
theorem quadForm_midpoint_diff {n : Nat} {A : Mat K n n} (hSym : IsSym A) (x0 x1 : Vec K n) :
    ((1 : K) / 2) * quadForm A x1 - ((1 : K) / 2) * quadForm A x0 =
    dot (matVec A (vSmul ((1 : K) / 2) (vAdd x0 x1))) (vSub x1 x0) := by
  unfold quadForm
  rw [matVec_smul, matVec_add, dot_smul_left, dot_add_left, dot_sub_right, dot_sub_right]
  have hcross : dot (matVec A x0) x1 = dot (matVec A x1) x0 := by
    rw [← dot_matVec_sym hSym, dot_comm]
  have h0 : dot (matVec A x0) x0 = dot x0 (matVec A x0) := dot_comm _ _
  have h1 : dot (matVec A x1) x1 = dot x1 (matVec A x1) := dot_comm _ _
  have h2 : (2 : K) ≠ 0 := two_ne_zero
  grind

/-- Exact discrete energy balance of the Gonzalez + Implicit Midpoint Mori-Zwanzig step
    (`geode/closure/mori_zwanzig.py:step_passive`):
      `H(q1, p1, z1) - H(q0, p0, z0)
         = -h * (<v_mid, R_p v_mid> + <Q_z z_mid, R_z (Q_z z_mid)>)`. -/
theorem mz_discrete_energy_balance {nq nz : Nat}
    {Minv Rp : Mat K nq nq} {Qz Jz Rz : Mat K nz nz}
    {B : Mat K nz nq} {U : Vec K nq → K}
    (hMinvSym : IsSym Minv) (hQzSym : IsSym Qz) (hJzSkew : IsSkew Jz)
    (q0 q1 p0 p1 gBar : Vec K nq) (z0 z1 : Vec K nz) (h : K)
    (hGrad : dot gBar (vSub q1 q0) = U q1 - U q0)
    (hStepQ : vSub q1 q0 = vSmul h (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))))
    (hStepP : vSub p1 p0 =
      vNeg (vSmul h (vAdd gBar (vAdd (matVec (transpose B) (matVec Qz (vSmul ((1 : K) / 2) (vAdd z0 z1))))
                                     (matVec Rp (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))))))))
    (hStepZ : vSub z1 z0 =
      vSmul h (vAdd (matVec B (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))))
                    (matVec (matSub Jz Rz) (matVec Qz (vSmul ((1 : K) / 2) (vAdd z0 z1)))))) :
    mzHamiltonian Minv U Qz q1 p1 z1 - mzHamiltonian Minv U Qz q0 p0 z0 =
    -h * (quadForm Rp (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))) +
          quadForm Rz (matVec Qz (vSmul ((1 : K) / 2) (vAdd z0 z1)))) := by
  let pMid : Vec K nq := vSmul ((1 : K) / 2) (vAdd p0 p1)
  let vMid : Vec K nq := matVec Minv pMid
  let zMid : Vec K nz := vSmul ((1 : K) / 2) (vAdd z0 z1)
  let wMid : Vec K nz := matVec Qz zMid
  have hT : ((1 : K) / 2) * quadForm Minv p1 - ((1 : K) / 2) * quadForm Minv p0 =
      dot vMid (vSub p1 p0) := quadForm_midpoint_diff hMinvSym p0 p1
  have hEz : ((1 : K) / 2) * quadForm Qz z1 - ((1 : K) / 2) * quadForm Qz z0 =
      dot wMid (vSub z1 z0) := quadForm_midpoint_diff hQzSym z0 z1
  have hU : U q1 - U q0 = h * dot gBar vMid := by
    rw [← hGrad, hStepQ, dot_smul_right]
  have hTp : dot vMid (vSub p1 p0) =
      -h * (dot vMid gBar + dot vMid (matVec (transpose B) wMid) + quadForm Rp vMid) := by
    rw [hStepP, dot_neg_right, dot_smul_right, dot_add_right, dot_add_right]
    unfold quadForm
    grind
  have hEzp : dot wMid (vSub z1 z0) =
      h * (dot wMid (matVec B vMid) - quadForm Rz wMid) := by
    rw [hStepZ, dot_smul_right, dot_add_right, matVec_matSub, dot_sub_right]
    have hJ0 : dot wMid (matVec Jz wMid) = 0 := quadForm_skew_eq_zero hJzSkew wMid
    rw [hJ0]
    unfold quadForm
    grind
  have hcoup : dot vMid (matVec (transpose B) wMid) = dot wMid (matVec B vMid) := by
    rw [dot_matVec_transpose (transpose B) vMid wMid, transpose_transpose, dot_comm]
  have hgcomm : dot vMid gBar = dot gBar vMid := dot_comm vMid gBar
  unfold mzHamiltonian
  have hsum : (((1 : K) / 2) * quadForm Minv p1 + U q1 + ((1 : K) / 2) * quadForm Qz z1) -
      (((1 : K) / 2) * quadForm Minv p0 + U q0 + ((1 : K) / 2) * quadForm Qz z0) =
      (((1 : K) / 2) * quadForm Minv p1 - ((1 : K) / 2) * quadForm Minv p0) +
      (U q1 - U q0) +
      (((1 : K) / 2) * quadForm Qz z1 - ((1 : K) / 2) * quadForm Qz z0) := by grind
  rw [hsum, hT, hEz, hU, hTp, hEzp, hcoup, hgcomm]
  grind

/-- Unconditional discrete structural passivity (`Delta H <= 0`) for ALL `h >= 0`, PSD `R_p, R_z`,
    skew `J_z`, symmetric `M^{-1}, Q_z`, and arbitrary coupling `B`. -/
theorem mz_discrete_passivity {nq nz : Nat}
    {Minv Rp : Mat K nq nq} {Qz Jz Rz : Mat K nz nz}
    {B : Mat K nz nq} {U : Vec K nq → K}
    (hMinvSym : IsSym Minv) (hQzSym : IsSym Qz) (hJzSkew : IsSkew Jz)
    (hRpPSD : IsPSD Rp) (hRzPSD : IsPSD Rz)
    (q0 q1 p0 p1 gBar : Vec K nq) (z0 z1 : Vec K nz) {h : K} (hh : (0 : K) ≤ h)
    (hGrad : dot gBar (vSub q1 q0) = U q1 - U q0)
    (hStepQ : vSub q1 q0 = vSmul h (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))))
    (hStepP : vSub p1 p0 =
      vNeg (vSmul h (vAdd gBar (vAdd (matVec (transpose B) (matVec Qz (vSmul ((1 : K) / 2) (vAdd z0 z1))))
                                     (matVec Rp (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))))))))
    (hStepZ : vSub z1 z0 =
      vSmul h (vAdd (matVec B (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))))
                    (matVec (matSub Jz Rz) (matVec Qz (vSmul ((1 : K) / 2) (vAdd z0 z1)))))) :
    mzHamiltonian Minv U Qz q1 p1 z1 ≤ mzHamiltonian Minv U Qz q0 p0 z0 := by
  have hbal := mz_discrete_energy_balance hMinvSym hQzSym hJzSkew q0 q1 p0 p1 gBar z0 z1 h
    hGrad hStepQ hStepP hStepZ
  have h1 : (0 : K) ≤ quadForm Rp (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))) := hRpPSD _
  have h2 : (0 : K) ≤ quadForm Rz (matVec Qz (vSmul ((1 : K) / 2) (vAdd z0 z1))) := hRzPSD _
  have hsum : (0 : K) ≤ quadForm Rp (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))) +
      quadForm Rz (matVec Qz (vSmul ((1 : K) / 2) (vAdd z0 z1))) := by grind
  have hprod : (0 : K) ≤ h * (quadForm Rp (matVec Minv (vSmul ((1 : K) / 2) (vAdd p0 p1))) +
      quadForm Rz (matVec Qz (vSmul ((1 : K) / 2) (vAdd z0 z1)))) :=
    OrderedRing.mul_nonneg hh hsum
  grind

/-- Unconditional non-singularity (injectivity) of the internal midpoint resolvent
    `A_z = I - (h/2) (J_z - R_z) Q_z` (`geode/closure/mori_zwanzig.py:357`):
    for EVERY `h >= 0`, SPD `Q_z`, skew `J_z`, and PSD `R_z`, `A_z z = 0 ==> z = 0`. -/
theorem mz_resolvent_injective {dz : Nat} {Qz Jz Rz : Mat K dz dz}
    (hQzSPD : IsSPD Qz) (hJzSkew : IsSkew Jz) (hRzPSD : IsPSD Rz)
    {h : K} (hh : (0 : K) ≤ h) {z : Vec K dz}
    (hAz : matVec (matSub matId (matSmul (((1 : K) / 2) * h) (matMul (matSub Jz Rz) Qz))) z = vZero) :
    z = vZero := by
  rw [matVec_matSub, matVec_id, matVec_matSmul, matVec_matMul, matVec_matSub] at hAz
  have hdot : dot (matVec Qz z)
      (vSub z (vSmul (((1 : K) / 2) * h) (vSub (matVec Jz (matVec Qz z)) (matVec Rz (matVec Qz z))))) = 0 := by
    rw [hAz, dot_zero_right]
  rw [dot_sub_right, dot_smul_right, dot_sub_right] at hdot
  have hJ0 : dot (matVec Qz z) (matVec Jz (matVec Qz z)) = 0 :=
    quadForm_skew_eq_zero hJzSkew (matVec Qz z)
  rw [hJ0] at hdot
  have hQz_eq : dot (matVec Qz z) z = quadForm Qz z := by
    unfold quadForm; rw [dot_comm]
  rw [hQz_eq] at hdot
  have hhalf : (0 : K) < (1 : K) / 2 := half_pos
  have hh2 : (0 : K) ≤ ((1 : K) / 2) * h := OrderedRing.mul_nonneg (by grind) hh
  have hR : (0 : K) ≤ quadForm Rz (matVec Qz z) := hRzPSD _
  have hprod : (0 : K) ≤ (((1 : K) / 2) * h) * quadForm Rz (matVec Qz z) :=
    OrderedRing.mul_nonneg hh2 hR
  have hQge : (0 : K) ≤ quadForm Qz z := isPSD_of_isSPD hQzSPD z
  have hsum : quadForm Qz z + (((1 : K) / 2) * h) * quadForm Rz (matVec Qz z) = 0 := by
    unfold quadForm at hdot ⊢
    grind
  have hQzero : quadForm Qz z = 0 := add_nonneg_eq_zero_left hQge hprod hsum
  exact quadForm_eq_zero_of_isSPD hQzSPD hQzero

end MoriZwanzigOrdered

end GeodeProofs
