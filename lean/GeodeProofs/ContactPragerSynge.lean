import GeodeProofs.Algebra

/-!
# GeodeProofs.ContactPragerSynge

Formal verification of GEODE 0006 Matrix-Free AL-SSN unilateral contact solver and its exact
truth-free Prager-Synge complementary-energy dual certificate (`geode/contact.py`):
- Purely algebraic SPD floor dominance `K >= F > 0 ==> r^T K^{-1} r <= r^T F^{-1} r` via the
  exact identity `K F^{-1} K - K = (K - F) + (K - F) F^{-1} (K - F) >= 0`.
- Variational inequality / KKT energy gap bound `1/2 |u_safe - u*|_K^2 <= E(u_safe) - E(u*)`.
- Exact truth-free Prager-Synge dual certificate:
    `1/2 |u_safe - u*|_K^2 <= E(u_safe) + 1/2 (2 b^T v - v^T K v + r^T F^{-1} r) - g^T p`
  for any primal-feasible `u_safe`, dual-feasible `p >= 0`, and arbitrary approximate primal `v`.
- Exact zero-gap tightness of the Prager-Synge certificate at the KKT optimum `(u*, p*)`.
- Strict SPD of the AL-SSN active-set Newton matrix `K + rho C_A^T C_A` for all `rho >= 0`.
- Exact feasibility of radial safe-scaling (`make_safe_np`) when `g <= 0`.
-/

namespace GeodeProofs

open Lean.Grind

section ContactPragerSynge

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Pointwise vector inequality `x >= y`. -/
def vecGe {m : Nat} (x y : Vec K m) : Prop := ∀ i, y i ≤ x i

/-- Pointwise vector non-negativity `x >= 0`. -/
def vecNonneg {m : Nat} (x : Vec K m) : Prop := ∀ i, (0 : K) ≤ x i

/-- Pointwise vector non-positivity `x <= 0`. -/
def vecNonpos {m : Nat} (x : Vec K m) : Prop := ∀ i, x i ≤ (0 : K)

/-- Unilateral contact quadratic energy `E(u) = 1/2 u^T K u - f^T u`. -/
def contactEnergy {n : Nat} (A : Mat K n n) (f u : Vec K n) : K :=
  ((1 : K) / 2) * quadForm A u - dot f u

/-- KKT optimality conditions for `min 1/2 u^T A u - f^T u` subject to `C u >= g`. -/
structure IsContactKKT {n m : Nat} (A : Mat K n n) (f : Vec K n) (C : Mat K m n) (g : Vec K m)
    (uStar : Vec K n) (pStar : Vec K m) : Prop where
  primalFeas : vecGe (matVec C uStar) g
  dualFeas : vecNonneg pStar
  stationarity : matVec A uStar = vAdd f (matVec (transpose C) pStar)
  complementarity : dot pStar (vSub (matVec C uStar) g) = 0

/-- Truth-free Prager-Synge dual upper bound on `1/2 |u_safe - u*|_A^2` (`geode/contact.py:dual_bound_np`):
    `E(u_safe) + 1/2 (2 b^T v - v^T A v + r^T F^{-1} r) - g^T p`,
    where `b = f + C^T p` and `r = b - A v`. -/
def pragerSyngeBound {n m : Nat} (A Finv : Mat K n n) (f : Vec K n) (C : Mat K m n) (g : Vec K m)
    (uSafe v : Vec K n) (p : Vec K m) : K :=
  let b := vAdd f (matVec (transpose C) p)
  let r := vSub b (matVec A v)
  contactEnergy A f uSafe +
    ((1 : K) / 2) * ((2 : K) * dot b v - quadForm A v + quadForm Finv r) -
    dot g p

theorem dot_nonneg_of_vecNonneg {m : Nat} {x y : Vec K m}
    (hx : vecNonneg x) (hy : vecNonneg y) : (0 : K) ≤ dot x y := by
  unfold dot
  exact finSum_nonneg (fun i => OrderedRing.mul_nonneg (hx i) (hy i))

/-- Exact quadratic expansion of `contactEnergy`:
    `E(u) - E(u0) = <A u0 - f, u - u0> + 1/2 <u - u0, A (u - u0)>`. -/
theorem contactEnergy_diff_identity {n : Nat} {A : Mat K n n} (hSym : IsSym A)
    (f u u0 : Vec K n) :
    contactEnergy A f u - contactEnergy A f u0 =
    dot (vSub (matVec A u0) f) (vSub u u0) + ((1 : K) / 2) * quadForm A (vSub u u0) := by
  unfold contactEnergy quadForm
  rw [matVec_sub, dot_sub_left, dot_sub_right, dot_sub_right, dot_sub_left, dot_sub_right, dot_sub_right]
  have h1 : dot (matVec A u0) u = dot u (matVec A u0) := dot_comm _ _
  have h2 : dot (matVec A u0) u0 = dot u0 (matVec A u0) := dot_comm _ _
  have h3 : dot u0 (matVec A u) = dot u (matVec A u0) := by
    rw [dot_matVec_sym hSym, dot_comm]
  rw [h1, h2, h3]
  have htwo : (2 : K) ≠ 0 := two_ne_zero
  grind

/-- Exact KKT energy gap theorem: for any primal-feasible `uSafe` (`C uSafe >= g`) and any KKT
    solution `(uStar, pStar)`, `1/2 |uSafe - uStar|_A^2 <= E(uSafe) - E(uStar)`. -/
theorem contact_kkt_energy_gap {n m : Nat} {A : Mat K n n} {f : Vec K n} {C : Mat K m n}
    {g : Vec K m} {uStar : Vec K n} {pStar : Vec K m}
    (hSym : IsSym A) (hKKT : IsContactKKT A f C g uStar pStar)
    {uSafe : Vec K n} (hFeas : vecGe (matVec C uSafe) g) :
    ((1 : K) / 2) * quadForm A (vSub uSafe uStar) ≤
    contactEnergy A f uSafe - contactEnergy A f uStar := by
  rw [contactEnergy_diff_identity hSym f uSafe uStar]
  have hstat : vSub (matVec A uStar) f = matVec (transpose C) pStar := by
    rw [hKKT.stationarity]
    funext i; unfold vSub vAdd; grind
  rw [hstat]
  have hct : dot (matVec (transpose C) pStar) (vSub uSafe uStar) =
      dot pStar (vSub (matVec C uSafe) (matVec C uStar)) := by
    rw [← dot_matVec_transpose C pStar (vSub uSafe uStar), matVec_sub]
  rw [hct]
  have hdecomp : dot pStar (vSub (matVec C uSafe) (matVec C uStar)) =
      dot pStar (vSub (matVec C uSafe) g) - dot pStar (vSub (matVec C uStar) g) := by
    rw [← dot_sub_right]
    congr 1
    funext i; unfold vSub; grind
  rw [hdecomp, hKKT.complementarity]
  have hnonneg : (0 : K) ≤ dot pStar (vSub (matVec C uSafe) g) :=
    dot_nonneg_of_vecNonneg hKKT.dualFeas (fun i => by unfold vSub; have := hFeas i; grind)
  grind

omit [LE K] [LT K] [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K] in
/-- Purely algebraic SPD floor dominance identity (no square roots or eigenvalues needed):
    if `A, F` are symmetric with `F` invertible (`Finv`), then for every `y`,
    `(A y)^T Finv (A y) - y^T A y = y^T (A - F) y + ((A - F) y)^T Finv ((A - F) y)`. -/
theorem spd_floor_quadratic_identity {n : Nat} (A : Mat K n n) {F Finv : Mat K n n}
    (hFsym : IsSym F) (hFinv : IsInverse F Finv) (y : Vec K n) :
    quadForm Finv (matVec A y) - quadForm A y =
    quadForm (matSub A F) y + quadForm Finv (matVec (matSub A F) y) := by
  have hFinvSym : IsSym Finv := isSym_inv hFsym hFinv
  have hAy : matVec A y = vAdd (matVec F y) (matVec (matSub A F) y) := by
    funext i; unfold vAdd; rw [matVec_matSub]; unfold vSub; grind
  have hleft : quadForm Finv (matVec A y) =
      quadForm F y + (2 : K) * quadForm (matSub A F) y + quadForm Finv (matVec (matSub A F) y) := by
    unfold quadForm
    rw [hAy, matVec_add, dot_add_left, dot_add_right, dot_add_right, hFinv.2 y]
    have h1 : dot (matVec F y) y = dot y (matVec F y) := dot_comm _ _
    have h2 : dot (matVec F y) (matVec Finv (matVec (matSub A F) y)) =
        dot y (matVec (matSub A F) y) := by
      rw [dot_matVec_sym hFinvSym, hFinv.2 y]
    have h3 : dot (matVec (matSub A F) y) y = dot y (matVec (matSub A F) y) := dot_comm _ _
    rw [h1, h2, h3]
    grind
  have hright : quadForm A y = quadForm F y + quadForm (matSub A F) y := by
    unfold quadForm
    rw [hAy, dot_add_right]
  rw [hleft, hright]
  grind

/-- Exact SPD floor inverse dominance: if `A >= F > 0` (`A - F` PSD, `A` and `F` SPD with
    inverses `Ainv`, `Finv`), then `r^T A^{-1} r <= r^T F^{-1} r` for every residual `r`. -/
theorem spd_floor_inv_dominance {n : Nat} {A Ainv F Finv : Mat K n n}
    (hAinv : IsInverse A Ainv)
    (hFSPD : IsSPD F) (hFinv : IsInverse F Finv)
    (hFloor : IsPSD (matSub A F)) (r : Vec K n) :
    quadForm Ainv r ≤ quadForm Finv r := by
  let y : Vec K n := matVec Ainv r
  have hAy : matVec A y = r := hAinv.1 r
  have hAinvQuad : quadForm Ainv r = quadForm A y := by
    unfold quadForm
    rw [hAy, dot_comm]
  have hid := spd_floor_quadratic_identity A hFSPD.1 hFinv y
  rw [hAy] at hid
  have h1 : (0 : K) ≤ quadForm (matSub A F) y := hFloor y
  have h2 : (0 : K) ≤ quadForm Finv (matVec (matSub A F) y) :=
    isPSD_of_isSPD (isSPD_inv hFSPD hFinv) _
  grind

/-- Exact Prager-Synge dual identity for ANY load `b` and ANY trial vector `v` with `r = b - A v`:
    `b^T A^{-1} b = 2 b^T v - v^T A v + r^T A^{-1} r`. -/
theorem prager_synge_complementary_identity {n : Nat} {A Ainv : Mat K n n}
    (hAsym : IsSym A) (hAinv : IsInverse A Ainv) (b v : Vec K n) :
    quadForm Ainv b =
    (2 : K) * dot b v - quadForm A v + quadForm Ainv (vSub b (matVec A v)) := by
  have hAinvSym : IsSym Ainv := isSym_inv hAsym hAinv
  unfold quadForm
  rw [matVec_sub, dot_sub_left, dot_sub_right, dot_sub_right, hAinv.2 v]
  have hcross : dot (matVec A v) (matVec Ainv b) = dot b v := by
    rw [← dot_matVec_sym hAsym, hAinv.1 b, dot_comm]
  have hbv : dot b v = dot v b := dot_comm b v
  have hAvv : dot (matVec A v) v = dot v (matVec A v) := dot_comm _ _
  grind

/-- Exact weak duality lower bound for unilateral contact:
    for any primal-feasible `u` (`C u >= g`) and any dual-feasible `p >= 0` with `b = f + C^T p`,
    `-E(u) <= 1/2 b^T A^{-1} b - g^T p`. -/
theorem contact_weak_duality {n m : Nat} {A Ainv : Mat K n n} {f : Vec K n}
    {C : Mat K m n} {g : Vec K m}
    (hASPD : IsSPD A) (hAinv : IsInverse A Ainv)
    {u : Vec K n} (hFeas : vecGe (matVec C u) g)
    {p : Vec K m} (hDual : vecNonneg p) :
    -contactEnergy A f u ≤
    ((1 : K) / 2) * quadForm Ainv (vAdd f (matVec (transpose C) p)) - dot g p := by
  let b : Vec K n := vAdd f (matVec (transpose C) p)
  let ub : Vec K n := matVec Ainv b
  have hsq : (0 : K) ≤ quadForm A (vSub u ub) := isPSD_of_isSPD hASPD _
  have hexpand : quadForm A (vSub u ub) =
      quadForm A u - (2 : K) * dot b u + quadForm Ainv b := by
    unfold quadForm
    rw [matVec_sub, dot_sub_left, dot_sub_right, dot_sub_right]
    have hAub : matVec A ub = b := hAinv.1 b
    rw [hAub]
    have h1 : dot ub (matVec A u) = dot b u := by
      rw [dot_matVec_sym hASPD.1, hAub]
    have h2 : dot u b = dot b u := dot_comm u b
    have h3 : dot ub b = dot b ub := dot_comm ub b
    grind
  have hcomp : (0 : K) ≤ dot p (vSub (matVec C u) g) :=
    dot_nonneg_of_vecNonneg hDual (fun i => by unfold vSub; have := hFeas i; grind)
  have hbu : dot b u = dot f u + dot p (matVec C u) := by
    show dot (vAdd f (matVec (transpose C) p)) u = dot f u + dot p (matVec C u)
    rw [dot_add_left, ← dot_matVec_transpose C p u]
  have hdiff : dot p (vSub (matVec C u) g) = dot p (matVec C u) - dot g p := by
    rw [dot_sub_right, dot_comm p g]
  have hhalf : (0 : K) < (1 : K) / 2 := half_pos
  have hmul : (0 : K) ≤ ((1 : K) / 2) * quadForm A (vSub u ub) :=
    OrderedRing.mul_nonneg (by grind) hsq
  unfold contactEnergy
  have h2 : (2 : K) ≠ 0 := two_ne_zero
  grind

/-- Main Theorem: Exact Truth-Free Prager-Synge Complementary-Energy Dual Certificate
    (`geode/contact.py:hold_apart / dual_bound_np`).
    For ANY SPD stiffness `A` with SPD floor `A >= F > 0`, ANY KKT optimum `(uStar, pStar)`,
    ANY primal-feasible `uSafe` (`C uSafe >= g`), ANY dual-feasible `p >= 0`, and ANY trial
    displacement `v`:
      `1/2 |uSafe - uStar|_A^2 <= E(uSafe) + 1/2 (2 b^T v - v^T A v + r^T F^{-1} r) - g^T p`
    where `b = f + C^T p` and `r = b - A v`. Zero ground-truth information is required. -/
theorem prager_synge_dual_certificate {n m : Nat} {A Ainv F Finv : Mat K n n}
    {f : Vec K n} {C : Mat K m n} {g : Vec K m}
    {uStar : Vec K n} {pStar : Vec K m}
    (hASPD : IsSPD A) (hAinv : IsInverse A Ainv)
    (hFSPD : IsSPD F) (hFinv : IsInverse F Finv)
    (hFloor : IsPSD (matSub A F))
    (hKKT : IsContactKKT A f C g uStar pStar)
    {uSafe : Vec K n} (hSafe : vecGe (matVec C uSafe) g)
    {p : Vec K m} (hDual : vecNonneg p)
    (v : Vec K n) :
    ((1 : K) / 2) * quadForm A (vSub uSafe uStar) ≤
    pragerSyngeBound A Finv f C g uSafe v p := by
  let b : Vec K n := vAdd f (matVec (transpose C) p)
  let r : Vec K n := vSub b (matVec A v)
  have h1 := contact_kkt_energy_gap hASPD.1 hKKT hSafe
  have h2 := contact_weak_duality (f := f) hASPD hAinv hKKT.primalFeas hDual
  have h3 := prager_synge_complementary_identity hASPD.1 hAinv b v
  have h4 := spd_floor_inv_dominance hAinv hFSPD hFinv hFloor r
  have hhalf : (0 : K) < (1 : K) / 2 := half_pos
  have hscale : ((1 : K) / 2) * quadForm Ainv r ≤ ((1 : K) / 2) * quadForm Finv r := by
    have hd : (0 : K) ≤ quadForm Finv r - quadForm Ainv r := by grind
    have hm : (0 : K) ≤ ((1 : K) / 2) * (quadForm Finv r - quadForm Ainv r) :=
      OrderedRing.mul_nonneg (by grind) hd
    grind
  unfold pragerSyngeBound
  dsimp only
  change ((1 : K) / 2) * quadForm A (vSub uSafe uStar) ≤
    contactEnergy A f uSafe +
      ((1 : K) / 2) * ((2 : K) * dot b v - quadForm A v + quadForm Finv r) - dot g p
  grind

/-- Exactness (zero duality gap) of the Prager-Synge certificate at the KKT optimum `(uStar, pStar)`:
    evaluating `pragerSyngeBound` at `uSafe = v = uStar` and `p = pStar` yields `0` identically. -/
theorem prager_synge_exact_at_kkt {n m : Nat} {A Finv : Mat K n n}
    {f : Vec K n} {C : Mat K m n} {g : Vec K m}
    {uStar : Vec K n} {pStar : Vec K m}
    (hKKT : IsContactKKT A f C g uStar pStar) :
    pragerSyngeBound A Finv f C g uStar uStar pStar = 0 := by
  unfold pragerSyngeBound contactEnergy
  dsimp only
  have hb : vAdd f (matVec (transpose C) pStar) = matVec A uStar := hKKT.stationarity.symm
  have hr : vSub (vAdd f (matVec (transpose C) pStar)) (matVec A uStar) = vZero := by
    rw [hb]; funext i; unfold vSub vZero; grind
  have hq0 : quadForm Finv vZero = 0 := by
    unfold quadForm; rw [matVec_zero, dot_zero_left]
  rw [hr, hq0, hb]
  have hdot : dot (matVec A uStar) uStar = quadForm A uStar := by
    unfold quadForm; rw [dot_comm]
  rw [hdot]
  have hstat_dot : quadForm A uStar - dot f uStar - dot g pStar =
      dot pStar (vSub (matVec C uStar) g) := by
    unfold quadForm
    rw [hKKT.stationarity, dot_add_right, dot_sub_right]
    rw [dot_matVec_transpose (transpose C), transpose_transpose, dot_comm (matVec C uStar) pStar]
    rw [dot_comm uStar f, dot_comm g pStar]
    grind
  have h2 : (2 : K) ≠ 0 := two_ne_zero
  have hcomp := hKKT.complementarity
  grind

/-- AL-SSN active-set Newton matrix `H_A = A + rho * C_A^T C_A` is strictly SPD for every SPD `A`,
    arbitrary active constraint matrix `C_A`, and any penalty `rho >= 0`. -/
theorem alssn_active_hessian_spd {n ma : Nat} {A : Mat K n n} (hASPD : IsSPD A)
    (CA : Mat K ma n) {rho : K} (hrho : (0 : K) ≤ rho) :
    IsSPD (matAdd A (matSmul rho (matMul (transpose CA) CA))) := by
  constructor
  · intro i j
    unfold matAdd matSmul
    have h1 := hASPD.1 i j
    have h2 : IsSym (matMul (transpose CA) (transpose (transpose CA))) :=
      isSym_gram (transpose CA)
    rw [transpose_transpose] at h2
    have h3 := h2 i j
    grind
  · intro x hx
    unfold quadForm
    rw [matVec_matAdd, matVec_matSmul, dot_add_right, dot_smul_right]
    have h1 : (0 : K) < quadForm A x := hASPD.2 x hx
    have h2 : dot x (matVec (matMul (transpose CA) CA) x) = normSq (matVec CA x) := by
      rw [matVec_matMul, dot_matVec_transpose (transpose CA), transpose_transpose]
      rfl
    have h3 : (0 : K) ≤ normSq (matVec CA x) := normSq_nonneg _
    have h4 : (0 : K) ≤ rho * normSq (matVec CA x) := OrderedRing.mul_nonneg hrho h3
    rw [h2]
    exact add_pos_of_pos_of_nonneg h1 h4

/-- Exact feasibility of radial safe-scaling (`geode/contact.py:make_safe_np`):
    when `g <= 0` (`0` is feasible), scaling `u -> s * u` with `0 <= s <= 1` that satisfies
    `s * (C u)_i >= g_i` on every violated row guarantees `C (s * u) >= g` on ALL rows. -/
theorem radial_safe_scale_feasible {n m : Nat} (C : Mat K m n) (g : Vec K m)
    (hg : vecNonpos g) (u : Vec K n) {s : K} (hs0 : (0 : K) ≤ s) (hs1 : s ≤ 1)
    (hbroken : ∀ i, matVec C u i < g i → g i ≤ s * matVec C u i) :
    vecGe (matVec C (vSmul s u)) g := by
  intro i
  rw [matVec_smul]
  unfold vSmul
  by_cases hlt : matVec C u i < g i
  · exact hbroken i hlt
  · have hge : g i ≤ matVec C u i := by grind
    cases Std.IsLinearOrder.le_total (0 : K) (matVec C u i) with
    | inl hpos =>
      have hmul : (0 : K) ≤ s * matVec C u i := OrderedRing.mul_nonneg hs0 hpos
      have hgi := hg i
      grind
    | inr hneg =>
      have h1ms : (0 : K) ≤ 1 - s := by grind
      have hneg' : (0 : K) ≤ -(matVec C u i) := by grind
      have hprod : (0 : K) ≤ (1 - s) * (-(matVec C u i)) := OrderedRing.mul_nonneg h1ms hneg'
      grind

end ContactPragerSynge

end GeodeProofs
