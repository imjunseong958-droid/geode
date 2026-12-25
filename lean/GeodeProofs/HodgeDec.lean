import GeodeProofs.Algebra

/-!
# GeodeProofs.HodgeDec

Formal verification of GEODE 0006 Discrete Exterior Calculus (DEC) De Rham exactness and
Hiptmair-Xu Hodge auxiliary-space preconditioner (`geode/fm/hodge.py`):
- Arbitrary-size 2D regular cell complex: `d_1 ∘ d_0 = 0` identically for all `nx, ny : Nat`.
- Arbitrary-size 3D regular cubic cell complex: `d_1 ∘ d_0 = 0` on all XY/XZ/YZ faces and
  `d_2 ∘ d_1 = 0` on all 3D cells for all `nx, ny, nz : Nat`.
- Hiptmair-Xu preconditioner `B_HX = D^{-1} + d_0 A_0^{-1} d_0^T` is strictly symmetric
  positive definite for any SPD diagonal smoother `D^{-1}`, SPD coarse solve `A_0^{-1}`, and
  arbitrary coboundary `d_0`.
-/

namespace GeodeProofs

open Lean.Grind

section Dec2D

variable {K : Type} [Field K]

/-- 0-cochain on a 2D regular grid of `(nx + 1) × (ny + 1)` vertices. -/
abbrev Cochain0_2D (K : Type) (nx ny : Nat) := Fin (nx + 1) → Fin (ny + 1) → K

/-- 1-cochain on a 2D regular grid: horizontal edges `ex` and vertical edges `ey`. -/
structure Cochain1_2D (K : Type) (nx ny : Nat) where
  ex : Fin nx → Fin (ny + 1) → K
  ey : Fin (nx + 1) → Fin ny → K

/-- 2-cochain on a 2D regular grid of `nx × ny` quadrilateral faces. -/
abbrev Cochain2_2D (K : Type) (nx ny : Nat) := Fin nx → Fin ny → K

/-- 2D discrete gradient `d_0 : C^0 -> C^1` matching `build_grid_complex_2d`. -/
def dec2d_d0 {nx ny : Nat} (phi : Cochain0_2D K nx ny) : Cochain1_2D K nx ny where
  ex i j := phi i.succ j - phi i.castSucc j
  ey i j := phi i j.succ - phi i j.castSucc

/-- 2D discrete curl `d_1 : C^1 -> C^2` (CCW circulation: bottom + right - top - left). -/
def dec2d_d1 {nx ny : Nat} (alpha : Cochain1_2D K nx ny) : Cochain2_2D K nx ny :=
  fun i j =>
    alpha.ex i j.castSucc + alpha.ey i.succ j - alpha.ex i j.succ - alpha.ey i.castSucc j

/-- Exact 2D De Rham cochain complex identity: `d_1 (d_0 phi) = 0` for ALL grid dimensions
    `nx, ny : Nat`, ALL 0-cochains `phi`, and EVERY face `(i, j)`. -/
theorem dec2d_d1_comp_d0_eq_zero {nx ny : Nat} (phi : Cochain0_2D K nx ny)
    (i : Fin nx) (j : Fin ny) :
    dec2d_d1 (dec2d_d0 phi) i j = 0 := by
  unfold dec2d_d1 dec2d_d0
  grind

end Dec2D

section Dec3D

variable {K : Type} [Field K]

/-- 0-cochain on a 3D regular cubic grid of `(nx + 1) × (ny + 1) × (nz + 1)` vertices. -/
abbrev Cochain0_3D (K : Type) (nx ny nz : Nat) :=
  Fin (nx + 1) → Fin (ny + 1) → Fin (nz + 1) → K

/-- 1-cochain on a 3D cubic grid: x-, y-, and z-oriented edges. -/
structure Cochain1_3D (K : Type) (nx ny nz : Nat) where
  ex : Fin nx → Fin (ny + 1) → Fin (nz + 1) → K
  ey : Fin (nx + 1) → Fin ny → Fin (nz + 1) → K
  ez : Fin (nx + 1) → Fin (ny + 1) → Fin nz → K

/-- 2-cochain on a 3D cubic grid: XY-, YZ-, and ZX-oriented faces. -/
structure Cochain2_3D (K : Type) (nx ny nz : Nat) where
  fxy : Fin nx → Fin ny → Fin (nz + 1) → K
  fyz : Fin (nx + 1) → Fin ny → Fin nz → K
  fzx : Fin nx → Fin (ny + 1) → Fin nz → K

/-- 3-cochain on a 3D cubic grid of `nx × ny × nz` voxel cells. -/
abbrev Cochain3_3D (K : Type) (nx ny nz : Nat) :=
  Fin nx → Fin ny → Fin nz → K

/-- 3D discrete gradient `d_0 : C^0 -> C^1`. -/
def dec3d_d0 {nx ny nz : Nat} (phi : Cochain0_3D K nx ny nz) : Cochain1_3D K nx ny nz where
  ex i j k := phi i.succ j k - phi i.castSucc j k
  ey i j k := phi i j.succ k - phi i j.castSucc k
  ez i j k := phi i j k.succ - phi i j k.castSucc

/-- 3D discrete curl `d_1 : C^1 -> C^2` (right-hand oriented boundary of XY, YZ, ZX faces). -/
def dec3d_d1 {nx ny nz : Nat} (a : Cochain1_3D K nx ny nz) : Cochain2_3D K nx ny nz where
  fxy i j k := a.ex i j.castSucc k + a.ey i.succ j k - a.ex i j.succ k - a.ey i.castSucc j k
  fyz i j k := a.ey i j k.castSucc + a.ez i j.succ k - a.ey i j k.succ - a.ez i j.castSucc k
  fzx i j k := a.ez i.castSucc j k + a.ex i j k.succ - a.ez i.succ j k - a.ex i j k.castSucc

/-- 3D discrete divergence `d_2 : C^2 -> C^3` (outward oriented flux through the 6 cell faces). -/
def dec3d_d2 {nx ny nz : Nat} (f : Cochain2_3D K nx ny nz) : Cochain3_3D K nx ny nz :=
  fun i j k =>
    (f.fyz i.succ j k - f.fyz i.castSucc j k) +
    (f.fzx i j.succ k - f.fzx i j.castSucc k) +
    (f.fxy i j k.succ - f.fxy i j k.castSucc)

/-- Exact 3D De Rham identity `d_1 ∘ d_0 = 0` on ALL XY, YZ, and ZX faces for every `(nx, ny, nz)`. -/
theorem dec3d_d1_comp_d0_eq_zero {nx ny nz : Nat} (phi : Cochain0_3D K nx ny nz) :
    (∀ i j k, (dec3d_d1 (dec3d_d0 phi)).fxy i j k = 0) ∧
    (∀ i j k, (dec3d_d1 (dec3d_d0 phi)).fyz i j k = 0) ∧
    (∀ i j k, (dec3d_d1 (dec3d_d0 phi)).fzx i j k = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j k; unfold dec3d_d1 dec3d_d0; grind
  · intro i j k; unfold dec3d_d1 dec3d_d0; grind
  · intro i j k; unfold dec3d_d1 dec3d_d0; grind

/-- Exact 3D De Rham identity `d_2 ∘ d_1 = 0` on ALL voxel cells for every `(nx, ny, nz)`. -/
theorem dec3d_d2_comp_d1_eq_zero {nx ny nz : Nat} (a : Cochain1_3D K nx ny nz)
    (i : Fin nx) (j : Fin ny) (k : Fin nz) :
    dec3d_d2 (dec3d_d1 a) i j k = 0 := by
  unfold dec3d_d2 dec3d_d1
  grind

end Dec3D

section HiptmairXuField

variable {K : Type} [Field K]

/-- Hiptmair-Xu Hodge auxiliary-space preconditioner `B_HX = D_inv + d0 * A0_inv * d0^T`. -/
def hiptmairXuMat {n0 n1 : Nat} (Dinv : Mat K n1 n1) (d0 : Mat K n1 n0)
    (A0inv : Mat K n0 n0) : Mat K n1 n1 :=
  matAdd Dinv (matMul d0 (matMul A0inv (transpose d0)))

/-- `B_HX` is symmetric whenever `D_inv` and `A0_inv` are symmetric. -/
theorem hiptmair_xu_sym {n0 n1 : Nat} {Dinv : Mat K n1 n1} {d0 : Mat K n1 n0}
    {A0inv : Mat K n0 n0} (hDsym : IsSym Dinv) (hAsym : IsSym A0inv) :
    IsSym (hiptmairXuMat Dinv d0 A0inv) := by
  intro i j
  rw [← dot_stdBasis_matVec (hiptmairXuMat Dinv d0 A0inv) i j,
      ← dot_stdBasis_matVec (hiptmairXuMat Dinv d0 A0inv) j i]
  unfold hiptmairXuMat
  rw [matVec_matAdd, matVec_matAdd, dot_add_right, dot_add_right]
  have h1 : dot (stdBasis i) (matVec Dinv (stdBasis j)) =
            dot (stdBasis j) (matVec Dinv (stdBasis i)) := by
    rw [dot_matVec_sym hDsym, dot_comm]
  have h2 : dot (stdBasis i) (matVec (matMul d0 (matMul A0inv (transpose d0))) (stdBasis j)) =
            dot (stdBasis j) (matVec (matMul d0 (matMul A0inv (transpose d0))) (stdBasis i)) := by
    rw [matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
    rw [dot_matVec_transpose d0, dot_matVec_transpose d0, dot_matVec_sym hAsym, dot_comm]
  rw [h1, h2]

end HiptmairXuField

section HiptmairXuOrdered

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- `B_HX` is strictly symmetric positive definite for any SPD `D_inv` and PSD `A0_inv`. -/
theorem hiptmair_xu_spd {n0 n1 : Nat} {Dinv : Mat K n1 n1} {d0 : Mat K n1 n0}
    {A0inv : Mat K n0 n0} (hDSPD : IsSPD Dinv) (hAsym : IsSym A0inv) (hAPSD : IsPSD A0inv) :
    IsSPD (hiptmairXuMat Dinv d0 A0inv) := by
  constructor
  · exact hiptmair_xu_sym hDSPD.1 hAsym
  · intro x hx
    unfold quadForm hiptmairXuMat
    rw [matVec_matAdd, dot_add_right, matVec_matMul, matVec_matMul, dot_matVec_transpose d0]
    exact add_pos_of_pos_of_nonneg (hDSPD.2 x hx) (hAPSD (matVec (transpose d0) x))

end HiptmairXuOrdered

end GeodeProofs
