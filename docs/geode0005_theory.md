# GEODE 0005: one rule for every physics it covers

## 1. Every step is one least-energy problem

One implicit step of anything GEODE covers finds the `u` that makes this least:

    Φ(u) = Σ_e ψ_e(B_e u)  +  |u − ũ|²_M / 2h²  +  h D((u − u_n)/h)  −  f·u

`ψ_e` is energy stored in a strain `B_e u`, the second term is inertia, `D` what is lost on the way.

| Physics | `u` | `ψ` and `D` |
|---|---|---|
| cloth, shells, solids, rods | places and turns | stretch, bend, twist |
| rigid bodies, breaking | places and turns | glue, contact |
| plastic flow, friction | places | `D` grows as the rate itself |
| thick fluid, particles | velocities or places | bulk energy; `D` grows as the rate squared |
| pressure, several fluids | one number a cell | `(∇p)²/ρ` |
| light, sound, heat | one number a cell | `K (∇φ)² + σ φ²` |

Where a pressure is solved together with motion the problem is a saddle, `A u + Bᵀp = f`, `B u − C p = g`. Solving the
first line for `u` leaves `(C + B A⁻¹ Bᵀ) p`, positive again and of the same kind.

What is **not** an energy is flow carrying itself along (advection); that is moved with the particles or the grid, apart
from this, and what coarse cells lose of its eddies is another question, which this rule does not answer.

## 2. The exact small problem

Gather unknowns into groups. Let `U = R u` be the groups' own means (and turns), weighted by the diagonal `W` of
`K = Φ''`: with `B` the groups' free motions and `BᵀWB = 1`, `R = BᵀW`. Define

    Φ_c(U) = min { Φ(u) : R u = U }.

Making `Φ` least over everything is making it least over `u` with `R u = U`, then over `U`. So **the least point of `Φ_c`
is `R u*`**, with nothing lost, and shrinking twice is shrinking once. For `Φ = ½uᵀKu − fᵀu`:

    K_c = (R K⁻¹ Rᵀ)⁻¹ = PᵀKP,    P = K⁻¹Rᵀ K_c,    f_c = Pᵀf

and `P` is the `X` that makes `trace(XᵀKX)` least while `RX = 1`. Note `f_c`: a load has to be carried over with `Pᵀ` too.

## 3. What to learn: `P`, not the energy

Take any `X` with `RX = 1`, and `δ = X − P`. Then `Rδ = 0`, and `KP = RᵀK_c`, so `δᵀKP = (Rδ)ᵀK_c = 0` and

    XᵀKX = K_c + δᵀKδ.

- An error in `P` enters the small system **squared**. An energy written down directly, as the first form of 0005 does it, enters as it is.
- `XᵀKX` is symmetric, positive and never softer than the truth, whatever `X` is.
- `trace(XᵀKX)` is a lesson that needs no answers: the fine equations are the teacher.

## 4. Why neighbours are enough

Search for `δ` by conjugate gradients among motions without a mean (`Rδ = 0`), with `W⁻¹` for a first guess at the inverse.
Each step sees one layer of neighbours more. With `κ` the ratio of largest to smallest `vᵀKv / vᵀWv` over such `v`,

    |δ_m|_K ≤ 2 ((√κ − 1)/(√κ + 1))^m |δ_0|_K.

`κ` does not hang on how large the body is, only on what one group and its neighbours are like, so a fixed number of layers
gives a fixed error at any size. What is left of the fine answer, `u − PU`, has no mean and is found the same way.

**So the one thing to learn is a better guess at the inverse close by** (`near` in `geode/coarse/shrink.py`): any
symmetric positive map that keeps to neighbours leaves the answer right and only changes `κ`, hence how many layers it takes.

## 5. Checked on every scene

`tests/test_shrink.py` holds sections 2 and 3 up against all 20 scenes of GEODE's benchmark and three saddle problems.
Below, nothing is learned: how far the coarse answer is from the mean of the true one, in % (median over 32 random loads).

| Scene | unknowns | 0 layers | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| B1_MultiLayer_Cloth_Contact | 480 → 289 | 74 | 35 | 17 | 1.3 |
| B2_HighRes_Scaling | 501 → 289 | 40 | 7 | 1.2 | 0.05 |
| B3_Stiffness1e5_Mass1e4_Tet | 135 → 74 | 21 | 4.7 | 0.41 | 0.0012 |
| B4_Flattened_Recovery_Tet | 108 → 42 | 2.3 | 0.0014 | 1.1e-06 | 2.5e-11 |
| B5_SE3_RigidTower_Fracture | 36 → 17 | 20 | 2 | 0.089 | 0.00075 |
| B6_Coupled_RigidCloth_Dirac | 237 → 137 | 30 | 4.6 | 0.82 | 0.025 |
| B6b_Cosserat_Rod_Darboux | 75 → 29 | 44 | 13 | 6.4 | 1 |
| B8_Implicit_Fluid_Buoyancy | 198 → 150 | 71 | 66 | 50 | 6.1 |
| B9_3D_Bending_Bar_6DOF | 216 → 129 | 20 | 1.6 | 0.16 | 0.0011 |
| B10_Kirchhoff_Bending_Shell | 189 → 104 | 24 | 0.87 | 0.064 | 0.00022 |
| B11_CoarseBrick_Fluid_FSI | 136 → 51 | 33 | 4.1 | 0.69 | 0.011 |
| B12_4D_VibroAcoustic_Cavity | 90 → 45 | 30 | 2.9 | 0.9 | 0.0068 |
| B13_Multiphase_1000x_CSF | 125 → 37 | 5.5e-05 | 1e-06 | 2.8e-07 | 3.6e-07 |
| B14_iMPM_Elastoplastic_1e4 | 180 → 110 | 15 | 1.3 | 0.25 | 0.0064 |
| B15_Volumetric_VEF_Cloud_1e5 | 125 → 49 | 18 | 1.7 | 0.14 | 0.00076 |
| B16_Mesh_SSS_Curved | 112 → 38 | 12 | 1.3 | 0.19 | 0.0007 |
| B17_MultiRoom_Acoustic_Diff | 96 → 28 | 13 | 1 | 0.097 | 0.0011 |
| B18_Surface_Radiosity_DSA | 96 → 34 | 8.1 | 0.28 | 0.011 | 9.2e-06 |
| B19_Acoustic_Laplace_Pole | 96 → 28 | 18 | 1.5 | 0.16 | 0.0015 |
| B20_Cayley_Dirac_Hybrid_Port | 96 → 41 | 3.6 | 0.39 | 0.046 | 0.00053 |
| FSI, 10 times as heavy | 47 → 14 | 30 | 1.8 | 0.15 | 0.00049 |
| FSI, 100 times as heavy | 47 → 14 | 30 | 1.8 | 0.16 | 0.0013 |
| light and matter | 64 → 23 | 20 | 1.7 | 0.2 | 0.0012 |

Three need more than four layers, and are where learning has something to give: particle fluids (50% at 4), layered cloth in
contact (17%) and rods (6%).

## 6. What this does not say yet

- The scenes are small, 36 to 501 unknowns, and groups hold two to four each, so the small systems are not yet much smaller.
- The rule is for one linear step. A strongly bent body takes it again at every Newton step, with the last `P` to begin from.
- Where a body is past buckling `K` is not positive and has to be made so, as Newton's method does anyway. That is so in two scenes.
- `near` is the plain diagonal: nothing has been taught on this rule, and no speed has been measured.
- The maker in `geode/coarse/maker.py` still writes energies for blocks of solid. It has not been moved onto this rule.
