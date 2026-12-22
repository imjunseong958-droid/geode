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

Gather unknowns into groups. Let `U = R u` be the groups' own means (and turns), weighted by the blocks `W` of
`K = Φ''` on its diagonal, one a node: with `B` the groups' free motions and `BᵀWB = 1`, `R = BᵀW`. Define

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

Search for `δ` by conjugate gradients among motions without a mean (`Rδ = 0`), with a first guess `M` at the inverse that
keeps to neighbours.
Each step sees one layer of neighbours more. With `κ` the ratio of the largest to the smallest eigenvalue of `MK` on such
motions,

    |δ_m|_K ≤ 2 ((√κ − 1)/(√κ + 1))^m |δ_0|_K.

`κ` does not hang on how large the body is, only on what one group and its neighbours are like, so a fixed number of layers
gives a fixed error at any size. What is left of the fine answer, `u − PU`, has no mean and is found the same way.

Two choices follow, neither tuned to any one physics:

- **Which unknowns to put together: those tied the most.** What is hard to find close by is a cheap motion of two things
  kept in different groups that drag each other along. How tied `a` and `b` are is the largest part of the energy of moving
  one that the other can take back, the norm of `K_aa^-½ K_ab K_bb^-½`, from 0 to 1. Points and turns, solid and fluid are
  alike to it.
- **`M` is the inverse of each group by itself**, which reaches no further than `K` does.

Beside the grouping 0004 uses and the plain diagonal, `κ` goes from 133 to 10 for layered cloth in contact and from 39 to
9 for rods, with fewer coarse unknowns for the cloth (251 for 289) and more for the rods (42 for 29).

**The cheapest motions of the whole body have to be carried.** By section 3 the small system is too stiff by `δᵀKδ`. If the
body has a motion that costs next to nothing, as near buckling or when it drifts, that is also what it mostly does, and the
small system is right only when `δᵀKδ` is small beside that cost. Shifts and turns of the groups do not make up such a
motion. Put beside them in `B`, it is carried exactly. `softest` in `geode/coarse/shrink.py` finds it by a few rounds of the
small system on a random start.

So there are two things to learn, and neither can make the answer wrong, only slower to reach:

1. **the cheap motions**, which now take a dozen solves of the small system to find;
2. **a better `M`** (`near`): any symmetric positive map that keeps to neighbours. It only changes `κ`, hence the layers.

## 5. Checked on every scene

`tests/test_shrink.py` holds sections 2 and 3 up against all 20 scenes of GEODE's benchmark and three saddle problems.
Below, nothing is learned: how far the coarse answer is from the mean of the true one, in % (median over 32 random loads).

| Scene | unknowns | 0 layers | 1 | 2 | 3 | 6 | 3, no cheap motion |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1_MultiLayer_Cloth_Contact | 480 → 300 | 29 | 15 | 6 | 1 | 0.055 | 27 |
| B2_HighRes_Scaling | 501 → 321 | 18 | 2.9 | 0.63 | 0.18 | 0.0047 | 0.44 |
| B3_Stiffness1e5_Mass1e4_Tet | 135 → 100 | 7.3 | 0.47 | 0.059 | 0.0059 | 3e-06 | 0.082 |
| B4_Flattened_Recovery_Tet | 108 → 108 | 5.6e-14 | 5.6e-14 | 5.6e-14 | 5.6e-14 | 5.6e-14 | 3.8e-14 |
| B5_SE3_RigidTower_Fracture | 36 → 18 | 13 | 2.5 | 0.47 | 0.12 | 0.00092 | 0.17 |
| B6_Coupled_RigidCloth_Dirac | 237 → 155 | 16 | 2.8 | 0.75 | 0.17 | 0.003 | 0.46 |
| B6b_Cosserat_Rod_Darboux | 75 → 48 | 12 | 3.7 | 1.9 | 0.85 | 0.036 | 0.92 |
| B8_Implicit_Fluid_Buoyancy | 198 → 159 | 0.7 | 0.063 | 0.0011 | 0.00035 | 1.9e-06 | 97 |
| B9_3D_Bending_Bar_6DOF | 216 → 136 | 15 | 2.3 | 0.49 | 0.13 | 0.0014 | 0.15 |
| B10_Kirchhoff_Bending_Shell | 189 → 105 | 1.6 | 0.3 | 0.075 | 0.02 | 0.00084 | 0.026 |
| B11_CoarseBrick_Fluid_FSI | 136 → 88 | 16 | 7.5 | 1.4 | 0.37 | 0.0016 | 0.62 |
| B12_4D_VibroAcoustic_Cavity | 90 → 68 | 19 | 1.7 | 0.92 | 0.12 | 0.0039 | 0.29 |
| B13_Multiphase_1000x_CSF | 125 → 36 | 2.8 | 0.51 | 0.057 | 0.013 | 0.00019 | 0.013 |
| B14_iMPM_Elastoplastic_1e4 | 180 → 115 | 12 | 2 | 0.46 | 0.081 | 0.00074 | 0.25 |
| B15_Volumetric_VEF_Cloud_1e5 | 125 → 74 | 13 | 1.6 | 0.3 | 0.049 | 0.00022 | 0.31 |
| B16_Mesh_SSS_Curved | 112 → 86 | 11 | 1.2 | 0.41 | 0.086 | 0.00012 | 0.24 |
| B17_MultiRoom_Acoustic_Diff | 96 → 48 | 7.8 | 1.3 | 0.38 | 0.071 | 0.00061 | 0.18 |
| B18_Surface_Radiosity_DSA | 96 → 48 | 8.1 | 1.1 | 0.15 | 0.021 | 5.9e-05 | 0.033 |
| B19_Acoustic_Laplace_Pole | 96 → 50 | 11 | 2.4 | 0.51 | 0.11 | 0.0014 | 0.21 |
| B20_Cayley_Dirac_Hybrid_Port | 96 → 50 | 4.1 | 1.1 | 0.18 | 0.041 | 0.00042 | 0.049 |
| FSI, 10 times as heavy | 47 → 28 | 16 | 1.3 | 0.16 | 0.015 | 1.6e-05 | 0.22 |
| FSI, 100 times as heavy | 47 → 29 | 12 | 0.91 | 0.13 | 0.014 | 9.7e-06 | 0.2 |
| light and matter | 64 → 36 | 10 | 2.6 | 0.99 | 0.18 | 0.0021 | 0.44 |

With three layers and one cheap motion all 23 are within 1%. Without it two are not: particle fluids, and layered cloth
in contact. Both are past buckling and are held by just enough to make `K` positive (its lowest value 0.001 beside `W`).

## 6. What this does not say yet

- The scenes are small, 36 to 501 unknowns, and groups hold two to four nodes each, so the small systems are not yet much smaller.
- The random loads are as strong everywhere as each unknown is stiff; loads of a real step have not been tried apart.
- The rule is for one linear step. A strongly bent body takes it again at every Newton step, with the last `P` to begin from.
- Where a body is past buckling `K` is not positive and has to be made so, as Newton's method does anyway. That is so in three scenes, one of them only a pressure free to drift.
- Nothing has been taught on this rule, and no speed has been measured.
- The maker in `geode/coarse/maker.py` still writes energies for blocks of solid. It has not been moved onto this rule.
