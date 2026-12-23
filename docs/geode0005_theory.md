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

**`M` is held to motions without a mean.** Inside a group it is the exact inverse among those, `Z(ZᵀKZ)⁻¹Zᵀ` with `Z` all that
has none, not the plain inverse with the mean taken out afterwards. It costs the same and is up to ten times as near.

**The spread is kept short, and the kept motions are kept.** Every step sees a group further, and `K_c` would fill up. Of all
spreads no wider than two groups, the best is again a least one, column by column, but cutting short breaks something: a
motion of the whole body that cost nothing no longer costs nothing (a shell cut to one group is 25% off, and 0.1% with this put right). So besides `RX = 1` it
is asked that `X N = u_N` for those few motions `N`: the free ones, and the two cheapest of the whole body, which near
buckling or adrift are what it mostly does. All three demands are met group by group, in closed form, at every step. The
cheap motions so cost no coarse unknowns. Two, because what bends one way as a rule bends the other as easily.

**How far off one is can be told without the truth**, from what the answer leaves over (`Shrunk.off`).

**Shrinking twice is shrinking once**, so the rule is used over and over (`ladder`).

**What a flow carries** gives as much as it takes: `A = S + C`, `S` positive, `C = −Cᵀ`, and no energy has `A` for its second
derivative. The sum of an energy and its conjugate has (Brezis, Ekeland and Nayroles): it is nought, and least, at the answer.
Its second derivative is `S + CᵀS⁻¹C = AᵀS⁻¹A`, symmetric and positive. With the diagonal for `S` it stays sparse and has the
same answer (`flowing`). The layers it takes grow with the cells crossed in a step, as they should.

## 5. Checked on every scene

`tests/test_shrink.py` and `tests/test_school.py` hold the rule to all of this. How far the small system's answers are from the
true means, in %, median over 32 random loads, spreads no wider than two groups, nothing learned:

| Scene | unknowns | 0 steps | 1 | 2 | 3 | 4 | 4, cheap motions let go |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1_MultiLayer_Cloth_Contact | 480 → 258 | 84 | 7 | 3.3 | 1.5 | 0.95 | 12 |
| B2_HighRes_Scaling | 501 → 276 | 32 | 4.2 | 1.2 | 0.36 | 0.18 | 0.25 |
| B3_Stiffness1e5_Mass1e4_Tet | 135 → 92 | 16 | 0.56 | 0.12 | 0.024 | 0.0027 | 0.005 |
| B4_Flattened_Recovery_Tet | 108 → 108 | 4e-14 | 4e-14 | 4e-14 | 4e-14 | 4e-14 | 4e-14 |
| B5_SE3_RigidTower_Fracture | 36 → 15 | 22 | 2.1 | 0.47 | 0.065 | 0.017 | 0.025 |
| B6_Coupled_RigidCloth_Dirac | 237 → 131 | 22 | 4.1 | 1.2 | 0.41 | 0.16 | 0.18 |
| B6b_Cosserat_Rod_Darboux | 75 → 42 | 14 | 2.2 | 0.41 | 0.45 | 0.53 | 1.5 |
| B8_Implicit_Fluid_Buoyancy | 198 → 150 | 1e+02 | 6.8 | 2 | 0.0085 | 0.0004 | 61 |
| B9_3D_Bending_Bar_6DOF | 216 → 116 | 16 | 2.6 | 0.63 | 0.19 | 0.13 | 0.13 |
| B10_Kirchhoff_Bending_Shell | 189 → 93 | 1.7 | 0.31 | 0.078 | 0.028 | 0.011 | 0.012 |
| B11_CoarseBrick_Fluid_FSI | 136 → 60 | 23 | 2.7 | 0.69 | 0.16 | 0.11 | 0.11 |
| B12_4D_VibroAcoustic_Cavity | 90 → 52 | 22 | 0.98 | 0.14 | 0.024 | 0.0067 | 0.0067 |
| B13_Multiphase_1000x_CSF | 125 → 36 | 2.8 | 0.17 | 0.046 | 0.019 | 0.012 | 0.021 |
| B14_iMPM_Elastoplastic_1e4 | 180 → 98 | 16 | 2 | 0.59 | 0.17 | 0.069 | 0.088 |
| B15_Volumetric_VEF_Cloud_1e5 | 125 → 37 | 20 | 3.2 | 0.73 | 0.27 | 0.24 | 0.25 |
| B16_Mesh_SSS_Curved | 112 → 78 | 12 | 2.1 | 0.67 | 0.19 | 0.057 | 0.061 |
| B17_MultiRoom_Acoustic_Diff | 96 → 24 | 10 | 1.6 | 0.54 | 0.19 | 0.14 | 0.17 |
| B18_Surface_Radiosity_DSA | 96 → 24 | 8.7 | 1.1 | 0.17 | 0.031 | 0.029 | 0.029 |
| B19_Acoustic_Laplace_Pole | 96 → 25 | 17 | 2.6 | 0.67 | 0.2 | 0.16 | 0.26 |
| B20_Cayley_Dirac_Hybrid_Port | 96 → 28 | 4.4 | 0.49 | 0.11 | 0.033 | 0.017 | 0.017 |
| FSI, 10 times as heavy | 47 → 17 | 25 | 3.7 | 0.71 | 0.17 | 0.062 | 0.075 |
| FSI, 100 times as heavy | 47 → 16 | 23 | 2.8 | 0.81 | 0.15 | 0.057 | 0.072 |
| light and matter | 64 → 21 | 20 | 3.5 | 1.2 | 0.43 | 0.41 | 0.4 |

And on eight systems of each field drawn at random (`geode/coarse/fields.py`), sizes, materials and contrasts all varied:

| Field | 1 step | 2 | 3 | 4 | 4, the worst of eight |
|---|---:|---:|---:|---:|---:|
| bending bars | 6 | 2.3 | 1 | 0.58 | 2.1 |
| cloth on bodies | 3.7 | 1.2 | 0.42 | 0.12 | 0.24 |
| cloth | 2 | 0.55 | 0.14 | 0.09 | 2.7 |
| flow | 2.3 | 0.37 | 0.055 | 0.014 | 0.74 |
| layered cloth | 3.8 | 1.6 | 0.57 | 0.23 | 1.6 |
| light and matter | 3.8 | 0.88 | 0.38 | 0.31 | 0.36 |
| light between surfaces | 1.1 | 0.16 | 0.041 | 0.028 | 0.32 |
| light in clouds | 3.3 | 0.86 | 0.47 | 0.4 | 1.2 |
| light through ports | 0.58 | 0.13 | 0.041 | 0.02 | 0.12 |
| light under surfaces | 1.1 | 0.33 | 0.069 | 0.012 | 0.11 |
| particle fluids | 0.001 | 0.00053 | 0.00025 | 3.8e-05 | 0.0095 |
| plastic flow | 2.3 | 0.64 | 0.15 | 0.052 | 0.13 |
| pressure | 0.42 | 0.1 | 0.044 | 0.033 | 0.33 |
| rigid bodies | 1.7 | 0.4 | 0.12 | 0.024 | 0.3 |
| rods | 3.7 | 0.75 | 0.22 | 0.17 | 22 |
| shells | 0.53 | 0.11 | 0.034 | 0.014 | 0.66 |
| solids | 0.024 | 0.00023 | 4.8e-06 | 3.9e-06 | 0.055 |
| sound and solids | 1.3 | 0.29 | 0.032 | 0.012 | 0.13 |
| sound in rooms | 2.1 | 0.59 | 0.2 | 0.14 | 0.22 |
| water and solids | 3.5 | 0.68 | 0.27 | 0.13 | 0.24 |
| water as one with solids | 3.2 | 0.82 | 0.22 | 0.13 | 0.2 |

The bad one is a rod with half a dozen motions that cost next to nothing. With spreads of three groups the worst rod tried
goes from 19% to 4%, the others below 0.2%.

## 6. What is left to learn, and what is not

`geode/coarse/guide.py` is a network for this rule: it reads how the groups are tied and what is left over, and says how far
to go in each part at each step. Each step then goes to the lowest point that way, so with any weights the energy falls, and
with none it is the rule. It is taught on every field at once by the energy itself (`python -m geode.coarse.school`).

How much it can gain is known beforehand, by giving each scene the best weights there are: **two steps then do what the rule
does in three**, no more. The network itself takes longer than a step (on a processor 2.8 ms, against 0.4 ms). So for finding
`P`, a step more of the rule is the better buy, and every report says so or otherwise, with the times measured. The rule has
left nothing there worth learning.

What the rule cannot give is what has to be known *without going back to the fine mesh*:

1. how the small system changes as a body bends far, folds or yields. The rule takes the fine `K` anew at every Newton step;
   the maker for solids (`geode/coarse/maker.py`) reads a body once and never goes back;
2. what eddies smaller than the grid do to the flow.

## 7. What touches

`geode/coarse/contact.py`. Two pieces of surface that may meet in a step, a corner and a triangle or two edges, have a
closest pair of points, and `n` from one to the other. For every node `i` of the one and `j` of the other `n·(x_i − x_j) ≥ d > 0`.
Ask that it stays so, `n·(x_i + u_i − x_j − u_j) ≥ min(thickness, d − d²/1000 thickness)`. This holds at the start and at the end, and is
linear in between, so **a plane parts the two all through the step**. What is further apart than `reach` cannot meet if no node
goes as far as `reach/2`; if one does, the step is taken again with a longer look, and at last cut short. The step is then

    min ½uᵀKu − fᵀu   while   C u ≥ g,   g ≤ 0,

- **One answer.** It is the point nearest `K⁻¹f`, in energy, of a convex set. So `|u(f) − u(f')|_K ≤ |K⁻¹(f − f')|_K`: a little
  other force, a little other answer, however the contacts change. The pushes `p ≥ 0` themselves need not be unique.
- **Always safe.** `u = 0` is allowed, so any `u` drawn back towards it is allowed at some point on the way.
- **A bound that needs no truth.** For any allowed `u` and any `p ≥ 0`, with `b = f + Cᵀp`,

      ½|u − u*|²_K ≤ E(u) + ½ bᵀK⁻¹b − gᵀp,    bᵀK⁻¹b ≤ 2bᵀv − vᵀKv + rᵀ(M/h²)⁻¹r,   r = b − Kv, any v.

  The last needs `K ≥ M/h²`. So each element's part of `K` has its negative eigenvalues taken out on its own; without that,
  crumpled cloth breaks it. A step goes on until the bound is below 1% of a free step. Guessed pushes, by a network or from the last step, may then be as wrong as they like: it costs time
  and never the answer.

Contacts put into `K` would ask for a new small system each time the pushes change, about nine times a step, and each takes
longer than the large system does. But only the pushes change. `u = K⁻¹f + K⁻¹Cᵀp`, and all that is left is

    p ≥ 0,   (C K⁻¹ Cᵀ) p ≥ g − C K⁻¹f,   nothing pushed where there is room,

as large as what touches. `K⁻¹` comes from the small system, sharpened on `K`, and that one is kept from step to step until it
serves badly. Rows come in as they are found broken, the worst at each place first, which leaves a fifth of the forces to answer.

Falls of 60 steps onto a ball, a floor and itself, seen at 8 moments in each step: no crossing.

| | unknowns | times the pushes are found, a step | worst bound |
|---|---|---|---|
| two layers | 384 | 2.8 | 0.95% |
| two layers, 25 times as stiff | 384 | 2.5 | 0.93% |
| one layer | 363 | 2.2 | 0.97% |

Time for a step, two layers, one thread of a processor, seconds:

| unknowns | small system | large system (dense Cholesky) |
|---|---|---|
| 384 | 0.26 | 0.06 |
| 1,350 | 1.8 | 0.48 |
| 4,374 | 8.6 | 3.2 |

The small one is **slower** at these sizes. Nothing here has been timed on a GPU.

## 8. What this does not say yet

- The systems are small, 36 to 501 unknowns, and a small one has about half the unknowns of the large; `ladder` goes on from there.
- Random loads, as strong everywhere as each unknown is stiff; loads of a real step have not been tried apart.
- What touches has no friction yet. With it the step is no least-energy problem any more and need not have one answer.
- Each step is one Newton step of the stretch and bend; contact is exact within it, the material is not.
- It is surfaces that do not cross. A solid softer than its own weight can still turn inside out, if its material lets it.
- Rods and rigid bodies turn, and are not held apart yet. The largest cloth tried has 4,374 unknowns, a garment ten times that or more.
- Where a body is past buckling `K` is not positive and is held by just enough, as Newton's method does anyway.
- Nothing has been timed on a GPU, and nothing taught for longer than a minute.
- Turbulence is not in it. The recent claims of blow-up in the Navier-Stokes equations (OpenAI's with a force made to measure,
  Alpöge and Buckmaster's without) await independent checking
  ([Newton, Gibbon and Sreenivasan](https://arxiv.org/abs/2612.09131)), and hold no scheme or closure to take over.
