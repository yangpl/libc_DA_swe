# swe2d_multigrid

A C11 implementation of a geometric multigrid (GMG) solver for the 2-D
shallow water equations (SWE) on a staggered MAC grid.  The free-surface
equation is solved with cell-centred multigrid; a matrix-free
diagonal-preconditioned conjugate gradient (CG) solver is included as a
reference.

## Governing equations

The solver advances the free-surface elevation `z`, still-water depth `h`
and depth-averaged velocities `(u, v)`:

```
z_t + (H u)_x + (H v)_y = 0
u_t + (u.grad) u - f v + gamma u + g z_x = 0
v_t + (u.grad) v + f u + gamma v + g z_y = 0
```

where `H = h + z` is the total water depth, `g` is gravity, `f` is the
Coriolis parameter and `gamma` is a linear bottom-friction coefficient.

The discretisation is a Casulli-type semi-implicit scheme:

```
u^{n+1} = alpha (F_u + f dt F_v) - alpha g dt/dx (z^{n+1}_i - z^{n+1}_{i-1})
v^{n+1} = alpha (F_v - f dt F_u) - alpha g dt/dy (z^{n+1}_j - z^{n+1}_{j-1})
z^{n+1} = z^n - dt div(H u^{n+1})
```

with `alpha = 1 / (1 + gamma dt)`.  `F_u, F_v` are the advected (or old)
face velocities, and `H` on faces is evaluated from the old free surface.
Eliminating the velocities gives the symmetric positive-definite elliptic
system for the new free surface:

```
(I - div(a grad)) z^{n+1} = rhs
a_x = g dt^2 H_u alpha / dx^2
a_y = g dt^2 H_v alpha / dy^2
```

The domain is a closed rectangular basin: normal velocities on the four
boundary faces are zero, which gives homogeneous Neumann conditions
(zero normal flux) for the elliptic problem.  This also makes the discrete
volume `sum(z) dx dy` conserved up to the elliptic solver tolerance.

## Grid layout

- `z`, `h`, `rhs`: cell centres `(i + 1/2, j + 1/2)`, size `nx * ny`.
- `u`: vertical faces `x = i dx`, `y = (j + 1/2) dy`, size `(nx + 1) * ny`.
- `v`: horizontal faces `x = (i + 1/2) dx`, `y = j dy`, size `nx * (ny + 1)`.

Advection is semi-Lagrangian with bilinear interpolation and a configurable
number of backward-trajectory substeps (`--advection 0` disables advection
and uses the old velocities directly).

## Geometric multigrid

The fine-grid operator is the five-point variable-coefficient operator

```
(L u)_{i,j} = c u_{i,j}
              - (a_e (u_{i+1,j} - u_{i,j}) - a_w (u_{i,j} - u_{i-1,j}))
              - (a_n (u_{i,j+1} - u_{i,j}) - a_s (u_{i,j} - u_{i,j-1}))
```

with `c = 1` for the SWE system and zero face coefficients on the domain
boundary.  The multigrid components are:

- **Grid hierarchy**: cell-centred standard coarsening (`h -> 2h`) while
  both dimensions are even and greater than 4.  Powers of two are
  recommended; the coarsest grid must have at most 64 unknowns.
- **Smoothers**: red-black Gauss-Seidel (default) or lexicographic
  Gauss-Seidel, with `nu1` pre- and `nu2` post-smoothing sweeps (default 2
  each).  Post-smoothing visits points in reverse order.
- **Restriction**: cell-centred full weighting (`R = (1/4) P^T`), using the
  1-D weights `[1/8, 3/8, 3/8, 1/8]` with Neumann mirror clamping at the
  boundary.
- **Prolongation**: cell-centred bilinear interpolation with weights
  `[3/4, 1/4]`.
- **Coarse operators**: rediscretised from averaged fine face coefficients.
  The face average contributes `1/2` and the `dx_f^2 / dx_c^2 = 1/4`
  scaling gives a net `1/8` factor on the sum of two fine faces.
- **Coarsest solve**: dense Cholesky factorisation (the coarsest grid has
  at most 64 unknowns).
- **Cycles**: V, W and F cycles.
- **Stopping criterion**: `||r||_2 / ||rhs||_2 <= tol`, with the previous
  free surface used as the initial guess.

## Files

- `mg.h`, `mg.c`: reusable cell-centred geometric multigrid solver for
  `L u = c u - div(a grad u)` with homogeneous Neumann boundaries.
- `swe.h`, `swe.c`: semi-implicit staggered-grid SWE solver using either
  GMG or matrix-free Jacobi-PCG.
- `tests.c`: validation suite.
- `main.c`: `swe_gmg` command-line program (`sim` and `bench` modes).
- `scripts/plot_results.py`: reproducible plotting script; runs `swe_gmg`
  and writes the figures in `figures/`.
- `figures/`: generated plots embedded below.
- `Makefile`: build, test, sanitizer and plot targets.

## Build and run

Requires a C11 compiler and `make`; the only library dependency is `-lm`.

```bash
make                 # build swe_gmg and tests
make test            # run the validation suite
make asan            # build with ASAN/UBSAN and run the tests
make plots           # regenerate figures/ (needs python3, numpy, matplotlib)
```

Run a simulation:

```bash
./swe_gmg sim --nx 64 --ny 64 --steps 20
./swe_gmg sim --nx 64 --ny 64 --solver mg --cycle w --smoother lex --steps 20
./swe_gmg sim --nx 64 --ny 64 --steps 20 --out fields.dat
```

Run a comparison of V/W/F cycles and Jacobi-PCG:

```bash
./swe_gmg bench --nx 128 --ny 128 --dt 100 --steps 5
```

Common options include `--nx --ny --dx --dy --dt --h0 --amp --sigma --gamma
--f --advection --sl-substeps --tol --maxiter --nu1 --nu2`; `sim` also
accepts `--solver mg|cg`, `--cycle v|w|f`, `--smoother rb|lex`, `--out FILE`
and `--quiet`.  Output fields are written with columns `x y z u_cell v_cell`,
where the cell velocities are averages of the adjacent face velocities.

## Modelling results

The figures below are generated from actual `swe_gmg` runs by
`scripts/plot_results.py` (`make plots`).  Unless noted otherwise they use
the default GMG V-cycle with `tol = 1e-10`.

### Free-surface evolution

![Free-surface evolution for a closed-basin Gaussian bump](figures/free_surface_evolution.png)

Free-surface elevation `z` at `t = 0, 100, 200, 400 s` for a `128 x 128`
grid with `dx = dy = 100 m`, `dt = 10 s`, `h0 = 10 m`, initial Gaussian
amplitude `0.5 m` and default width `sigma = Lx/10 = 1280 m`.  The colour
scale is shared and symmetric around zero (`[-0.5, 0.5] m`).  The bump
disperses into outward-propagating waves in the closed basin.

### Profiles and solver diagnostics

![Centreline profiles and simulation diagnostics](figures/simulation_diagnostics.png)

Left: free-surface profiles along the centre row `y = 6.35 km` at the same
four times.  Right: relative mass drift and elliptic relative residual for
every time step of the 40-step run.  The GMG V-cycle converged in 6
iterations per step; the maximum relative mass drift was `1.11e-11` and the
final drift was `1.57e-12`.

### Multigrid scalability

![GMG versus Jacobi-PCG iteration counts](figures/benchmark_iterations.png)

Average elliptic iterations per step for GMG V/W/F cycles and Jacobi-PCG
(`tol = 1e-10`, 5 time steps per configuration).  Left: grid refinement on a
fixed `12.8 km x 12.8 km` domain with `dt = 100 s` (`32x32` through
`256x256`).  GMG iteration counts stay nearly constant (`7.8-12.4`) while
Jacobi-PCG grows from `55` to `455`.  Right: time-step sensitivity on a
fixed `128 x 128` grid (`dx = dy = 100 m`) for `dt = 10, 25, 50, 100, 200 s`.
At small `dt` the elliptic operator is near the identity and CG needs only
`15.8` iterations, but its iteration count rises to `271.6` at `dt = 200 s`
while GMG stays between `6` and `13.4` iterations.

### GMG vs Jacobi-PCG comparison

![GMG versus Jacobi-PCG on the 128 x 128 Gaussian-bump run](figures/gmg_vs_cg_comparison.png)

Head-to-head comparison on the same 40-step, `128 x 128` Gaussian-bump run
as above (`dx = dy = 100 m`, `dt = 10 s`, `tol = 1e-10`, CG allowed up to
2000 iterations per step):

- **Iterations**: GMG V-cycle used 6 iterations at every step; Jacobi-PCG
  needed 14-26 iterations per step (maximum 26).
- **Mass conservation**: final relative mass drift was `1.57e-12` for GMG
  and `8.37e-10` for CG (about 530 times larger for CG, though still below
  `1e-9`).
- **Solution agreement**: at `t = 400 s`, the fields agree to
  `max |z_GMG - z_CG| = 7.34e-11 m` (relative L2 `8.32e-10`),
  `max |u_GMG - u_CG| = 8.61e-11 m/s`, and
  `max |v_GMG - v_CG| = 8.61e-11 m/s`.

Left: difference between the final free-surface fields (colour scale in
metres, centred on zero).  Middle: elliptic iterations per time step.
Right: relative mass drift over time.  The two solvers produce the same
physical solution; GMG reaches it with fewer iterations and smaller mass
drift, and its iteration count stays constant through the run while CG's
grows as the flow evolves.  Across the wider parameter sweep in
`figures/benchmark_iterations.png`, GMG is grid-independent (`7.8-12.4`
iterations from `32x32` to `256x256` at `dt = 100 s`) while Jacobi-PCG
grows from `55.0` to `455.4` iterations.

## Validation results

The test suite performs 68 checks.  Representative results on this machine:

- **Manufactured solutions** (constant and variable coefficient): second-order
  spatial convergence, observed order 1.99-2.00; GMG converges in 15-16
  iterations with average reduction factor about 0.17.
- **Grid independence** (variable-coefficient operator, `tol = 1e-10`):

  ```
  grid     V-cycle   W-cycle   F-cycle   Jacobi-PCG
   32x32      13        10        10        108
   64x64      14         9         9        216
  128x128     14         9         9        432
  256x256     14         9         9        857
  ```

  GMG iteration counts are essentially grid-independent while CG grows
  proportionally to the grid size.
- **Seiche temporal convergence** (backward Euler): first-order in `dt`,
  observed orders 0.93-1.01 for `z` and `u`.
- **Seiche spatial convergence** (Richardson-extrapolated in time to remove
  the first-order temporal error): second-order in `h`, observed order 1.99
  for the free surface.
- **Closed-basin Gaussian bump**: GMG converged every step with at most 8
  iterations versus 31 for CG; relative mass drift `4.6e-13` (GMG) versus
  `3.1e-11` (CG); the GMG and CG fields agree to about `2.5e-12`; symmetry
  error is `6.4e-14`.
- **Sanitizers**: the full suite passes with AddressSanitizer and
  UndefinedBehaviorSanitizer enabled and leak detection on.

Benchmark example (`128x128`, 5 steps, `tol = 1e-10`, `dt = 100`):

```
method          time[s]   avg_iter   max_iter       conv    massdrift    max_drift
GMG V-cycle      0.0629       12.4         13          1    4.180e-14    5.645e-14
GMG W-cycle      0.0559        8.2          9          1    7.057e-15    8.504e-15
GMG F-cycle      0.0504        8.2          9          1    1.212e-14    1.285e-14
Jacobi-PCG       0.1383      226.2        229          1    5.102e-14    5.102e-14
```

Iteration counts are the meaningful comparison; absolute wall-clock times
are machine-dependent.  At very small `dt` the elliptic operator is close to
the identity and CG can be faster in wall time even though GMG needs far
fewer iterations (for example at `128x128`, `dt = 10`: all MG cycles need 6
iterations, CG needs about 16).  GMG's advantage grows as `dt` increases and
the elliptic system becomes stiffer.

## Limitations

- The multigrid hierarchy uses standard coarsening and requires dimensions
  that remain even down to a grid of at most 64 unknowns.  Powers of two
  (for example `32x32` through `1024x1024`) are the intended use; some
  non-power-of-two even sizes work, but the coarsest-grid limit can reject
  them.
- The smoother is point Gauss-Seidel, which is effective for the isotropic
  or moderately varying coefficients here but is not designed for strongly
  anisotropic coefficients or stretched grids.
- The elliptic coefficients use the total depth from the old free surface;
  the pressure/free-surface coupling is linearised per step.  Time
  integration is first-order backward Euler.
- Only closed rectangular basins with flat bottom and zero normal flow are
  implemented.  There are no open boundaries, tides, wind forcing, wetting
  and drying, or non-uniform bathymetry inputs beyond the initial depth
  array in the API.
- The semi-Lagrangian advection uses bilinear interpolation and clamps
  trajectories at the domain boundary.
- The coarsest Cholesky solve is dense and cubic in the number of coarsest
  unknowns, which is why the coarsest grid is capped at 64 unknowns.
