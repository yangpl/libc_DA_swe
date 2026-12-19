# libc_DA_swe

Data assimilation with the shallow-water equations (SWE) and related
reference material: C/Python twin experiments comparing ensemble Kalman filters,
4D-Var, 4D-EnVar, analytic 4D-EnVar, and adjoint generation, along with
multigrid demos/notes, neural-operator reference code, and papers.

## Directory overview

### Shallow-water data-assimilation experiments

| Directory | Description |
|---|---|
| [`swe2d_enkf/`](swe2d_enkf/) | Standalone C twin experiment comparing stochastic EnKF and deterministic EnSRF (square-root filter in ensemble subspace) for 2-D SWE, with plotting and `theory.tex/pdf` notes. |
| [`swe2d_4dvar_lbfgs/`](swe2d_4dvar_lbfgs/) | Strong-constraint 4D-Var twin experiment with C forward model, manual discrete adjoint, binomial checkpointing, and SciPy L-BFGS-B optimization. See `readme.md`. |
| [`swe2d_4dvar_checkpointing/`](swe2d_4dvar_checkpointing/) | Variant of the checkpointed 4D-Var experiment focused on binomial checkpoint scheduling. See `readme.md`. |
| [`swe2d_4dvar_tapenade/`](swe2d_4dvar_tapenade/) | Tapenade-generated discrete adjoint for the 4D-Var problem with native binomial checkpointing; includes adjoint-generation scripts and `RESULTS.md`. See `README.md`. |
| [`swe2d_4denvar/`](swe2d_4denvar/) | Standalone adjoint-free, fixed-ensemble strong-constraint 4D-EnVar: C nonlinear forward model, Python ensemble construction, and Cholesky/CG solvers in ensemble or observation space. See `README.md`, `RESULTS.md`. |
| [`swe2d_a4denvar/`](swe2d_a4denvar/) | Analytic 4D-EnVar (A-4DEnVar): explicit ensemble-space and observation-space closed-form solutions of the same 4D-EnVar quadratic, with exact agreement checks against `swe2d_4denvar`. See `README.md`, `RESULTS.md`. |

Each of the modern `swe2d_*` project directories is self-contained and provides a
`run.sh`, `Makefile`, `requirements.txt`, `tests/`, and saved experiment output
directories (e.g. `*_output*/`, `var_output*/`).

### Shallow-water forward models / multigrid building blocks

| Directory | Description |
|---|---|
| [`swe2d_explicit_time_stepping/`](swe2d_explicit_time_stepping/) | 2-D SWE forward solver with explicit time stepping (`main.c`, `swe.h`, `Discretization.pdf`). |
| [`swe2d_semi_implicit/`](swe2d_semi_implicit/) | 2-D SWE solver using semi-implicit time stepping, CSR sparse matrix assembly, and conjugate-gradient solve (`Acsr.c`, `solve_cg.c`); references in `references/`. |
| [`demo_gmg/`](demo_gmg/) | 1-D geometric multigrid demo solving the Poisson equation `-u'' = f` with V-, W-, and F-cycles. |
| [`FAS_multigrid/`](FAS_multigrid/) | Full Approximation Scheme (FAS) multigrid for a nonlinear problem, with notes in `fas_mg.tex/pdf`. |

### Other assimilation / learning code and notes

| Directory | Description |
|---|---|
| [`lorenz96_enkf/`](lorenz96_enkf/) | EnKF vs. LETKF twin experiment for the 40-variable Lorenz-96 model with Gaspari–Cohn localization; see `README.md`. |
| [`MgNO-main/`](MgNO-main/) | Vendored official code for **MgNO: Efficient Parameterization of Linear Operators via Multigrid** (ICLR 2024), including Darcy, Navier–Stokes, Helmholtz, and pipe-flow benchmarks. See `MgNO-main/README.md`. |
| [`note_swe_adjoint/`](note_swe_adjoint/) | LaTeX notes (Chinese): `swe.pdf` on shallow-water adjoints and `doc_4dvar.pdf` on 4D-Var, incremental 4D-Var, 4D-EnVar, and analytic 4D-EnVar. |
| [`test_mgno/`](test_mgno/) | Feasibility test of an MgNO surrogate for 2-D SWE: adapted 3-channel non-periodic MgNO, C-generated training data, rollout validation, and a small 4D-EnVar comparison against the exact C model. Paper in `main.tex`/`main.pdf`; see `README.md`, `RESULTS.md`. |

### Root files

| File | Description |
|---|---|
| `Fourier_Neural_Operator_DA.txt` | Brief Chinese notes summarizing Fourier Neural Operators (FNO) and their use as PDE surrogates. |
| `Dazzi_2024_PINN_SWE.pdf` | Reference paper: PINN for shallow-water equations (2024). |
| `He_2024_MgNO.pdf` | Reference paper: MgNO, multigrid-based neural operator (ICLR 2024). |
| `Hu_2025_Spheric_multigrid.pdf` | Reference paper: spherical multigrid (2025). |

## Typical workflow

Most `swe2d_*` experiments follow the same pattern:

```bash
cd swe2d_4dvar_tapenade   # or swe2d_4denvar, swe2d_a4denvar, ...
python3 -m pip install -r requirements.txt
bash run.sh               # build, test, assimilate, forecast, and plot
```

See each project's own README/readme for dependencies, options, output files,
and validation results.
