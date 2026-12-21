/*
 * Geometric multigrid solver for the 2-D variable-coefficient
 * five-point elliptic operator
 *
 *     (L u)_{i,j} = c u_{i,j}
 *                   - ( a_e (u_{i+1,j}-u_{i,j}) - a_w (u_{i,j}-u_{i-1,j}) )
 *                   - ( a_n (u_{i,j+1}-u_{i,j}) - a_s (u_{i,j}-u_{i,j-1}) ),
 *
 * on a cell-centred grid with homogeneous Neumann boundary conditions
 * (zero flux through the domain boundary).  Face coefficients are stored
 * on all faces; boundary faces are zero.  This is the elliptic system
 * obtained from the semi-implicit shallow-water discretization, where
 * c = 1 and a_face = g dt^2 H_face / (dx^2 (1 + gamma dt)).
 *
 * Grid hierarchy: standard coarsening (h -> 2h), cell-centred grids.
 * Components:
 *   - smoother: red-black or lexicographic Gauss-Seidel
 *   - restriction: cell-centred full weighting (adjoint of prolongation)
 *   - prolongation: cell-centred bilinear interpolation
 *   - coarse operator: rediscretization from restricted face coefficients
 *   - coarsest solve: dense Cholesky
 *   - cycles: V, W, F
 */
#ifndef SWE2D_MG_H
#define SWE2D_MG_H

typedef enum {
    MG_CYCLE_V = 0,
    MG_CYCLE_W = 1,
    MG_CYCLE_F = 2
} mg_cycle_type;

typedef enum {
    MG_SMOOTH_RB  = 0,  /* red-black Gauss-Seidel */
    MG_SMOOTH_LEX = 1   /* lexicographic Gauss-Seidel */
} mg_smoother_type;

typedef struct {
    int nx, ny;       /* number of cells in x and y */
    double dx, dy;    /* cell sizes */
    double c;         /* zeroth-order coefficient (mass term) */
    double *u;        /* nx*ny solution / correction */
    double *rhs;      /* nx*ny right-hand side */
    double *res;      /* nx*ny residual */
    double *diag;     /* nx*ny diagonal of L */
    double *au;       /* (nx+1)*ny face coefficients, index i + (nx+1)*j */
    double *av;       /* nx*(ny+1) face coefficients, index i + nx*j */
} mg_level;

typedef struct {
    int nlevels;
    mg_level *levels;          /* levels[0] is the finest grid */
    mg_cycle_type cycle;
    mg_smoother_type smoother;
    int nu1, nu2;              /* pre- and post-smoothing sweeps */
    int verbose;
} mg_solver;

typedef struct {
    int iterations;
    int converged;
    double res0;               /* absolute L2 residual before cycles */
    double res_final;          /* absolute L2 residual after cycles */
    double rel_res0;           /* res0 / ||rhs||_2 */
    double rel_final;          /* res_final / ||rhs||_2 */
    double avg_conv_factor;    /* (rel_final/rel_res0)^(1/iterations) */
} mg_stats;

/* Create a solver hierarchy for an nx by ny cell-centred grid.
 * nx and ny should be even (ideally powers of two) so that standard
 * coarsening can reach a small coarsest grid.  Returns NULL on failure. */
mg_solver *mg_create(int nx, int ny, double dx, double dy);
void mg_free(mg_solver *s);

/* Set the face coefficients on the finest grid and build all coarse
 * operators by restriction/rediscretization.  au has size (nx+1)*ny,
 * av has size nx*(ny+1); boundary-face entries must be zero. */
void mg_set_fine_coefficients(mg_solver *s, const double *au,
                              const double *av, double c);

/* Solve L u = rhs on the finest grid.  The input values of u are used as
 * the initial guess (zero them for a cold start).  Iterates cycles until
 * ||r||_2 / ||rhs||_2 <= tol or max_iter cycles have been performed.
 * Returns the number of cycles performed. */
int mg_solve(mg_solver *s, const double *rhs, double *u,
             double tol, int max_iter, mg_stats *stats);

/* Apply the fine-grid operator: out = L_fine u. */
void mg_apply_fine(const mg_solver *s, const double *u, double *out);

/* Absolute L2 norm of the fine-grid residual for the current fine u/rhs. */
double mg_residual_norm_fine(mg_solver *s);

const char *mg_cycle_name(mg_cycle_type cycle);
const char *mg_smoother_name(mg_smoother_type smoother);

#endif /* SWE2D_MG_H */
