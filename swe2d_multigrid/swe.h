/*
 * Semi-implicit shallow-water solver on a staggered (MAC) grid with a
 * geometric multigrid solver for the free-surface elliptic equation.
 *
 * Variables:
 *   z[i,j]  free-surface elevation, cell centres (i+1/2, j+1/2)
 *   u[i,j]  x-velocity on vertical faces x = i*dx, y = (j+1/2)*dy
 *   v[i,j]  y-velocity on horizontal faces x = (i+1/2)*dx, y = j*dy
 *   h[i,j]  still-water depth, cell centres
 *
 * Discretisation (Casulli-type semi-implicit):
 *   u^{n+1} = alpha (F_u + f dt F_v) - alpha g dt/dx (z^{n+1}_i - z^{n+1}_{i-1})
 *   v^{n+1} = alpha (F_v - f dt F_u) - alpha g dt/dy (z^{n+1}_j - z^{n+1}_{j-1})
 *   z^{n+1} = z^n - dt div(H u^{n+1})
 * with alpha = 1/(1 + gamma dt) and H evaluated from the old free surface.
 * Eliminating the velocities gives the SPD system
 *
 *   (I - div(a grad)) z^{n+1} = rhs,
 *   a = g dt^2 H alpha / dx^2  (x)  and  g dt^2 H alpha / dy^2 (y),
 *
 * solved either with geometric multigrid (mg.h/mg.c) or matrix-free CG.
 */
#ifndef SWE2D_SWE_H
#define SWE2D_SWE_H

#include "mg.h"

typedef enum {
    SWE_SOLVER_GMG = 0,
    SWE_SOLVER_CG  = 1
} swe_solver_type;

typedef struct {
    int nx, ny;
    double dx, dy;
    double dt;
    double g;          /* gravity */
    double gamma;      /* linear bottom friction */
    double f;          /* Coriolis parameter */

    /* Fields */
    double *h;         /* still-water depth, nx*ny */
    double *z, *znew;  /* free-surface elevation, nx*ny */
    double *u, *unew;  /* x-velocity, (nx+1)*ny */
    double *v, *vnew;  /* y-velocity, nx*(ny+1) */

    /* Work arrays */
    double *Fu, *Fv;   /* advected (or old) velocities on faces */
    double *Hu, *Hv;   /* total depth on faces, h + z */
    double *au, *av;   /* elliptic face coefficients */
    double *diag;      /* diagonal of the elliptic matrix */
    double *ustar, *vstar;
    double *rhs;

    mg_solver *mg;
    mg_stats last_stats;

    /* Options */
    int advection;       /* 0 = none, 1 = semi-Lagrangian */
    int sl_substeps;     /* substeps for backward trajectory */
    swe_solver_type solver;
    double tol;
    int max_iter;
    int verbose;
} swe;

/* Create solver.  nx, ny should be even (powers of two recommended) so
 * that the multigrid hierarchy can coarsen.  Returns NULL on failure. */
swe *swe_create(int nx, int ny, double dx, double dy, double dt, double g);
void swe_free(swe *s);

void swe_set_flat_bottom(swe *s, double h0);
/* Gaussian free-surface bump centred in the domain, zero velocity. */
void swe_set_initial_gaussian(swe *s, double amp, double sigma);
/* Linear standing-wave initial condition for flat bottom depth H0. */
void swe_set_initial_seiche(swe *s, double amp, int mx, int my, double H0);

/* Build face depths, advected velocities, ustar/vstar, rhs and the
 * elliptic coefficients for the current state. */
void swe_build_system(swe *s);

/* Advance one time step.  Returns the number of iterations used by the
 * elliptic solver (or -1 on failure).  Statistics are stored in
 * s->last_stats. */
int swe_step(swe *s);

/* Total volume  sum(z)*dx*dy (conserved in a closed basin). */
double swe_total_mass(const swe *s);

/* Exact solution of the linear SWE on a flat bottom of depth H0 in a
 * closed rectangular basin for the standing wave mode (mx, my). */
void swe_exact_seiche(const swe *s, double t, double amp, int mx, int my,
                      double H0, double *zex, double *uex, double *vex);

#endif /* SWE2D_SWE_H */
