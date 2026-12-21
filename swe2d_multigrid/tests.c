#include "mg.h"
#include "swe.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SWE_PI 3.14159265358979323846

static int g_checks = 0;
static int g_failures = 0;

static void check(int cond, const char *name)
{
    ++g_checks;
    if (!cond) {
        ++g_failures;
        printf("  FAIL: %s\n", name);
    }
}

static void *xcalloc(size_t n, size_t size)
{
    void *p = calloc(n, size);
    if (p == NULL) {
        fprintf(stderr, "tests: out of memory\n");
        exit(EXIT_FAILURE);
    }
    return p;
}

static void set_mg_options(mg_solver *mg, mg_cycle_type cycle,
                           mg_smoother_type smoother, int nu1, int nu2)
{
    mg->cycle = cycle;
    mg->smoother = smoother;
    mg->nu1 = nu1;
    mg->nu2 = nu2;
}

/* ------------------------------------------------------------------ */
/* Manufactured-solution problem                                      */
/*   L u = u - div(a grad u) = f,  u_ex = cos(pi x) cos(pi y)         */
/*   a = 1 (constant) or 1 + 0.5 cos(pi x) cos(pi y) (variable)       */
/* ------------------------------------------------------------------ */

typedef struct {
    int n;
    double dx, dy;
    double *au, *av, *rhs, *uex;
    mg_solver *mg;
} mfg_problem;

static double mfg_a(double x, double y, int variable)
{
    if (!variable) return 1.0;
    return 1.0 + 0.5 * cos(SWE_PI * x) * cos(SWE_PI * y);
}

static double mfg_rhs(double x, double y, int variable)
{
    const double pix = SWE_PI * x;
    const double piy = SWE_PI * y;
    const double u = cos(pix) * cos(piy);
    if (!variable) {
        return (1.0 + 2.0 * SWE_PI * SWE_PI) * u;
    }
    const double a = 1.0 + 0.5 * cos(pix) * cos(piy);
    const double div =
        0.5 * SWE_PI * SWE_PI *
            (sin(pix) * sin(pix) * cos(piy) * cos(piy) +
             cos(pix) * cos(pix) * sin(piy) * sin(piy)) -
        2.0 * SWE_PI * SWE_PI * a * u;
    return u - div;
}

static int mfg_init(mfg_problem *p, int n, int variable)
{
    p->n = n;
    p->dx = 1.0 / (double)n;
    p->dy = 1.0 / (double)n;
    const size_t ncell = (size_t)n * (size_t)n;
    const size_t nu = (size_t)(n + 1) * (size_t)n;
    const size_t nv = (size_t)n * (size_t)(n + 1);

    p->au = (double *)xcalloc(nu, sizeof(double));
    p->av = (double *)xcalloc(nv, sizeof(double));
    p->rhs = (double *)xcalloc(ncell, sizeof(double));
    p->uex = (double *)xcalloc(ncell, sizeof(double));

    for (int j = 0; j < n; ++j) {
        const double y = (j + 0.5) * p->dy;
        for (int i = 1; i < n; ++i) {
            const double x = i * p->dx;
            p->au[(size_t)i + (size_t)(n + 1) * (size_t)j] =
                mfg_a(x, y, variable) / (p->dx * p->dx);
        }
    }
    for (int j = 1; j < n; ++j) {
        const double y = j * p->dy;
        for (int i = 0; i < n; ++i) {
            const double x = (i + 0.5) * p->dx;
            p->av[(size_t)i + (size_t)n * (size_t)j] =
                mfg_a(x, y, variable) / (p->dy * p->dy);
        }
    }
    for (int j = 0; j < n; ++j) {
        const double y = (j + 0.5) * p->dy;
        for (int i = 0; i < n; ++i) {
            const double x = (i + 0.5) * p->dx;
            const size_t idx = (size_t)i + (size_t)n * (size_t)j;
            p->rhs[idx] = mfg_rhs(x, y, variable);
            p->uex[idx] = cos(SWE_PI * x) * cos(SWE_PI * y);
        }
    }

    p->mg = mg_create(n, n, p->dx, p->dy);
    if (p->mg == NULL) return -1;
    mg_set_fine_coefficients(p->mg, p->au, p->av, 1.0);
    return 0;
}

static void mfg_free(mfg_problem *p)
{
    mg_free(p->mg);
    free(p->au);
    free(p->av);
    free(p->rhs);
    free(p->uex);
}

typedef struct {
    double emax;
    double el2;
    int iters;
    int converged;
    double rel_final;
    double factor;
} mfg_result;

static mfg_result mfg_solve_mg(mfg_problem *p, mg_cycle_type cycle,
                               mg_smoother_type smoother, int nu1, int nu2,
                               double tol, int max_iter)
{
    const int n = p->n;
    const size_t ncell = (size_t)n * (size_t)n;
    double *u = (double *)xcalloc(ncell, sizeof(double));
    set_mg_options(p->mg, cycle, smoother, nu1, nu2);
    mg_stats st;
    mg_solve(p->mg, p->rhs, u, tol, max_iter, &st);

    double emax = 0.0, l2 = 0.0;
    for (size_t k = 0; k < ncell; ++k) {
        const double e = fabs(u[k] - p->uex[k]);
        if (e > emax) emax = e;
        l2 += e * e;
    }
    l2 = sqrt(l2 * p->dx * p->dy);

    mfg_result r;
    r.emax = emax;
    r.el2 = l2;
    r.iters = st.iterations;
    r.converged = st.converged;
    r.rel_final = st.rel_final;
    r.factor = st.avg_conv_factor;
    free(u);
    return r;
}

/* Matrix-free Jacobi-PCG using the fine operator stored in mg. */
static int mfg_solve_cg(mfg_problem *p, double tol, int max_iter,
                        double *rel_final, double *factor)
{
    const int n = p->n;
    const int N = n * n;
    const double *diag = p->mg->levels[0].diag;
    double *x = (double *)xcalloc((size_t)N, sizeof(double));
    double *r = (double *)xcalloc((size_t)N, sizeof(double));
    double *z = (double *)xcalloc((size_t)N, sizeof(double));
    double *q = (double *)xcalloc((size_t)N, sizeof(double));
    double *Ap = (double *)xcalloc((size_t)N, sizeof(double));

    double bnorm2 = 0.0;
    for (int i = 0; i < N; ++i) bnorm2 += p->rhs[i] * p->rhs[i];
    const double denom = (bnorm2 > 0.0) ? sqrt(bnorm2) : 1.0;

    mg_apply_fine(p->mg, x, Ap);
    double rnorm2 = 0.0;
    for (int i = 0; i < N; ++i) {
        r[i] = p->rhs[i] - Ap[i];
        rnorm2 += r[i] * r[i];
    }
    double rnorm = sqrt(rnorm2);
    const double r0 = rnorm;
    int iter = 0;
    int converged = (rnorm / denom <= tol);

    if (!converged) {
        double rz = 0.0;
        for (int i = 0; i < N; ++i) {
            z[i] = r[i] / diag[i];
            q[i] = z[i];
            rz += r[i] * z[i];
        }
        while (iter < max_iter) {
            mg_apply_fine(p->mg, q, Ap);
            double qAp = 0.0;
            for (int i = 0; i < N; ++i) qAp += q[i] * Ap[i];
            if (qAp <= 0.0) break;
            const double alpha = rz / qAp;
            rnorm2 = 0.0;
            for (int i = 0; i < N; ++i) {
                x[i] += alpha * q[i];
                r[i] -= alpha * Ap[i];
                rnorm2 += r[i] * r[i];
            }
            rnorm = sqrt(rnorm2);
            ++iter;
            if (rnorm / denom <= tol) {
                converged = 1;
                break;
            }
            double rz_new = 0.0;
            for (int i = 0; i < N; ++i) {
                z[i] = r[i] / diag[i];
                rz_new += r[i] * z[i];
            }
            const double beta = rz_new / rz;
            for (int i = 0; i < N; ++i) q[i] = z[i] + beta * q[i];
            rz = rz_new;
        }
    }

    *rel_final = rnorm / denom;
    *factor = (iter > 0 && r0 > 0.0 && rnorm > 0.0)
                  ? pow(rnorm / r0, 1.0 / (double)iter)
                  : 0.0;

    free(x); free(r); free(z); free(q); free(Ap);
    return converged ? iter : -1;
}

static void test_manufactured_constant(void)
{
    printf("\n[1] Manufactured solution, constant coefficient (O(h^2) expected)\n");
    const int ns[4] = {16, 32, 64, 128};
    double prev = 0.0;
    for (int k = 0; k < 4; ++k) {
        mfg_problem p;
        if (mfg_init(&p, ns[k], 0) != 0) {
            check(0, "mfg_init constant");
            continue;
        }
        mfg_result r = mfg_solve_mg(&p, MG_CYCLE_V, MG_SMOOTH_RB, 2, 2,
                                    1e-12, 100);
        double order = 0.0;
        if (k > 0) order = log2(prev / r.emax);
        printf("  n=%3d  max_err=%.3e  l2_err=%.3e  iters=%2d  "
               "factor=%.3f  order=%s%.2f\n",
               ns[k], r.emax, r.el2, r.iters, r.factor,
               (k > 0 ? "" : "  -   "), order);
        check(r.converged, "MG converged");
        if (k > 0) check(order > 1.7, "second-order spatial convergence");
        prev = r.emax;
        mfg_free(&p);
    }
}

static void test_manufactured_variable(void)
{
    printf("\n[2] Manufactured solution, variable coefficient (O(h^2) expected)\n");
    const int ns[4] = {16, 32, 64, 128};
    double prev = 0.0;
    for (int k = 0; k < 4; ++k) {
        mfg_problem p;
        if (mfg_init(&p, ns[k], 1) != 0) {
            check(0, "mfg_init variable");
            continue;
        }
        mfg_result r = mfg_solve_mg(&p, MG_CYCLE_V, MG_SMOOTH_RB, 2, 2,
                                    1e-12, 100);
        double order = 0.0;
        if (k > 0) order = log2(prev / r.emax);
        printf("  n=%3d  max_err=%.3e  l2_err=%.3e  iters=%2d  "
               "factor=%.3f  order=%s%.2f\n",
               ns[k], r.emax, r.el2, r.iters, r.factor,
               (k > 0 ? "" : "  -   "), order);
        check(r.converged, "MG converged");
        if (k > 0) check(order > 1.7, "second-order spatial convergence");
        prev = r.emax;
        mfg_free(&p);
    }
}

static void test_mg_grid_independence(void)
{
    printf("\n[3] Multigrid cycles, grid independence, and comparison with CG\n");
    const int ns[4] = {32, 64, 128, 256};
    const mg_cycle_type cycles[3] = {MG_CYCLE_V, MG_CYCLE_W, MG_CYCLE_F};
    int v_iters[4] = {0, 0, 0, 0};

    for (int c = 0; c < 3; ++c) {
        printf("  %s-cycle, red-black GS (nu1=nu2=2):\n", mg_cycle_name(cycles[c]));
        for (int k = 0; k < 4; ++k) {
            mfg_problem p;
            if (mfg_init(&p, ns[k], 1) != 0) {
                check(0, "mfg_init grid independence");
                continue;
            }
            mfg_result r = mfg_solve_mg(&p, cycles[c], MG_SMOOTH_RB, 2, 2,
                                        1e-10, 200);
            printf("    n=%3d  iters=%2d  factor=%.3f  rel_res=%.2e\n",
                   ns[k], r.iters, r.factor, r.rel_final);
            check(r.converged, "MG cycle converged");
            check(r.iters <= 50, "MG iteration count bounded");
            if (c == 0) v_iters[k] = r.iters;
            mfg_free(&p);
        }
    }
    check(v_iters[3] <= 2 * v_iters[0],
          "V-cycle iterations roughly grid independent");

    printf("  Matrix-free Jacobi-PCG:\n");
    int cg_iters[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) {
        mfg_problem p;
        if (mfg_init(&p, ns[k], 1) != 0) {
            check(0, "mfg_init CG");
            continue;
        }
        double rel = 1.0, factor = 0.0;
        int it = mfg_solve_cg(&p, 1e-10, 5000, &rel, &factor);
        printf("    n=%3d  iters=%4d  rel_res=%.2e\n", ns[k], it, rel);
        check(it > 0, "CG converged");
        cg_iters[k] = it;
        mfg_free(&p);
    }
    check(cg_iters[3] > v_iters[3], "CG needs more iterations than MG");
}

/* ------------------------------------------------------------------ */
/* Seiche (linear standing wave) tests                                */
/* ------------------------------------------------------------------ */

typedef struct {
    double errz, erru, errv;
    int all_converged;
    int max_iters;
} seiche_result;

static int seiche_compute(int n, double dt, double T, double amp,
                          int mx, int my, double H0,
                          double *z, double *u, double *v, int *max_it_out)
{
    const double Lx = 1000.0, Ly = 1000.0;
    const double dx = Lx / (double)n, dy = Ly / (double)n;
    const double g = 9.81;
    swe *s = swe_create(n, n, dx, dy, dt, g);
    if (s == NULL) return 0;
    s->gamma = 0.0;
    s->f = 0.0;
    s->advection = 0;
    s->solver = SWE_SOLVER_GMG;
    s->tol = 1e-12;
    s->max_iter = 100;
    set_mg_options(s->mg, MG_CYCLE_V, MG_SMOOTH_RB, 2, 2);
    swe_set_initial_seiche(s, amp, mx, my, H0);

    const int nsteps = (int)llround(T / dt);
    int all_conv = 1;
    int max_it = 0;
    for (int step = 0; step < nsteps; ++step) {
        const int it = swe_step(s);
        if (it < 0 || !s->last_stats.converged) all_conv = 0;
        if (it > max_it) max_it = it;
    }

    const size_t ncell = (size_t)n * (size_t)n;
    const size_t nu = (size_t)(n + 1) * (size_t)n;
    const size_t nv = (size_t)n * (size_t)(n + 1);
    memcpy(z, s->z, ncell * sizeof(double));
    memcpy(u, s->u, nu * sizeof(double));
    memcpy(v, s->v, nv * sizeof(double));
    if (max_it_out != NULL) *max_it_out = max_it;

    swe_free(s);
    return all_conv;
}

static seiche_result run_seiche(int n, double dt, double T, double amp,
                                int mx, int my, double H0)
{
    const double Lx = 1000.0, Ly = 1000.0;
    const double dx = Lx / (double)n, dy = Ly / (double)n;
    const size_t ncell = (size_t)n * (size_t)n;
    const size_t nu = (size_t)(n + 1) * (size_t)n;
    const size_t nv = (size_t)n * (size_t)(n + 1);
    double *z = (double *)xcalloc(ncell, sizeof(double));
    double *u = (double *)xcalloc(nu, sizeof(double));
    double *v = (double *)xcalloc(nv, sizeof(double));
    double *zex = (double *)xcalloc(ncell, sizeof(double));
    double *uex = (double *)xcalloc(nu, sizeof(double));
    double *vex = (double *)xcalloc(nv, sizeof(double));
    int max_it = 0;
    const int all_conv = seiche_compute(n, dt, T, amp, mx, my, H0,
                                        z, u, v, &max_it);

    swe *s = swe_create(n, n, dx, dy, dt, 9.81);
    if (s == NULL) {
        free(z); free(u); free(v); free(zex); free(uex); free(vex);
        seiche_result bad = {0, 0, 0, 0, -1};
        return bad;
    }
    swe_exact_seiche(s, T, amp, mx, my, H0, zex, uex, vex);
    swe_free(s);

    double ez = 0.0, eu = 0.0, ev = 0.0;
    for (size_t k = 0; k < ncell; ++k) {
        const double e = fabs(z[k] - zex[k]);
        if (e > ez) ez = e;
    }
    for (size_t k = 0; k < nu; ++k) {
        const double e = fabs(u[k] - uex[k]);
        if (e > eu) eu = e;
    }
    for (size_t k = 0; k < nv; ++k) {
        const double e = fabs(v[k] - vex[k]);
        if (e > ev) ev = e;
    }

    seiche_result r;
    r.errz = ez;
    r.erru = eu;
    r.errv = ev;
    r.all_converged = all_conv;
    r.max_iters = max_it;

    free(z); free(u); free(v); free(zex); free(uex); free(vex);
    return r;
}

static void test_seiche_temporal(void)
{
    printf("\n[4] Seiche temporal convergence (backward Euler, O(dt) expected)\n");
    const double T = 20.0, amp = 0.001, H0 = 10.0;
    const double dts[4] = {2.0, 1.0, 0.5, 0.25};
    double prev_z = 0.0, prev_u = 0.0;
    for (int k = 0; k < 4; ++k) {
        seiche_result r = run_seiche(64, dts[k], T, amp, 1, 1, H0);
        double order_z = 0.0, order_u = 0.0;
        if (k > 0) {
            order_z = log2(prev_z / r.errz);
            order_u = log2(prev_u / r.erru);
        }
        printf("  dt=%.3f  err_z=%.3e  err_u=%.3e  err_v=%.3e  "
               "orders(z,u)=%s%.2f/%s%.2f\n",
               dts[k], r.errz, r.erru, r.errv,
               (k > 0 ? "" : " -  "), order_z,
               (k > 0 ? "" : " -  "), order_u);
        check(r.all_converged, "MG converged every seiche step");
        if (k > 0) {
            check(order_z > 0.8, "first-order temporal convergence (z)");
            check(order_u > 0.8, "first-order temporal convergence (u)");
        }
        prev_z = r.errz;
        prev_u = r.erru;
    }
}

/* Run backward Euler at dt and dt/2 and eliminate the O(dt) temporal error
   with Richardson extrapolation 2*z(dt/2) - z(dt).  This isolates the
   spatial discretization error without requiring an impractically small dt. */
static seiche_result run_seiche_spatial_extrap(int n, double dt, double T,
                                               double amp, int mx, int my,
                                               double H0)
{
    const double Lx = 1000.0, Ly = 1000.0;
    const double dx = Lx / (double)n, dy = Ly / (double)n;
    const size_t ncell = (size_t)n * (size_t)n;
    const size_t nu = (size_t)(n + 1) * (size_t)n;
    const size_t nv = (size_t)n * (size_t)(n + 1);
    double *z1 = (double *)xcalloc(ncell, sizeof(double));
    double *u1 = (double *)xcalloc(nu, sizeof(double));
    double *v1 = (double *)xcalloc(nv, sizeof(double));
    double *z2 = (double *)xcalloc(ncell, sizeof(double));
    double *u2 = (double *)xcalloc(nu, sizeof(double));
    double *v2 = (double *)xcalloc(nv, sizeof(double));
    double *zex = (double *)xcalloc(ncell, sizeof(double));
    double *uex = (double *)xcalloc(nu, sizeof(double));
    double *vex = (double *)xcalloc(nv, sizeof(double));
    int it1 = 0, it2 = 0;
    const int c1 = seiche_compute(n, dt, T, amp, mx, my, H0,
                                  z1, u1, v1, &it1);
    const int c2 = seiche_compute(n, 0.5 * dt, T, amp, mx, my, H0,
                                  z2, u2, v2, &it2);

    swe *s = swe_create(n, n, dx, dy, dt, 9.81);
    if (s == NULL) {
        free(z1); free(u1); free(v1); free(z2); free(u2); free(v2);
        free(zex); free(uex); free(vex);
        seiche_result bad = {0, 0, 0, 0, -1};
        return bad;
    }
    swe_exact_seiche(s, T, amp, mx, my, H0, zex, uex, vex);
    swe_free(s);

    double ez = 0.0, eu = 0.0, ev = 0.0;
    for (size_t k = 0; k < ncell; ++k) {
        const double e = fabs((2.0 * z2[k] - z1[k]) - zex[k]);
        if (e > ez) ez = e;
    }
    for (size_t k = 0; k < nu; ++k) {
        const double e = fabs((2.0 * u2[k] - u1[k]) - uex[k]);
        if (e > eu) eu = e;
    }
    for (size_t k = 0; k < nv; ++k) {
        const double e = fabs((2.0 * v2[k] - v1[k]) - vex[k]);
        if (e > ev) ev = e;
    }

    seiche_result r;
    r.errz = ez;
    r.erru = eu;
    r.errv = ev;
    r.all_converged = c1 && c2;
    r.max_iters = (it1 > it2) ? it1 : it2;

    free(z1); free(u1); free(v1); free(z2); free(u2); free(v2);
    free(zex); free(uex); free(vex);
    return r;
}

static void test_seiche_spatial(void)
{
    printf("\n[5] Seiche spatial convergence (O(h^2) expected, "
           "Richardson-extrapolated in time)\n");
    /* A small amplitude keeps the nonlinear (h+z) continuity term O(amp^2)
       well below the O(h^2) spatial error, so the observed order is clean. */
    const double dt = 0.005, T = 1.0, amp = 1e-5, H0 = 10.0;
    const int ns[3] = {16, 32, 64};
    double prev_z = 0.0;
    for (int k = 0; k < 3; ++k) {
        seiche_result r = run_seiche_spatial_extrap(ns[k], dt, T, amp, 1, 1, H0);
        double order_z = 0.0;
        if (k > 0) order_z = log2(prev_z / r.errz);
        printf("  n=%2d  err_z=%.3e  err_u=%.3e  err_v=%.3e  order_z=%s%.2f\n",
               ns[k], r.errz, r.erru, r.errv,
               (k > 0 ? "" : " -  "), order_z);
        check(r.all_converged, "MG converged every seiche step");
        if (k > 0) check(order_z > 1.7, "second-order spatial convergence");
        prev_z = r.errz;
    }
}

/* ------------------------------------------------------------------ */
/* Closed-basin Gaussian bump                                         */
/* ------------------------------------------------------------------ */

typedef struct {
    double mass_drift;
    int all_converged;
    int max_iters;
} gauss_result;

static gauss_result run_gaussian(swe_solver_type solver, mg_cycle_type cycle,
                                 int nx, double dx, double dt, int steps,
                                 double *z_out, double *u_out, double *v_out)
{
    const double h0 = 10.0, amp = 0.5;
    const double Lx = nx * dx;
    const double sigma = Lx / 10.0;
    const double g = 9.81;
    swe *s = swe_create(nx, nx, dx, dx, dt, g);
    gauss_result res = {0.0, 0, -1};
    if (s == NULL) return res;

    s->gamma = 0.0;
    s->f = 0.0;
    s->advection = 1;
    s->sl_substeps = 2;
    s->solver = solver;
    s->tol = 1e-11;
    s->max_iter = (solver == SWE_SOLVER_CG) ? 2000 : 100;
    set_mg_options(s->mg, cycle, MG_SMOOTH_RB, 2, 2);
    swe_set_flat_bottom(s, h0);
    swe_set_initial_gaussian(s, amp, sigma);

    const double m0 = swe_total_mass(s);
    int all_conv = 1;
    int max_it = 0;
    for (int step = 0; step < steps; ++step) {
        const int it = swe_step(s);
        if (it < 0 || !s->last_stats.converged) all_conv = 0;
        if (it > max_it) max_it = it;
    }
    const double m1 = swe_total_mass(s);

    res.mass_drift = fabs(m1 - m0) / fabs(m0);
    res.all_converged = all_conv;
    res.max_iters = max_it;

    const size_t ncell = (size_t)nx * (size_t)nx;
    const size_t nu = (size_t)(nx + 1) * (size_t)nx;
    const size_t nv = (size_t)nx * (size_t)(nx + 1);
    memcpy(z_out, s->z, ncell * sizeof(double));
    memcpy(u_out, s->u, nu * sizeof(double));
    memcpy(v_out, s->v, nv * sizeof(double));

    swe_free(s);
    return res;
}

static void test_gaussian_closed_basin(void)
{
    printf("\n[6] Closed-basin Gaussian bump: mass, GMG vs CG, symmetry\n");
    const int nx = 64;
    const double dx = 100.0, dt = 10.0;
    const int steps = 20;
    const size_t ncell = (size_t)nx * (size_t)nx;
    const size_t nu = (size_t)(nx + 1) * (size_t)nx;
    const size_t nv = (size_t)nx * (size_t)(nx + 1);

    double *z_mg = (double *)xcalloc(ncell, sizeof(double));
    double *u_mg = (double *)xcalloc(nu, sizeof(double));
    double *v_mg = (double *)xcalloc(nv, sizeof(double));
    double *z_cg = (double *)xcalloc(ncell, sizeof(double));
    double *u_cg = (double *)xcalloc(nu, sizeof(double));
    double *v_cg = (double *)xcalloc(nv, sizeof(double));

    gauss_result rmg = run_gaussian(SWE_SOLVER_GMG, MG_CYCLE_V,
                                    nx, dx, dt, steps, z_mg, u_mg, v_mg);
    gauss_result rcg = run_gaussian(SWE_SOLVER_CG, MG_CYCLE_V,
                                    nx, dx, dt, steps, z_cg, u_cg, v_cg);

    double diff_z = 0.0, diff_u = 0.0, diff_v = 0.0;
    for (size_t k = 0; k < ncell; ++k) {
        const double e = fabs(z_mg[k] - z_cg[k]);
        if (e > diff_z) diff_z = e;
    }
    for (size_t k = 0; k < nu; ++k) {
        const double e = fabs(u_mg[k] - u_cg[k]);
        if (e > diff_u) diff_u = e;
    }
    for (size_t k = 0; k < nv; ++k) {
        const double e = fabs(v_mg[k] - v_cg[k]);
        if (e > diff_v) diff_v = e;
    }

    double sym_x = 0.0, sym_y = 0.0;
    for (int j = 0; j < nx; ++j) {
        for (int i = 0; i < nx; ++i) {
            const double z = z_mg[(size_t)i + (size_t)nx * (size_t)j];
            const double zx = z_mg[(size_t)(nx - 1 - i) + (size_t)nx * (size_t)j];
            const double zy = z_mg[(size_t)i + (size_t)nx * (size_t)(nx - 1 - j)];
            if (fabs(z - zx) > sym_x) sym_x = fabs(z - zx);
            if (fabs(z - zy) > sym_y) sym_y = fabs(z - zy);
        }
    }

    printf("  GMG: max_iters=%d  all_converged=%d  mass_drift=%.3e\n",
           rmg.max_iters, rmg.all_converged, rmg.mass_drift);
    printf("  CG : max_iters=%d  all_converged=%d  mass_drift=%.3e\n",
           rcg.max_iters, rcg.all_converged, rcg.mass_drift);
    printf("  |GMG - CG|: z=%.3e  u=%.3e  v=%.3e\n",
           diff_z, diff_u, diff_v);
    printf("  symmetry error: x=%.3e  y=%.3e\n", sym_x, sym_y);

    check(rmg.all_converged, "GMG converged every step");
    check(rcg.all_converged, "CG converged every step");
    check(rmg.mass_drift < 1e-10, "GMG relative mass drift small");
    check(rcg.mass_drift < 1e-10, "CG relative mass drift small");
    check(diff_z < 1e-8, "GMG and CG free-surface fields agree");
    check(diff_u < 1e-8, "GMG and CG u-velocity fields agree");
    check(diff_v < 1e-8, "GMG and CG v-velocity fields agree");
    check(sym_x < 1e-10, "x-symmetry preserved");
    check(sym_y < 1e-10, "y-symmetry preserved");

    free(z_mg); free(u_mg); free(v_mg);
    free(z_cg); free(u_cg); free(v_cg);
}

int main(void)
{
    printf("swe2d_multigrid validation suite\n");
    printf("================================\n");

    test_manufactured_constant();
    test_manufactured_variable();
    test_mg_grid_independence();
    test_seiche_temporal();
    test_seiche_spatial();
    test_gaussian_closed_basin();

    printf("\n================================\n");
    printf("%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("ALL TESTS PASSED\n");
        return 0;
    }
    printf("SOME TESTS FAILED\n");
    return 1;
}
