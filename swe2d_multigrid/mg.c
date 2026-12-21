#include "mg.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CIDX(L, i, j)  ((i) + (L)->nx * (j))
#define AUIDX(L, i, j) ((i) + ((L)->nx + 1) * (j))
#define AVIDX(L, i, j) ((i) + (L)->nx * (j))

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (p == NULL) {
        fprintf(stderr, "mg: out of memory (%zu bytes)\n", n);
        exit(EXIT_FAILURE);
    }
    return p;
}

static void *xcalloc(size_t n, size_t size)
{
    void *p = calloc(n, size);
    if (p == NULL) {
        fprintf(stderr, "mg: out of memory (%zu bytes)\n", n * size);
        exit(EXIT_FAILURE);
    }
    return p;
}

static void build_diag(mg_level *L)
{
    const int nx = L->nx, ny = L->ny;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            double d = L->c;
            d += L->au[AUIDX(L, i, j)] + L->au[AUIDX(L, i + 1, j)];
            d += L->av[AVIDX(L, i, j)] + L->av[AVIDX(L, i, j + 1)];
            L->diag[CIDX(L, i, j)] = d;
        }
    }
}

static void apply_operator(const mg_level *L, const double *u, double *out)
{
    const int nx = L->nx, ny = L->ny;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int idx = CIDX(L, i, j);
            double v = L->diag[idx] * u[idx];
            if (i > 0)      v -= L->au[AUIDX(L, i, j)]     * u[idx - 1];
            if (i < nx - 1) v -= L->au[AUIDX(L, i + 1, j)] * u[idx + 1];
            if (j > 0)      v -= L->av[AVIDX(L, i, j)]     * u[idx - nx];
            if (j < ny - 1) v -= L->av[AVIDX(L, i, j + 1)] * u[idx + nx];
            out[idx] = v;
        }
    }
}

static void compute_residual(mg_level *L)
{
    const int n = L->nx * L->ny;
    apply_operator(L, L->u, L->res);
    for (int k = 0; k < n; ++k) {
        L->res[k] = L->rhs[k] - L->res[k];
    }
}

static double l2_norm(const double *v, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += v[i] * v[i];
    }
    return sqrt(s);
}

static void update_point(mg_level *L, int i, int j)
{
    const int nx = L->nx, ny = L->ny;
    const int idx = CIDX(L, i, j);
    double sum = L->rhs[idx];
    if (i > 0)      sum += L->au[AUIDX(L, i, j)]     * L->u[idx - 1];
    if (i < nx - 1) sum += L->au[AUIDX(L, i + 1, j)] * L->u[idx + 1];
    if (j > 0)      sum += L->av[AVIDX(L, i, j)]     * L->u[idx - nx];
    if (j < ny - 1) sum += L->av[AVIDX(L, i, j + 1)] * L->u[idx + nx];
    L->u[idx] = sum / L->diag[idx];
}

static void smooth_rb(mg_level *L, int sweeps, int reverse)
{
    const int nx = L->nx, ny = L->ny;
    for (int sw = 0; sw < sweeps; ++sw) {
        for (int pass = 0; pass < 2; ++pass) {
            const int color = reverse ? (1 - pass) : pass;
            for (int j = 0; j < ny; ++j) {
                const int i0 = (color + j) & 1;
                for (int i = i0; i < nx; i += 2) {
                    update_point(L, i, j);
                }
            }
        }
    }
}

static void smooth_lex(mg_level *L, int sweeps, int reverse)
{
    const int nx = L->nx, ny = L->ny;
    for (int sw = 0; sw < sweeps; ++sw) {
        if (!reverse) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    update_point(L, i, j);
                }
            }
        } else {
            for (int j = ny - 1; j >= 0; --j) {
                for (int i = nx - 1; i >= 0; --i) {
                    update_point(L, i, j);
                }
            }
        }
    }
}

static void smooth_level(mg_level *L, int sweeps, int reverse,
                         mg_smoother_type type)
{
    if (sweeps <= 0) {
        return;
    }
    if (type == MG_SMOOTH_LEX) {
        smooth_lex(L, sweeps, reverse);
    } else {
        smooth_rb(L, sweeps, reverse);
    }
}

/* Cell-centred full-weighting restriction (R = (1/4) P^T).  The 1-D
 * weights are [1/8, 3/8, 3/8, 1/8] on fine cells 2I-1 .. 2I+2.  Fine
 * indices outside the domain are clamped (Neumann mirror). */
static void restrict_residual(const mg_level *F, mg_level *C)
{
    static const double w[4] = {0.125, 0.375, 0.375, 0.125};
    for (int J = 0; J < C->ny; ++J) {
        for (int I = 0; I < C->nx; ++I) {
            double sum = 0.0;
            for (int q = 0; q < 4; ++q) {
                int jf = 2 * J - 1 + q;
                if (jf < 0) jf = 0;
                if (jf >= F->ny) jf = F->ny - 1;
                for (int p = 0; p < 4; ++p) {
                    int ifn = 2 * I - 1 + p;
                    if (ifn < 0) ifn = 0;
                    if (ifn >= F->nx) ifn = F->nx - 1;
                    sum += w[p] * w[q] * F->res[ifn + F->nx * jf];
                }
            }
            C->rhs[CIDX(C, I, J)] = sum;
        }
    }
}

/* Cell-centred bilinear prolongation and addition of the coarse
 * correction to the fine solution. */
static void prolong_add(const mg_level *C, mg_level *F)
{
    const double w0 = 0.75, w1 = 0.25;
    for (int jf = 0; jf < F->ny; ++jf) {
        const int J = jf / 2;
        int j0, j1;
        if ((jf & 1) == 0) {
            j0 = J;
            j1 = J - 1;
            if (j1 < 0) j1 = 0;
        } else {
            j0 = J;
            j1 = J + 1;
            if (j1 >= C->ny) j1 = C->ny - 1;
        }
        for (int ifn = 0; ifn < F->nx; ++ifn) {
            const int I = ifn / 2;
            int i0, i1;
            if ((ifn & 1) == 0) {
                i0 = I;
                i1 = I - 1;
                if (i1 < 0) i1 = 0;
            } else {
                i0 = I;
                i1 = I + 1;
                if (i1 >= C->nx) i1 = C->nx - 1;
            }
            const double val =
                w0 * w0 * C->u[CIDX(C, i0, j0)] +
                w1 * w0 * C->u[CIDX(C, i1, j0)] +
                w0 * w1 * C->u[CIDX(C, i0, j1)] +
                w1 * w1 * C->u[CIDX(C, i1, j1)];
            F->u[CIDX(F, ifn, jf)] += val;
        }
    }
}

/* Rediscretized coarse operator from averaged fine face coefficients.
 * The 1/8 factor is (face average 1/2) * (dx_f^2 / dx_c^2 = 1/4). */
static void restrict_coefficients(const mg_level *F, mg_level *C)
{
    const size_t n_au_c = (size_t)(C->nx + 1) * (size_t)C->ny;
    const size_t n_av_c = (size_t)C->nx * (size_t)(C->ny + 1);
    memset(C->au, 0, n_au_c * sizeof(double));
    memset(C->av, 0, n_av_c * sizeof(double));

    for (int j = 0; j < C->ny; ++j) {
        for (int i = 1; i < C->nx; ++i) {
            C->au[AUIDX(C, i, j)] = 0.125 *
                (F->au[AUIDX(F, 2 * i, 2 * j)] +
                 F->au[AUIDX(F, 2 * i, 2 * j + 1)]);
        }
    }
    for (int j = 1; j < C->ny; ++j) {
        for (int i = 0; i < C->nx; ++i) {
            C->av[AVIDX(C, i, j)] = 0.125 *
                (F->av[AVIDX(F, 2 * i, 2 * j)] +
                 F->av[AVIDX(F, 2 * i + 1, 2 * j)]);
        }
    }
    C->c = F->c;
    build_diag(C);
}

/* Direct Cholesky solve on the coarsest grid (dense, small). */
static int solve_coarsest(mg_level *L)
{
    const int nx = L->nx, ny = L->ny;
    const int n = nx * ny;
    double *A = (double *)xcalloc((size_t)n * (size_t)n, sizeof(double));
    double *y = (double *)xmalloc((size_t)n * sizeof(double));
    double *x = (double *)xmalloc((size_t)n * sizeof(double));

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int row = CIDX(L, i, j);
            A[(size_t)row * n + row] = L->diag[row];
            if (i > 0)
                A[(size_t)row * n + (row - 1)] = -L->au[AUIDX(L, i, j)];
            if (i < nx - 1)
                A[(size_t)row * n + (row + 1)] = -L->au[AUIDX(L, i + 1, j)];
            if (j > 0)
                A[(size_t)row * n + (row - nx)] = -L->av[AVIDX(L, i, j)];
            if (j < ny - 1)
                A[(size_t)row * n + (row + nx)] = -L->av[AVIDX(L, i, j + 1)];
        }
    }

    /* In-place lower Cholesky factorisation. */
    for (int j = 0; j < n; ++j) {
        double sum = A[(size_t)j * n + j];
        for (int k = 0; k < j; ++k) {
            const double ljk = A[(size_t)j * n + k];
            sum -= ljk * ljk;
        }
        if (sum <= 0.0) {
            free(A); free(y); free(x);
            return -1;
        }
        const double d = sqrt(sum);
        A[(size_t)j * n + j] = d;
        for (int i = j + 1; i < n; ++i) {
            double s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) {
                s -= A[(size_t)i * n + k] * A[(size_t)j * n + k];
            }
            A[(size_t)i * n + j] = s / d;
        }
    }

    /* Forward substitution: L y = rhs. */
    for (int i = 0; i < n; ++i) {
        double s = L->rhs[i];
        for (int k = 0; k < i; ++k) {
            s -= A[(size_t)i * n + k] * y[k];
        }
        y[i] = s / A[(size_t)i * n + i];
    }
    /* Back substitution: L^T x = y. */
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) {
            s -= A[(size_t)k * n + i] * x[k];
        }
        x[i] = s / A[(size_t)i * n + i];
    }

    memcpy(L->u, x, (size_t)n * sizeof(double));
    free(A); free(y); free(x);
    return 0;
}

static void mg_cycle(mg_solver *s, int l, mg_cycle_type cycle)
{
    mg_level *L = &s->levels[l];
    if (l == s->nlevels - 1) {
        (void)solve_coarsest(L);
        return;
    }
    mg_level *C = &s->levels[l + 1];

    smooth_level(L, s->nu1, 0, s->smoother);
    compute_residual(L);
    restrict_residual(L, C);
    memset(C->u, 0, (size_t)C->nx * (size_t)C->ny * sizeof(double));

    if (cycle == MG_CYCLE_V) {
        mg_cycle(s, l + 1, MG_CYCLE_V);
    } else if (cycle == MG_CYCLE_W) {
        mg_cycle(s, l + 1, MG_CYCLE_W);
        mg_cycle(s, l + 1, MG_CYCLE_W);
    } else {
        mg_cycle(s, l + 1, MG_CYCLE_F);
        mg_cycle(s, l + 1, MG_CYCLE_V);
    }

    prolong_add(C, L);
    smooth_level(L, s->nu2, 1, s->smoother);
}

mg_solver *mg_create(int nx, int ny, double dx, double dy)
{
    if (nx < 2 || ny < 2 || dx <= 0.0 || dy <= 0.0) {
        fprintf(stderr, "mg_create: invalid grid (%d x %d, dx=%g, dy=%g)\n",
                nx, ny, dx, dy);
        return NULL;
    }

    int nlevels = 1;
    int tx = nx, ty = ny;
    while (tx % 2 == 0 && ty % 2 == 0 && tx > 4 && ty > 4) {
        tx /= 2;
        ty /= 2;
        ++nlevels;
    }
    if ((long)tx * (long)ty > 64) {
        fprintf(stderr,
                "mg_create: coarsest grid %d x %d has %ld unknowns; "
                "use even dimensions (powers of two) so the hierarchy "
                "reaches a small grid\n", tx, ty, (long)tx * (long)ty);
        return NULL;
    }

    mg_solver *s = (mg_solver *)xcalloc(1, sizeof(mg_solver));
    s->nlevels = nlevels;
    s->levels = (mg_level *)xcalloc((size_t)nlevels, sizeof(mg_level));
    s->cycle = MG_CYCLE_V;
    s->smoother = MG_SMOOTH_RB;
    s->nu1 = 2;
    s->nu2 = 2;
    s->verbose = 0;

    int lx = nx, ly = ny;
    double ldx = dx, ldy = dy;
    for (int l = 0; l < nlevels; ++l) {
        mg_level *L = &s->levels[l];
        L->nx = lx;
        L->ny = ly;
        L->dx = ldx;
        L->dy = ldy;
        L->c = 1.0;
        const size_t n = (size_t)lx * (size_t)ly;
        L->u = (double *)xcalloc(n, sizeof(double));
        L->rhs = (double *)xcalloc(n, sizeof(double));
        L->res = (double *)xcalloc(n, sizeof(double));
        L->diag = (double *)xcalloc(n, sizeof(double));
        L->au = (double *)xcalloc((size_t)(lx + 1) * (size_t)ly, sizeof(double));
        L->av = (double *)xcalloc((size_t)lx * (size_t)(ly + 1), sizeof(double));
        lx /= 2;
        ly /= 2;
        ldx *= 2.0;
        ldy *= 2.0;
    }
    return s;
}

void mg_free(mg_solver *s)
{
    if (s == NULL) return;
    for (int l = 0; l < s->nlevels; ++l) {
        mg_level *L = &s->levels[l];
        free(L->u);
        free(L->rhs);
        free(L->res);
        free(L->diag);
        free(L->au);
        free(L->av);
    }
    free(s->levels);
    free(s);
}

void mg_set_fine_coefficients(mg_solver *s, const double *au,
                              const double *av, double c)
{
    mg_level *F = &s->levels[0];
    const size_t n_au = (size_t)(F->nx + 1) * (size_t)F->ny;
    const size_t n_av = (size_t)F->nx * (size_t)(F->ny + 1);
    memcpy(F->au, au, n_au * sizeof(double));
    memcpy(F->av, av, n_av * sizeof(double));
    F->c = c;
    build_diag(F);
    for (int l = 1; l < s->nlevels; ++l) {
        restrict_coefficients(&s->levels[l - 1], &s->levels[l]);
    }
}

int mg_solve(mg_solver *s, const double *rhs, double *u,
             double tol, int max_iter, mg_stats *stats)
{
    mg_level *F = &s->levels[0];
    const int n = F->nx * F->ny;
    memcpy(F->rhs, rhs, (size_t)n * sizeof(double));
    if (u != NULL) {
        memcpy(F->u, u, (size_t)n * sizeof(double));
    } else {
        memset(F->u, 0, (size_t)n * sizeof(double));
    }

    const double bnorm = l2_norm(F->rhs, n);
    const double denom = (bnorm > 0.0) ? bnorm : 1.0;

    compute_residual(F);
    double rnorm = l2_norm(F->res, n);
    const double r0 = rnorm;
    int iter = 0;
    int converged = (rnorm / denom <= tol);

    while (!converged && iter < max_iter) {
        mg_cycle(s, 0, s->cycle);
        compute_residual(F);
        rnorm = l2_norm(F->res, n);
        ++iter;
        if (s->verbose) {
            fprintf(stderr, "mg: iter %2d  rel_res %.6e\n", iter, rnorm / denom);
        }
        if (rnorm / denom <= tol) {
            converged = 1;
        }
    }

    if (u != NULL) {
        memcpy(u, F->u, (size_t)n * sizeof(double));
    }

    if (stats != NULL) {
        stats->iterations = iter;
        stats->converged = converged;
        stats->res0 = r0;
        stats->res_final = rnorm;
        stats->rel_res0 = r0 / denom;
        stats->rel_final = rnorm / denom;
        if (iter > 0 && r0 > 0.0 && rnorm > 0.0) {
            stats->avg_conv_factor = pow(rnorm / r0, 1.0 / (double)iter);
        } else {
            stats->avg_conv_factor = 0.0;
        }
    }
    return iter;
}

void mg_apply_fine(const mg_solver *s, const double *u, double *out)
{
    apply_operator(&s->levels[0], u, out);
}

double mg_residual_norm_fine(mg_solver *s)
{
    mg_level *F = &s->levels[0];
    compute_residual(F);
    return l2_norm(F->res, F->nx * F->ny);
}

const char *mg_cycle_name(mg_cycle_type cycle)
{
    switch (cycle) {
        case MG_CYCLE_V: return "V";
        case MG_CYCLE_W: return "W";
        case MG_CYCLE_F: return "F";
        default:         return "?";
    }
}

const char *mg_smoother_name(mg_smoother_type smoother)
{
    switch (smoother) {
        case MG_SMOOTH_RB:  return "red-black GS";
        case MG_SMOOTH_LEX: return "lexicographic GS";
        default:            return "?";
    }
}
