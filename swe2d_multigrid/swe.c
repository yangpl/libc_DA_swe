#include "swe.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SWE_PI 3.14159265358979323846

#define CI(s, i, j)  ((i) + (s)->nx * (j))
#define UI(s, i, j)  ((i) + ((s)->nx + 1) * (j))
#define VI(s, i, j)  ((i) + (s)->nx * (j))

static void *xcalloc(size_t n, size_t size)
{
    void *p = calloc(n, size);
    if (p == NULL) {
        fprintf(stderr, "swe: out of memory (%zu bytes)\n", n * size);
        exit(EXIT_FAILURE);
    }
    return p;
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (p == NULL) {
        fprintf(stderr, "swe: out of memory (%zu bytes)\n", n);
        exit(EXIT_FAILURE);
    }
    return p;
}

swe *swe_create(int nx, int ny, double dx, double dy, double dt, double g)
{
    if (nx < 2 || ny < 2 || dx <= 0.0 || dy <= 0.0 || dt <= 0.0 || g <= 0.0) {
        fprintf(stderr, "swe_create: invalid parameters\n");
        return NULL;
    }

    swe *s = (swe *)xcalloc(1, sizeof(swe));
    s->nx = nx;
    s->ny = ny;
    s->dx = dx;
    s->dy = dy;
    s->dt = dt;
    s->g = g;
    s->gamma = 0.0;
    s->f = 0.0;

    const size_t ncell = (size_t)nx * (size_t)ny;
    const size_t nu = (size_t)(nx + 1) * (size_t)ny;
    const size_t nv = (size_t)nx * (size_t)(ny + 1);

    s->h = (double *)xcalloc(ncell, sizeof(double));
    s->z = (double *)xcalloc(ncell, sizeof(double));
    s->znew = (double *)xcalloc(ncell, sizeof(double));
    s->u = (double *)xcalloc(nu, sizeof(double));
    s->unew = (double *)xcalloc(nu, sizeof(double));
    s->v = (double *)xcalloc(nv, sizeof(double));
    s->vnew = (double *)xcalloc(nv, sizeof(double));
    s->Fu = (double *)xcalloc(nu, sizeof(double));
    s->Fv = (double *)xcalloc(nv, sizeof(double));
    s->Hu = (double *)xcalloc(nu, sizeof(double));
    s->Hv = (double *)xcalloc(nv, sizeof(double));
    s->au = (double *)xcalloc(nu, sizeof(double));
    s->av = (double *)xcalloc(nv, sizeof(double));
    s->diag = (double *)xcalloc(ncell, sizeof(double));
    s->ustar = (double *)xcalloc(nu, sizeof(double));
    s->vstar = (double *)xcalloc(nv, sizeof(double));
    s->rhs = (double *)xcalloc(ncell, sizeof(double));

    s->mg = mg_create(nx, ny, dx, dy);
    if (s->mg == NULL) {
        swe_free(s);
        return NULL;
    }

    s->advection = 1;
    s->sl_substeps = 2;
    s->solver = SWE_SOLVER_GMG;
    s->tol = 1e-10;
    s->max_iter = 50;
    s->verbose = 0;
    memset(&s->last_stats, 0, sizeof(s->last_stats));
    return s;
}

void swe_free(swe *s)
{
    if (s == NULL) return;
    mg_free(s->mg);
    free(s->h);
    free(s->z);
    free(s->znew);
    free(s->u);
    free(s->unew);
    free(s->v);
    free(s->vnew);
    free(s->Fu);
    free(s->Fv);
    free(s->Hu);
    free(s->Hv);
    free(s->au);
    free(s->av);
    free(s->diag);
    free(s->ustar);
    free(s->vstar);
    free(s->rhs);
    free(s);
}

void swe_set_flat_bottom(swe *s, double h0)
{
    const size_t ncell = (size_t)s->nx * (size_t)s->ny;
    const size_t nu = (size_t)(s->nx + 1) * (size_t)s->ny;
    const size_t nv = (size_t)s->nx * (size_t)(s->ny + 1);
    for (size_t k = 0; k < ncell; ++k) s->h[k] = h0;
    memset(s->z, 0, ncell * sizeof(double));
    memset(s->u, 0, nu * sizeof(double));
    memset(s->v, 0, nv * sizeof(double));
}

void swe_set_initial_gaussian(swe *s, double amp, double sigma)
{
    const double Lx = s->nx * s->dx;
    const double Ly = s->ny * s->dy;
    const double xc = 0.5 * Lx, yc = 0.5 * Ly;
    const double inv2s2 = 1.0 / (2.0 * sigma * sigma);
    for (int j = 0; j < s->ny; ++j) {
        const double y = (j + 0.5) * s->dy;
        for (int i = 0; i < s->nx; ++i) {
            const double x = (i + 0.5) * s->dx;
            const double r2 = (x - xc) * (x - xc) + (y - yc) * (y - yc);
            s->z[CI(s, i, j)] = amp * exp(-r2 * inv2s2);
        }
    }
    memset(s->u, 0, (size_t)(s->nx + 1) * (size_t)s->ny * sizeof(double));
    memset(s->v, 0, (size_t)s->nx * (size_t)(s->ny + 1) * sizeof(double));
}

void swe_set_initial_seiche(swe *s, double amp, int mx, int my, double H0)
{
    swe_set_flat_bottom(s, H0);
    const double Lx = s->nx * s->dx;
    const double Ly = s->ny * s->dy;
    const double kx = mx * SWE_PI / Lx;
    const double ky = my * SWE_PI / Ly;
    for (int j = 0; j < s->ny; ++j) {
        const double y = (j + 0.5) * s->dy;
        for (int i = 0; i < s->nx; ++i) {
            const double x = (i + 0.5) * s->dx;
            s->z[CI(s, i, j)] = amp * cos(kx * x) * cos(ky * y);
        }
    }
}

/* Bilinear interpolation of the u-face field at arbitrary (x, y). */
static double interp_u(const swe *s, const double *field, double x, double y)
{
    const int nx = s->nx, ny = s->ny;
    double xi = x / s->dx;
    double eta = y / s->dy - 0.5;
    if (xi < 0.0) xi = 0.0;
    if (xi > (double)nx) xi = (double)nx;
    if (eta < 0.0) eta = 0.0;
    if (eta > (double)(ny - 1)) eta = (double)(ny - 1);

    int i0 = (int)floor(xi);
    if (i0 >= nx) i0 = nx - 1;
    int j0 = (int)floor(eta);
    if (j0 >= ny - 1) j0 = ny - 2;
    const double tx = xi - i0;
    const double ty = eta - j0;

    const double f00 = field[UI(s, i0, j0)];
    const double f10 = field[UI(s, i0 + 1, j0)];
    const double f01 = field[UI(s, i0, j0 + 1)];
    const double f11 = field[UI(s, i0 + 1, j0 + 1)];
    return (1.0 - tx) * (1.0 - ty) * f00 + tx * (1.0 - ty) * f10 +
           (1.0 - tx) * ty * f01 + tx * ty * f11;
}

/* Bilinear interpolation of the v-face field at arbitrary (x, y). */
static double interp_v(const swe *s, const double *field, double x, double y)
{
    const int nx = s->nx, ny = s->ny;
    double xi = x / s->dx - 0.5;
    double eta = y / s->dy;
    if (xi < 0.0) xi = 0.0;
    if (xi > (double)(nx - 1)) xi = (double)(nx - 1);
    if (eta < 0.0) eta = 0.0;
    if (eta > (double)ny) eta = (double)ny;

    int i0 = (int)floor(xi);
    if (i0 >= nx - 1) i0 = nx - 2;
    int j0 = (int)floor(eta);
    if (j0 >= ny) j0 = ny - 1;
    const double tx = xi - i0;
    const double ty = eta - j0;

    const double f00 = field[VI(s, i0, j0)];
    const double f10 = field[VI(s, i0 + 1, j0)];
    const double f01 = field[VI(s, i0, j0 + 1)];
    const double f11 = field[VI(s, i0 + 1, j0 + 1)];
    return (1.0 - tx) * (1.0 - ty) * f00 + tx * (1.0 - ty) * f10 +
           (1.0 - tx) * ty * f01 + tx * ty * f11;
}

static void advect(swe *s)
{
    const int nx = s->nx, ny = s->ny;
    const size_t nu = (size_t)(nx + 1) * (size_t)ny;
    const size_t nv = (size_t)nx * (size_t)(ny + 1);

    if (s->advection == 0) {
        memcpy(s->Fu, s->u, nu * sizeof(double));
        memcpy(s->Fv, s->v, nv * sizeof(double));
        return;
    }

    const int nsub = (s->sl_substeps > 0) ? s->sl_substeps : 1;
    const double dtsub = s->dt / (double)nsub;
    const double Lx = nx * s->dx, Ly = ny * s->dy;

    memset(s->Fu, 0, nu * sizeof(double));
    memset(s->Fv, 0, nv * sizeof(double));

    /* u faces: positions (i*dx, (j+0.5)*dy) */
    for (int j = 0; j < ny; ++j) {
        const double y = (j + 0.5) * s->dy;
        for (int i = 1; i < nx; ++i) {
            double xb = i * s->dx, yb = y;
            for (int sub = 0; sub < nsub; ++sub) {
                const double uu = interp_u(s, s->u, xb, yb);
                const double vv = interp_v(s, s->v, xb, yb);
                xb -= dtsub * uu;
                yb -= dtsub * vv;
                if (xb < 0.0) xb = 0.0;
                if (xb > Lx) xb = Lx;
                if (yb < 0.0) yb = 0.0;
                if (yb > Ly) yb = Ly;
            }
            s->Fu[UI(s, i, j)] = interp_u(s, s->u, xb, yb);
        }
    }

    /* v faces: positions ((i+0.5)*dx, j*dy) */
    for (int j = 1; j < ny; ++j) {
        const double y = j * s->dy;
        for (int i = 0; i < nx; ++i) {
            const double x = (i + 0.5) * s->dx;
            double xb = x, yb = y;
            for (int sub = 0; sub < nsub; ++sub) {
                const double uu = interp_u(s, s->u, xb, yb);
                const double vv = interp_v(s, s->v, xb, yb);
                xb -= dtsub * uu;
                yb -= dtsub * vv;
                if (xb < 0.0) xb = 0.0;
                if (xb > Lx) xb = Lx;
                if (yb < 0.0) yb = 0.0;
                if (yb > Ly) yb = Ly;
            }
            s->Fv[VI(s, i, j)] = interp_v(s, s->v, xb, yb);
        }
    }
}

void swe_build_system(swe *s)
{
    const int nx = s->nx, ny = s->ny;
    const double dx = s->dx, dy = s->dy, dt = s->dt;
    const double alpha = 1.0 / (1.0 + s->gamma * dt);

    /* Face depths H = h + z from the old free surface. */
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            double hu, zu;
            if (i == 0) {
                hu = s->h[CI(s, 0, j)];
                zu = s->z[CI(s, 0, j)];
            } else if (i == nx) {
                hu = s->h[CI(s, nx - 1, j)];
                zu = s->z[CI(s, nx - 1, j)];
            } else {
                hu = 0.5 * (s->h[CI(s, i - 1, j)] + s->h[CI(s, i, j)]);
                zu = 0.5 * (s->z[CI(s, i - 1, j)] + s->z[CI(s, i, j)]);
            }
            s->Hu[UI(s, i, j)] = hu + zu;
        }
    }
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            double hv, zv;
            if (j == 0) {
                hv = s->h[CI(s, i, 0)];
                zv = s->z[CI(s, i, 0)];
            } else if (j == ny) {
                hv = s->h[CI(s, i, ny - 1)];
                zv = s->z[CI(s, i, ny - 1)];
            } else {
                hv = 0.5 * (s->h[CI(s, i, j - 1)] + s->h[CI(s, i, j)]);
                zv = 0.5 * (s->z[CI(s, i, j - 1)] + s->z[CI(s, i, j)]);
            }
            s->Hv[VI(s, i, j)] = hv + zv;
        }
    }

    advect(s);

    /* Explicit predictor velocities including Coriolis and friction. */
    memset(s->ustar, 0, (size_t)(nx + 1) * (size_t)ny * sizeof(double));
    memset(s->vstar, 0, (size_t)nx * (size_t)(ny + 1) * sizeof(double));

    for (int j = 0; j < ny; ++j) {
        const double y = (j + 0.5) * dy;
        for (int i = 1; i < nx; ++i) {
            const double x = i * dx;
            const double Fv_at_u = interp_v(s, s->Fv, x, y);
            s->ustar[UI(s, i, j)] =
                (s->Fu[UI(s, i, j)] - s->f * dt * Fv_at_u) * alpha;
        }
    }
    for (int j = 1; j < ny; ++j) {
        const double y = j * dy;
        for (int i = 0; i < nx; ++i) {
            const double x = (i + 0.5) * dx;
            const double Fu_at_v = interp_u(s, s->Fu, x, y);
            s->vstar[VI(s, i, j)] =
                (s->Fv[VI(s, i, j)] + s->f * dt * Fu_at_v) * alpha;
        }
    }

    /* Right-hand side of the free-surface system. */
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const double flux_u =
                s->Hu[UI(s, i + 1, j)] * s->ustar[UI(s, i + 1, j)] -
                s->Hu[UI(s, i, j)]     * s->ustar[UI(s, i, j)];
            const double flux_v =
                s->Hv[VI(s, i, j + 1)] * s->vstar[VI(s, i, j + 1)] -
                s->Hv[VI(s, i, j)]     * s->vstar[VI(s, i, j)];
            s->rhs[CI(s, i, j)] = s->z[CI(s, i, j)] -
                dt * (flux_u / dx + flux_v / dy);
        }
    }

    /* Elliptic operator coefficients. */
    memset(s->au, 0, (size_t)(nx + 1) * (size_t)ny * sizeof(double));
    memset(s->av, 0, (size_t)nx * (size_t)(ny + 1) * sizeof(double));
    const double cx = s->g * dt * dt / (dx * dx) * alpha;
    const double cy = s->g * dt * dt / (dy * dy) * alpha;
    for (int j = 0; j < ny; ++j) {
        for (int i = 1; i < nx; ++i) {
            s->au[UI(s, i, j)] = cx * s->Hu[UI(s, i, j)];
        }
    }
    for (int j = 1; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            s->av[VI(s, i, j)] = cy * s->Hv[VI(s, i, j)];
        }
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            double d = 1.0;
            d += s->au[UI(s, i, j)] + s->au[UI(s, i + 1, j)];
            d += s->av[VI(s, i, j)] + s->av[VI(s, i, j + 1)];
            s->diag[CI(s, i, j)] = d;
        }
    }
}

/* Apply the elliptic operator A = I - div(a grad) on cell-centred data. */
static void apply_elliptic(const swe *s, const double *x, double *out)
{
    const int nx = s->nx, ny = s->ny;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int idx = CI(s, i, j);
            double v = s->diag[idx] * x[idx];
            if (i > 0)      v -= s->au[UI(s, i, j)]     * x[idx - 1];
            if (i < nx - 1) v -= s->au[UI(s, i + 1, j)] * x[idx + 1];
            if (j > 0)      v -= s->av[VI(s, i, j)]     * x[idx - nx];
            if (j < ny - 1) v -= s->av[VI(s, i, j + 1)] * x[idx + nx];
            out[idx] = v;
        }
    }
}

/* Matrix-free diagonal-preconditioned conjugate gradient. */
static int swe_solve_cg(swe *s, const double *b, double *x,
                        double tol, int max_iter, mg_stats *stats)
{
    const int n = s->nx * s->ny;
    double *r = (double *)xmalloc((size_t)n * sizeof(double));
    double *z = (double *)xmalloc((size_t)n * sizeof(double));
    double *p = (double *)xmalloc((size_t)n * sizeof(double));
    double *Ap = (double *)xmalloc((size_t)n * sizeof(double));

    double bnorm2 = 0.0;
    for (int i = 0; i < n; ++i) bnorm2 += b[i] * b[i];
    const double bnorm = sqrt(bnorm2);
    const double denom = (bnorm > 0.0) ? bnorm : 1.0;

    apply_elliptic(s, x, Ap);
    double rnorm2 = 0.0;
    for (int i = 0; i < n; ++i) {
        r[i] = b[i] - Ap[i];
        rnorm2 += r[i] * r[i];
    }
    double rnorm = sqrt(rnorm2);
    const double r0 = rnorm;
    int iter = 0;
    int converged = (rnorm / denom <= tol);

    if (!converged) {
        double rz = 0.0;
        for (int i = 0; i < n; ++i) {
            z[i] = r[i] / s->diag[i];
            p[i] = z[i];
            rz += r[i] * z[i];
        }
        while (iter < max_iter) {
            apply_elliptic(s, p, Ap);
            double pAp = 0.0;
            for (int i = 0; i < n; ++i) pAp += p[i] * Ap[i];
            if (pAp <= 0.0) break;
            const double alpha = rz / pAp;
            rnorm2 = 0.0;
            for (int i = 0; i < n; ++i) {
                x[i] += alpha * p[i];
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
            for (int i = 0; i < n; ++i) {
                z[i] = r[i] / s->diag[i];
                rz_new += r[i] * z[i];
            }
            const double beta = rz_new / rz;
            for (int i = 0; i < n; ++i) {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }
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

    free(r);
    free(z);
    free(p);
    free(Ap);
    return iter;
}

int swe_step(swe *s)
{
    const int nx = s->nx, ny = s->ny;
    const size_t ncell = (size_t)nx * (size_t)ny;
    const size_t nu = (size_t)(nx + 1) * (size_t)ny;
    const size_t nv = (size_t)nx * (size_t)(ny + 1);

    swe_build_system(s);

    /* Warm start from the previous free surface. */
    memcpy(s->znew, s->z, ncell * sizeof(double));

    int iters;
    if (s->solver == SWE_SOLVER_CG) {
        iters = swe_solve_cg(s, s->rhs, s->znew, s->tol, s->max_iter,
                             &s->last_stats);
    } else {
        mg_set_fine_coefficients(s->mg, s->au, s->av, 1.0);
        iters = mg_solve(s->mg, s->rhs, s->znew, s->tol, s->max_iter,
                         &s->last_stats);
    }

    /* Recover the new velocities from the new free surface. */
    const double alpha = 1.0 / (1.0 + s->gamma * s->dt);
    const double gdtx = s->g * s->dt / s->dx * alpha;
    const double gdty = s->g * s->dt / s->dy * alpha;

    memset(s->unew, 0, nu * sizeof(double));
    memset(s->vnew, 0, nv * sizeof(double));

    for (int j = 0; j < ny; ++j) {
        for (int i = 1; i < nx; ++i) {
            s->unew[UI(s, i, j)] = s->ustar[UI(s, i, j)] -
                gdtx * (s->znew[CI(s, i, j)] - s->znew[CI(s, i - 1, j)]);
        }
    }
    for (int j = 1; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            s->vnew[VI(s, i, j)] = s->vstar[VI(s, i, j)] -
                gdty * (s->znew[CI(s, i, j)] - s->znew[CI(s, i, j - 1)]);
        }
    }

    /* Advance the state. */
    double *tmp;
    tmp = s->z; s->z = s->znew; s->znew = tmp;
    tmp = s->u; s->u = s->unew; s->unew = tmp;
    tmp = s->v; s->v = s->vnew; s->vnew = tmp;

    return iters;
}

double swe_total_mass(const swe *s)
{
    double sum = 0.0;
    const int n = s->nx * s->ny;
    for (int k = 0; k < n; ++k) sum += s->z[k];
    return sum * s->dx * s->dy;
}

void swe_exact_seiche(const swe *s, double t, double amp, int mx, int my,
                      double H0, double *zex, double *uex, double *vex)
{
    const int nx = s->nx, ny = s->ny;
    const double Lx = nx * s->dx, Ly = ny * s->dy;
    const double kx = mx * SWE_PI / Lx;
    const double ky = my * SWE_PI / Ly;
    const double omega = sqrt(s->g * H0 * (kx * kx + ky * ky));
    const double ct = cos(omega * t);
    const double st = sin(omega * t);

    if (zex != NULL) {
        for (int j = 0; j < ny; ++j) {
            const double y = (j + 0.5) * s->dy;
            for (int i = 0; i < nx; ++i) {
                const double x = (i + 0.5) * s->dx;
                zex[CI(s, i, j)] =
                    amp * cos(kx * x) * cos(ky * y) * ct;
            }
        }
    }
    if (uex != NULL) {
        const double ucoef = amp * s->g * kx / omega;
        for (int j = 0; j < ny; ++j) {
            const double y = (j + 0.5) * s->dy;
            for (int i = 0; i <= nx; ++i) {
                const double x = i * s->dx;
                uex[UI(s, i, j)] =
                    ucoef * sin(kx * x) * cos(ky * y) * st;
            }
        }
    }
    if (vex != NULL) {
        const double vcoef = amp * s->g * ky / omega;
        for (int j = 0; j <= ny; ++j) {
            const double y = j * s->dy;
            for (int i = 0; i < nx; ++i) {
                const double x = (i + 0.5) * s->dx;
                vex[VI(s, i, j)] =
                    vcoef * cos(kx * x) * sin(ky * y) * st;
            }
        }
    }
}
