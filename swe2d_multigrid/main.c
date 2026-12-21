#include "mg.h"
#include "swe.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void usage(const char *prog)
{
    printf("Usage:\n");
    printf("  %s sim [options]\n", prog);
    printf("  %s bench [options]\n", prog);
    printf("\nCommon options:\n");
    printf("  --nx N          cells in x (default 64)\n");
    printf("  --ny N          cells in y (default 64)\n");
    printf("  --dx X          cell size in x (default 100)\n");
    printf("  --dy Y          cell size in y (default 100)\n");
    printf("  --dt T          time step (default 10)\n");
    printf("  --h0 H          still-water depth (default 10)\n");
    printf("  --amp A         Gaussian free-surface amplitude (default 0.5)\n");
    printf("  --sigma S       Gaussian width (default Lx/10)\n");
    printf("  --gamma G       linear friction coefficient (default 0)\n");
    printf("  --f F           Coriolis parameter (default 0)\n");
    printf("  --advection 0|1 semi-Lagrangian advection (default 1)\n");
    printf("  --sl-substeps N trajectory substeps (default 2)\n");
    printf("  --tol T         elliptic solver relative tolerance (default 1e-10)\n");
    printf("\nsim options:\n");
    printf("  --steps N       number of time steps (default 20)\n");
    printf("  --solver mg|cg  elliptic solver (default mg)\n");
    printf("  --cycle v|w|f   multigrid cycle (default v)\n");
    printf("  --smoother rb|lex  smoother (default rb)\n");
    printf("  --nu1 N         pre-smoothing sweeps (default 2)\n");
    printf("  --nu2 N         post-smoothing sweeps (default 2)\n");
    printf("  --maxiter N     max elliptic iterations (default 50)\n");
    printf("  --out FILE      write final fields to FILE\n");
    printf("  --quiet         suppress per-step output\n");
    printf("\nbench options:\n");
    printf("  --steps N       time steps per configuration (default 10)\n");
}

static double parse_double(const char *s)
{
    return atof(s);
}

static int parse_int(const char *s)
{
    return atoi(s);
}

typedef struct {
    int nx, ny;
    double dx, dy, dt, h0, amp, sigma, gamma, f;
    int steps, advection, sl_substeps, nu1, nu2, max_iter;
    double tol;
    const char *solver;
    const char *cycle;
    const char *smoother;
    const char *out;
    int quiet;
} sim_opts;

static void sim_defaults(sim_opts *o)
{
    o->nx = 64;
    o->ny = 64;
    o->dx = 100.0;
    o->dy = 100.0;
    o->dt = 10.0;
    o->h0 = 10.0;
    o->amp = 0.5;
    o->sigma = -1.0;
    o->gamma = 0.0;
    o->f = 0.0;
    o->steps = 20;
    o->advection = 1;
    o->sl_substeps = 2;
    o->nu1 = 2;
    o->nu2 = 2;
    o->max_iter = 50;
    o->tol = 1e-10;
    o->solver = "mg";
    o->cycle = "v";
    o->smoother = "rb";
    o->out = NULL;
    o->quiet = 0;
}

static int parse_sim_opts(int argc, char **argv, sim_opts *o)
{
    sim_defaults(o);
    for (int i = 0; i < argc; ++i) {
        const char *a = argv[i];
        if (strcmp(a, "--nx") == 0 && i + 1 < argc) o->nx = parse_int(argv[++i]);
        else if (strcmp(a, "--ny") == 0 && i + 1 < argc) o->ny = parse_int(argv[++i]);
        else if (strcmp(a, "--dx") == 0 && i + 1 < argc) o->dx = parse_double(argv[++i]);
        else if (strcmp(a, "--dy") == 0 && i + 1 < argc) o->dy = parse_double(argv[++i]);
        else if (strcmp(a, "--dt") == 0 && i + 1 < argc) o->dt = parse_double(argv[++i]);
        else if (strcmp(a, "--steps") == 0 && i + 1 < argc) o->steps = parse_int(argv[++i]);
        else if (strcmp(a, "--h0") == 0 && i + 1 < argc) o->h0 = parse_double(argv[++i]);
        else if (strcmp(a, "--amp") == 0 && i + 1 < argc) o->amp = parse_double(argv[++i]);
        else if (strcmp(a, "--sigma") == 0 && i + 1 < argc) o->sigma = parse_double(argv[++i]);
        else if (strcmp(a, "--gamma") == 0 && i + 1 < argc) o->gamma = parse_double(argv[++i]);
        else if (strcmp(a, "--f") == 0 && i + 1 < argc) o->f = parse_double(argv[++i]);
        else if (strcmp(a, "--advection") == 0 && i + 1 < argc) o->advection = parse_int(argv[++i]);
        else if (strcmp(a, "--sl-substeps") == 0 && i + 1 < argc) o->sl_substeps = parse_int(argv[++i]);
        else if (strcmp(a, "--tol") == 0 && i + 1 < argc) o->tol = parse_double(argv[++i]);
        else if (strcmp(a, "--maxiter") == 0 && i + 1 < argc) o->max_iter = parse_int(argv[++i]);
        else if (strcmp(a, "--nu1") == 0 && i + 1 < argc) o->nu1 = parse_int(argv[++i]);
        else if (strcmp(a, "--nu2") == 0 && i + 1 < argc) o->nu2 = parse_int(argv[++i]);
        else if (strcmp(a, "--solver") == 0 && i + 1 < argc) o->solver = argv[++i];
        else if (strcmp(a, "--cycle") == 0 && i + 1 < argc) o->cycle = argv[++i];
        else if (strcmp(a, "--smoother") == 0 && i + 1 < argc) o->smoother = argv[++i];
        else if (strcmp(a, "--out") == 0 && i + 1 < argc) o->out = argv[++i];
        else if (strcmp(a, "--quiet") == 0) o->quiet = 1;
        else {
            fprintf(stderr, "Unknown or incomplete option: %s\n", a);
            return -1;
        }
    }
    return 0;
}

static mg_cycle_type parse_cycle(const char *s)
{
    if (strcmp(s, "w") == 0 || strcmp(s, "W") == 0) return MG_CYCLE_W;
    if (strcmp(s, "f") == 0 || strcmp(s, "F") == 0) return MG_CYCLE_F;
    return MG_CYCLE_V;
}

static mg_smoother_type parse_smoother(const char *s)
{
    if (strcmp(s, "lex") == 0 || strcmp(s, "LEX") == 0) return MG_SMOOTH_LEX;
    return MG_SMOOTH_RB;
}

static swe_solver_type parse_solver(const char *s)
{
    if (strcmp(s, "cg") == 0 || strcmp(s, "CG") == 0) return SWE_SOLVER_CG;
    return SWE_SOLVER_GMG;
}

static void configure_swe(swe *s, const sim_opts *o)
{
    s->gamma = o->gamma;
    s->f = o->f;
    s->advection = o->advection;
    s->sl_substeps = o->sl_substeps;
    s->solver = parse_solver(o->solver);
    s->tol = o->tol;
    s->max_iter = (s->solver == SWE_SOLVER_CG) ? (o->max_iter > 2000 ? o->max_iter : 2000)
                                               : o->max_iter;
    s->mg->cycle = parse_cycle(o->cycle);
    s->mg->smoother = parse_smoother(o->smoother);
    s->mg->nu1 = o->nu1;
    s->mg->nu2 = o->nu2;
}

static int write_fields(const swe *s, const char *path)
{
    FILE *fp = fopen(path, "w");
    if (fp == NULL) {
        fprintf(stderr, "cannot open output file %s\n", path);
        return -1;
    }
    fprintf(fp, "# swe2d_multigrid output\n");
    fprintf(fp, "# nx %d ny %d dx %.16g dy %.16g dt %.16g\n",
            s->nx, s->ny, s->dx, s->dy, s->dt);
    fprintf(fp, "# columns: x y z u_cell v_cell\n");
    for (int j = 0; j < s->ny; ++j) {
        const double y = (j + 0.5) * s->dy;
        for (int i = 0; i < s->nx; ++i) {
            const double x = (i + 0.5) * s->dx;
            const int c = i + s->nx * j;
            const double uc = 0.5 * (s->u[i + (s->nx + 1) * j] +
                                     s->u[(i + 1) + (s->nx + 1) * j]);
            const double vc = 0.5 * (s->v[i + s->nx * j] +
                                     s->v[i + s->nx * (j + 1)]);
            fprintf(fp, "%.16e %.16e %.16e %.16e %.16e\n",
                    x, y, s->z[c], uc, vc);
        }
    }
    fclose(fp);
    return 0;
}

static int run_sim(int argc, char **argv)
{
    sim_opts o;
    if (parse_sim_opts(argc, argv, &o) != 0) return 1;
    if (o.sigma <= 0.0) o.sigma = (o.nx * o.dx) / 10.0;

    swe *s = swe_create(o.nx, o.ny, o.dx, o.dy, o.dt, 9.81);
    if (s == NULL) return 1;
    configure_swe(s, &o);
    swe_set_flat_bottom(s, o.h0);
    swe_set_initial_gaussian(s, o.amp, o.sigma);

    const double m0 = swe_total_mass(s);
    int all_conv = 1;
    int max_it = 0;
    printf("swe2d_multigrid: %dx%d grid, dx=%g dy=%g dt=%g, %d steps\n",
           o.nx, o.ny, o.dx, o.dy, o.dt, o.steps);
    printf("solver=%s cycle=%s smoother=%s nu1=%d nu2=%d tol=%.2e "
           "advection=%d\n",
           o.solver, o.cycle, o.smoother, o.nu1, o.nu2, o.tol, o.advection);

    for (int step = 1; step <= o.steps; ++step) {
        const int it = swe_step(s);
        if (it < 0 || !s->last_stats.converged) all_conv = 0;
        if (it > max_it) max_it = it;
        if (!o.quiet) {
            const double m = swe_total_mass(s);
            const double drift = (m0 != 0.0) ? fabs(m - m0) / fabs(m0) : fabs(m);
            printf("step %4d  t=%9.3f  iters=%3d  rel_res=%.2e  "
                   "mass_drift=%.2e\n",
                   step, step * o.dt, it, s->last_stats.rel_final, drift);
        }
    }

    const double m1 = swe_total_mass(s);
    const double drift = (m0 != 0.0) ? fabs(m1 - m0) / fabs(m0) : fabs(m1);
    printf("summary: all_converged=%d  max_iters=%d  final_mass_drift=%.3e\n",
           all_conv, max_it, drift);

    int rc = 0;
    if (o.out != NULL) {
        rc = write_fields(s, o.out);
    }
    swe_free(s);
    return (all_conv && rc == 0) ? 0 : 1;
}

static int run_bench(int argc, char **argv)
{
    sim_opts o;
    if (parse_sim_opts(argc, argv, &o) != 0) return 1;
    if (o.sigma <= 0.0) o.sigma = (o.nx * o.dx) / 10.0;
    if (o.steps <= 0) o.steps = 10;

    typedef struct {
        const char *name;
        swe_solver_type solver;
        mg_cycle_type cycle;
    } cfg;
    const cfg cfgs[4] = {
        {"GMG V-cycle", SWE_SOLVER_GMG, MG_CYCLE_V},
        {"GMG W-cycle", SWE_SOLVER_GMG, MG_CYCLE_W},
        {"GMG F-cycle", SWE_SOLVER_GMG, MG_CYCLE_F},
        {"Jacobi-PCG ", SWE_SOLVER_CG,  MG_CYCLE_V},
    };

    printf("swe2d_multigrid benchmark: %dx%d grid, dx=%g dy=%g dt=%g, "
           "%d steps, tol=%.2e\n",
           o.nx, o.ny, o.dx, o.dy, o.dt, o.steps, o.tol);
    printf("%-12s %10s %10s %10s %10s %12s %12s\n",
           "method", "time[s]", "avg_iter", "max_iter", "conv", "massdrift", "max_drift");

    for (int c = 0; c < 4; ++c) {
        swe *s = swe_create(o.nx, o.ny, o.dx, o.dy, o.dt, 9.81);
        if (s == NULL) continue;
        sim_opts oc = o;
        oc.solver = (cfgs[c].solver == SWE_SOLVER_CG) ? "cg" : "mg";
        oc.cycle = (cfgs[c].cycle == MG_CYCLE_W) ? "w" :
                   (cfgs[c].cycle == MG_CYCLE_F) ? "f" : "v";
        oc.max_iter = (cfgs[c].solver == SWE_SOLVER_CG) ? 2000 : 100;
        configure_swe(s, &oc);
        swe_set_flat_bottom(s, o.h0);
        swe_set_initial_gaussian(s, o.amp, o.sigma);

        const double m0 = swe_total_mass(s);
        int total_it = 0, max_it = 0, all_conv = 1;
        double max_drift = 0.0;
        const clock_t t0 = clock();
        for (int step = 0; step < o.steps; ++step) {
            const int it = swe_step(s);
            if (it < 0 || !s->last_stats.converged) all_conv = 0;
            total_it += (it > 0) ? it : 0;
            if (it > max_it) max_it = it;
            const double m = swe_total_mass(s);
            const double d = (m0 != 0.0) ? fabs(m - m0) / fabs(m0) : fabs(m);
            if (d > max_drift) max_drift = d;
        }
        const clock_t t1 = clock();
        const double sec = (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
        const double m1 = swe_total_mass(s);
        const double final_drift = (m0 != 0.0) ? fabs(m1 - m0) / fabs(m0) : fabs(m1);

        printf("%-12s %10.4f %10.1f %10d %10d %12.3e %12.3e\n",
               cfgs[c].name, sec,
               (double)total_it / (double)o.steps, max_it, all_conv,
               final_drift, max_drift);
        swe_free(s);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "sim") == 0) {
        return run_sim(argc - 2, argv + 2);
    }
    if (strcmp(argv[1], "bench") == 0) {
        return run_bench(argc - 2, argv + 2);
    }
    if (strcmp(argv[1], "help") == 0 || strcmp(argv[1], "--help") == 0 ||
        strcmp(argv[1], "-h") == 0) {
        usage(argv[0]);
        return 0;
    }
    fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    usage(argv[0]);
    return 1;
}
