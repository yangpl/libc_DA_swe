#!/usr/bin/env python3
"""Generate figures for swe2d_multigrid from actual solver runs.

The script runs ./swe_gmg (sim and bench modes), reads the field dumps and
stdout diagnostics, and writes PNG figures into figures/.  It requires numpy
and matplotlib, and expects swe_gmg to have been built with `make`.

Usage:
    python3 scripts/plot_results.py
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "swe_gmg"
FIGDIR = ROOT / "figures"

# Colourblind-safe Okabe-Ito palette.
C_BLACK = "#000000"
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"

METHODS = ("GMG V-cycle", "GMG W-cycle", "GMG F-cycle", "Jacobi-PCG")

# Simulation configuration used for the free-surface and diagnostic figures.
SIM_ARGS = [
    "--nx", "128",
    "--ny", "128",
    "--dx", "100",
    "--dy", "100",
    "--dt", "10",
    "--h0", "10",
    "--amp", "0.5",
    "--tol", "1e-10",
]
SNAPSHOT_STEPS = (0, 10, 20, 40)   # t = 0, 100, 200, 400 s
TOTAL_STEPS = 40

GRID_SIZES = (32, 64, 128, 256)
DOMAIN_LENGTH = 12800.0            # m, fixed physical domain for refinement
BENCH_STEPS = 5
DT_VALUES = (10, 25, 50, 100, 200)  # s, fixed 128 x 128 grid

STEP_RE = re.compile(
    r"^step\s+(\d+)\s+t=\s*([-+0-9.eE]+)\s+iters=\s*(\d+)"
    r"\s+rel_res=\s*([-+0-9.eE]+)\s+mass_drift=\s*([-+0-9.eE]+)"
)


def run(cmd: list[str]) -> str:
    """Run a command in the repository root and return stdout."""
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "command failed with exit code "
            f"{proc.returncode}: {' '.join(str(c) for c in cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout


def parse_sim_log(text: str) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for line in text.splitlines():
        match = STEP_RE.match(line)
        if match:
            rows.append(
                {
                    "step": int(match.group(1)),
                    "t": float(match.group(2)),
                    "iters": int(match.group(3)),
                    "rel_res": float(match.group(4)),
                    "mass_drift": float(match.group(5)),
                }
            )
    if not rows:
        raise RuntimeError("no step diagnostics parsed from swe_gmg sim output")
    return rows


def parse_bench(text: str) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        if not (line.startswith("GMG ") or line.startswith("Jacobi-PCG")):
            continue
        parts = line.split()
        method = " ".join(parts[:-6])
        values = parts[-6:]
        rows[method] = {
            "time": float(values[0]),
            "avg_iter": float(values[1]),
            "max_iter": int(values[2]),
            "conv": int(values[3]),
            "massdrift": float(values[4]),
            "max_drift": float(values[5]),
        }
    missing = [m for m in METHODS if m not in rows]
    if missing:
        raise RuntimeError(f"missing benchmark methods: {missing}\n{text}")
    for method in METHODS:
        if rows[method]["conv"] != 1:
            raise RuntimeError(f"benchmark did not converge for {method}:\n{text}")
    return rows


def read_fields(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        header = [fh.readline() for _ in range(3)]
    match = re.search(
        r"#\s*nx\s+(\d+)\s+ny\s+(\d+)\s+dx\s+([-+0-9.eE]+)"
        r"\s+dy\s+([-+0-9.eE]+)\s+dt\s+([-+0-9.eE]+)",
        header[1],
    )
    if not match:
        raise RuntimeError(f"could not parse header of {path}: {header[1]!r}")
    nx, ny = int(match.group(1)), int(match.group(2))
    dx, dy, dt = float(match.group(3)), float(match.group(4)), float(match.group(5))

    data = np.loadtxt(path, comments="#")
    if data.ndim != 2 or data.shape != (nx * ny, 5):
        raise RuntimeError(f"unexpected field array shape in {path}: {data.shape}")

    def field(col: int) -> np.ndarray:
        return data[:, col].reshape(ny, nx)

    return {
        "nx": nx,
        "ny": ny,
        "dx": dx,
        "dy": dy,
        "dt": dt,
        "x": field(0),
        "y": field(1),
        "z": field(2),
        "u": field(3),
        "v": field(4),
    }


def style_axes(ax: plt.Axes, *, log: bool = False) -> None:
    ax.grid(True, which="major", color="0.86", linewidth=0.8)
    if log:
        ax.grid(True, which="minor", color="0.93", linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_free_surface(snaps: dict[int, dict[str, object]]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 9.6), layout="constrained")
    vmax = max(float(np.max(np.abs(f["z"]))) for f in snaps.values())
    vmax = np.ceil(vmax * 10.0) / 10.0
    norm = Normalize(vmin=-vmax, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r")

    image = None
    for ax, (step, f) in zip(axes.flat, snaps.items()):
        lx = f["nx"] * f["dx"] / 1000.0
        ly = f["ny"] * f["dy"] / 1000.0
        image = ax.imshow(
            f["z"],
            origin="lower",
            extent=(0.0, lx, 0.0, ly),
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            aspect="equal",
        )
        t = step * f["dt"]
        ax.set_title(
            f"t = {t:g} s  (max |z| = {np.max(np.abs(f['z'])):.3f} m)",
            fontsize=10.5,
        )
        ax.set_xlabel("x [km]")
        ax.set_ylabel("y [km]")
        ax.set_xlim(0.0, lx)
        ax.set_ylim(0.0, ly)

    assert image is not None
    cbar = fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        shrink=0.9,
        pad=0.02,
    )
    cbar.set_label("free-surface elevation z [m]")
    fig.suptitle(
        "Closed-basin Gaussian bump: free-surface evolution",
        fontsize=13,
        fontweight="bold",
    )

    path = FIGDIR / "free_surface_evolution.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_diagnostics(
    snaps: dict[int, dict[str, object]],
    diag: list[dict[str, float]],
) -> Path:
    fig, (ax_profile, ax_diag) = plt.subplots(
        1, 2, figsize=(11.0, 4.6), layout="constrained"
    )

    first = next(iter(snaps.values()))
    j = int(
        np.argmin(
            np.abs(first["y"][:, 0] - 0.5 * first["ny"] * first["dy"])
        )
    )
    y_mid_km = first["y"][j, 0] / 1000.0
    profile_colors = (C_BLACK, C_BLUE, C_ORANGE, C_GREEN)

    for (step, f), color in zip(snaps.items(), profile_colors):
        t = step * f["dt"]
        ax_profile.plot(
            f["x"][j] / 1000.0,
            f["z"][j],
            color=color,
            linewidth=1.8,
            label=f"t = {t:g} s",
        )
    ax_profile.axhline(0.0, color="0.75", linewidth=0.8, zorder=0)
    ax_profile.set_xlabel("x [km]")
    ax_profile.set_ylabel("free-surface elevation z [m]")
    ax_profile.set_title(f"Free surface along y = {y_mid_km:.2f} km")
    ax_profile.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)
    style_axes(ax_profile)

    t = np.array([row["t"] for row in diag])
    mass = np.array([row["mass_drift"] for row in diag])
    res = np.array([row["rel_res"] for row in diag])
    ax_diag.semilogy(t, mass, color=C_BLUE, linewidth=1.6,
                     label="relative mass drift")
    ax_diag.semilogy(t, res, color=C_VERM, linewidth=1.6,
                     label="relative residual")
    ax_diag.set_xlabel("time [s]")
    ax_diag.set_ylabel("dimensionless")
    ax_diag.set_title("Conservation and elliptic convergence")
    ax_diag.legend(frameon=False, loc="upper right", fontsize=8.5)
    style_axes(ax_diag, log=True)

    iters = sorted({row["iters"] for row in diag})
    it_text = str(iters[0]) if len(iters) == 1 else f"{iters[0]}-{iters[-1]}"
    ax_diag.text(
        0.03,
        0.92,
        f"GMG V-cycle: {it_text} iterations/step\n"
        f"max mass drift = {mass.max():.2e}",
        transform=ax_diag.transAxes,
        fontsize=8.5,
        color="0.35",
        va="top",
    )

    fig.suptitle(
        "Gaussian-bump simulation diagnostics (128 x 128, dt = 10 s)",
        fontsize=12,
        fontweight="bold",
    )
    path = FIGDIR / "simulation_diagnostics.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_benchmarks(
    grid_results: dict[int, dict[str, dict[str, float]]],
    dt_results: dict[int, dict[str, dict[str, float]]],
) -> Path:
    fig, (ax_grid, ax_dt) = plt.subplots(
        1, 2, figsize=(11.0, 4.6), layout="constrained"
    )
    styles = {
        "GMG V-cycle": (C_BLUE, "o"),
        "GMG W-cycle": (C_GREEN, "s"),
        "GMG F-cycle": (C_ORANGE, "^"),
        "Jacobi-PCG": (C_VERM, "D"),
    }

    for method, (color, marker) in styles.items():
        ys = [grid_results[n][method]["avg_iter"] for n in GRID_SIZES]
        ax_grid.plot(
            GRID_SIZES,
            ys,
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=5,
            label=method,
        )
    ax_grid.set_xscale("log", base=2)
    ax_grid.set_yscale("log")
    ax_grid.set_xticks(GRID_SIZES)
    ax_grid.set_xticklabels([str(n) for n in GRID_SIZES])
    ax_grid.xaxis.set_minor_formatter(NullFormatter())
    ax_grid.yaxis.set_minor_formatter(NullFormatter())
    ax_grid.set_yticks([10, 20, 50, 100, 200, 500])
    ax_grid.set_yticklabels(["10", "20", "50", "100", "200", "500"])
    ax_grid.set_ylim(5.0, 700.0)
    ax_grid.set_xlabel("grid size n (n x n)")
    ax_grid.set_ylabel("average elliptic iterations per step")
    ax_grid.set_title("Grid refinement at fixed domain (dt = 100 s)")
    ax_grid.legend(frameon=False, loc="upper left", fontsize=8.5)
    style_axes(ax_grid, log=True)

    for method, (color, marker) in styles.items():
        ys = [dt_results[dt][method]["avg_iter"] for dt in DT_VALUES]
        ax_dt.plot(
            DT_VALUES,
            ys,
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=5,
            label=method,
        )
    ax_dt.set_xscale("log")
    ax_dt.set_yscale("log")
    ax_dt.set_xticks(DT_VALUES)
    ax_dt.set_xticklabels([str(dt) for dt in DT_VALUES])
    ax_dt.xaxis.set_minor_formatter(NullFormatter())
    ax_dt.yaxis.set_minor_formatter(NullFormatter())
    ax_dt.set_yticks([10, 20, 50, 100, 200, 500])
    ax_dt.set_yticklabels(["10", "20", "50", "100", "200", "500"])
    ax_dt.set_ylim(5.0, 700.0)
    ax_dt.set_xlabel("time step dt [s]")
    ax_dt.set_ylabel("average elliptic iterations per step")
    ax_dt.set_title("Time-step sensitivity (128 x 128 grid)")
    ax_dt.legend(frameon=False, loc="upper left", fontsize=8.5)
    style_axes(ax_dt, log=True)

    fig.suptitle(
        "Elliptic solver iterations: GMG versus Jacobi-PCG",
        fontsize=12,
        fontweight="bold",
    )
    path = FIGDIR / "benchmark_iterations.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path



def run_solver_comparison() -> dict[str, object]:
    """Run identical simulations with GMG and Jacobi-PCG and compare fields."""
    logs: dict[str, list[dict[str, float]]] = {}
    fields: dict[str, dict[str, object]] = {}
    with tempfile.TemporaryDirectory(prefix="swe2d_compare_") as tmp:
        tmpdir = Path(tmp)
        for solver in ("mg", "cg"):
            out = tmpdir / f"fields_{solver}.dat"
            cmd = [
                BIN,
                "sim",
                *SIM_ARGS,
                "--steps",
                str(TOTAL_STEPS),
                "--solver",
                solver,
                "--out",
                str(out),
            ]
            if solver == "cg":
                cmd.extend(["--maxiter", "2000"])
            text = run(cmd)
            if "all_converged=1" not in text:
                raise RuntimeError(
                    f"{solver} simulation did not converge:\n{text}"
                )
            logs[solver] = parse_sim_log(text)
            fields[solver] = read_fields(out)

    mg = fields["mg"]
    cg = fields["cg"]
    diff = {
        name: mg[name] - cg[name] for name in ("z", "u", "v")
    }
    stats = {}
    for name, d in diff.items():
        ref = float(np.linalg.norm(mg[name]))
        stats[name] = {
            "max_abs": float(np.max(np.abs(d))),
            "rel_l2": float(np.linalg.norm(d) / ref) if ref > 0.0 else 0.0,
        }
    return {
        "logs": logs,
        "fields": fields,
        "diff": diff,
        "stats": stats,
    }


def plot_solver_comparison(comp: dict[str, object]) -> Path:
    logs = comp["logs"]
    fields = comp["fields"]
    diff = comp["diff"]
    stats = comp["stats"]
    mg = fields["mg"]
    lx = mg["nx"] * mg["dx"] / 1000.0
    ly = mg["ny"] * mg["dy"] / 1000.0

    fig, (ax_diff, ax_iter, ax_mass) = plt.subplots(
        1, 3, figsize=(15.0, 4.5), layout="constrained"
    )

    dz = diff["z"]
    vmax = float(np.max(np.abs(dz)))
    if vmax == 0.0:
        vmax = 1.0
    image = ax_diff.imshow(
        dz,
        origin="lower",
        extent=(0.0, lx, 0.0, ly),
        cmap="RdBu_r",
        norm=Normalize(vmin=-vmax, vmax=vmax),
        interpolation="nearest",
        aspect="equal",
    )
    cbar = fig.colorbar(image, ax=ax_diff, shrink=0.86, pad=0.02)
    cbar.set_label(r"$z_{\mathrm{GMG}} - z_{\mathrm{CG}}$ [m]")
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1e"))
    ax_diff.set_xlabel("x [km]")
    ax_diff.set_ylabel("y [km]")
    ax_diff.set_title("Final free-surface difference")
    ax_diff.text(
        0.03,
        0.97,
        f"max |Δz| = {stats['z']['max_abs']:.2e} m\n"
        f"rel. L2 = {stats['z']['rel_l2']:.2e}",
        transform=ax_diff.transAxes,
        fontsize=8.5,
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    colors = {"mg": C_BLUE, "cg": C_VERM}
    labels = {"mg": "GMG V-cycle", "cg": "Jacobi-PCG"}
    for solver in ("mg", "cg"):
        rows = logs[solver]
        t = np.array([row["t"] for row in rows])
        iters = np.array([row["iters"] for row in rows])
        mass = np.array([row["mass_drift"] for row in rows])
        ax_iter.plot(
            t,
            iters,
            color=colors[solver],
            linewidth=1.6,
            label=labels[solver],
        )
        ax_mass.semilogy(
            t,
            mass,
            color=colors[solver],
            linewidth=1.6,
            label=labels[solver],
        )

    ax_iter.set_xlabel("time [s]")
    ax_iter.set_ylabel("elliptic iterations per step")
    ax_iter.set_title("Iterations per time step")
    ax_iter.set_ylim(bottom=0.0)
    ax_iter.legend(frameon=False, loc="lower right", fontsize=8.5)
    style_axes(ax_iter)

    ax_mass.set_xlabel("time [s]")
    ax_mass.set_ylabel("relative mass drift")
    ax_mass.set_title("Mass conservation")
    ax_mass.legend(frameon=False, loc="upper left", fontsize=8.5)
    style_axes(ax_mass, log=True)

    max_mg = max(row["iters"] for row in logs["mg"])
    max_cg = max(row["iters"] for row in logs["cg"])
    ax_iter.text(
        0.03,
        0.97,
        f"max iterations: GMG {max_mg}, CG {max_cg}",
        transform=ax_iter.transAxes,
        fontsize=8.5,
        va="top",
        color="0.35",
    )
    final_mg = logs["mg"][-1]["mass_drift"]
    final_cg = logs["cg"][-1]["mass_drift"]
    ax_mass.text(
        0.97,
        0.05,
        f"final drift: GMG {final_mg:.2e}\n"
        f"                 CG  {final_cg:.2e}",
        transform=ax_mass.transAxes,
        fontsize=8.5,
        va="bottom",
        ha="right",
        color="0.35",
    )

    fig.suptitle(
        "GMG versus Jacobi-PCG: 128 x 128 grid, dt = 10 s, 40 steps, "
        "tol = 1e-10",
        fontsize=12,
        fontweight="bold",
    )
    path = FIGDIR / "gmg_vs_cg_comparison.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    if not BIN.exists():
        raise SystemExit(f"{BIN} not found; build it first with `make`")
    FIGDIR.mkdir(parents=True, exist_ok=True)

    # Run one full simulation for the per-step diagnostics.
    diag_text = run([BIN, "sim", *SIM_ARGS, "--steps", str(TOTAL_STEPS)])
    if "all_converged=1" not in diag_text:
        raise RuntimeError(f"simulation did not converge:\n{diag_text}")
    diag = parse_sim_log(diag_text)

    # Write snapshots at the selected times with short, quiet runs.
    snaps: dict[int, dict[str, object]] = {}
    with tempfile.TemporaryDirectory(prefix="swe2d_plots_") as tmp:
        tmpdir = Path(tmp)
        for step in SNAPSHOT_STEPS:
            out = tmpdir / f"snapshot_{step}.dat"
            run(
                [
                    BIN,
                    "sim",
                    *SIM_ARGS,
                    "--steps",
                    str(step),
                    "--quiet",
                    "--out",
                    str(out),
                ]
            )
            snaps[step] = read_fields(out)

    # Benchmark the elliptic solvers on a fixed physical domain and on a
    # fixed grid with varying dt.
    grid_results: dict[int, dict[str, dict[str, float]]] = {}
    for n in GRID_SIZES:
        dx = DOMAIN_LENGTH / n
        grid_results[n] = parse_bench(
            run(
                [
                    BIN,
                    "bench",
                    "--nx", str(n),
                    "--ny", str(n),
                    "--dx", str(dx),
                    "--dy", str(dx),
                    "--dt", "100",
                    "--steps", str(BENCH_STEPS),
                    "--tol", "1e-10",
                ]
            )
        )

    dt_results: dict[int, dict[str, dict[str, float]]] = {}
    for dt in DT_VALUES:
        dt_results[dt] = parse_bench(
            run(
                [
                    BIN,
                    "bench",
                    "--nx", "128",
                    "--ny", "128",
                    "--dx", "100",
                    "--dy", "100",
                    "--dt", str(dt),
                    "--steps", str(BENCH_STEPS),
                    "--tol", "1e-10",
                ]
            )
        )

    comparison = run_solver_comparison()

    paths = [
        plot_free_surface(snaps),
        plot_diagnostics(snaps, diag),
        plot_benchmarks(grid_results, dt_results),
        plot_solver_comparison(comparison),
    ]

    print("Generated figures:")
    for path in paths:
        print(f"  {path.relative_to(ROOT)}")

    print("\nBenchmark data (average iterations per step):")
    header = f"{'grid':>6}  " + "  ".join(f"{m:>12}" for m in METHODS)
    print(header)
    for n in GRID_SIZES:
        values = "  ".join(
            f"{grid_results[n][m]['avg_iter']:12.1f}" for m in METHODS
        )
        print(f"{n:>6}  {values}")

    print("\nTime-step data at 128 x 128 (average iterations per step):")
    print(f"{'dt[s]':>6}  " + "  ".join(f"{m:>12}" for m in METHODS))
    for dt in DT_VALUES:
        values = "  ".join(
            f"{dt_results[dt][m]['avg_iter']:12.1f}" for m in METHODS
        )
        print(f"{dt:>6}  {values}")

    print(
        f"\nSimulation diagnostics: {len(diag)} steps, "
        f"iterations/step = {sorted({row['iters'] for row in diag})}, "
        f"max mass drift = {max(row['mass_drift'] for row in diag):.3e}"
    )

    print("\nGMG vs Jacobi-PCG comparison (128 x 128, 40 steps):")
    for solver in ("mg", "cg"):
        rows = comparison["logs"][solver]
        print(
            f"  {solver.upper():>2}: max_iters={max(r['iters'] for r in rows)}, "
            f"final_mass_drift={rows[-1]['mass_drift']:.3e}"
        )
    for name in ("z", "u", "v"):
        st = comparison["stats"][name]
        print(
            f"  field {name}: max_abs_diff={st['max_abs']:.3e}, "
            f"rel_l2_diff={st['rel_l2']:.3e}"
        )


if __name__ == "__main__":
    main()
