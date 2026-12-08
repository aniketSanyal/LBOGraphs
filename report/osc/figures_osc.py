"""Figures for the learnable-times / oscillatory-kernel report (report/osc/main.tex)."""
import glob
import json
import os
import sys

import matplotlib
import numpy as np
import scipy.sparse as sp
import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.linalg import eigh
from scipy.sparse.linalg import expm_multiply

CODE = r"d:\Work\Graphs\code"
RES = os.path.join(CODE, "cluster_results", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, CODE)
from equations import BeamEquation, DiffusionEquation, DrivenPendulum, DuffingOscillator, Equation, \
    MeshDomain, ReactionDiffusion  # noqa: E402

# ---- style (validated categorical order from report/figures.py) --------------------------------
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "lines.linewidth": 1.6,
    "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


# ---- meshes and data, exactly as benchmark_encoder_decoder.ipynb -----------------------------
def sphere():
    return MeshDomain.sphere(subdivisions=3)


def torus():
    return MeshDomain.torus(major_radius=1.0, minor_radius=0.3, major_sections=40, minor_sections=16)


def eigenbasis(dom):
    mass = dom.mass_diagonal
    Minv = sp.diags(1 / np.sqrt(mass))
    values, vectors = eigh((Minv @ dom.stiffness @ Minv).toarray())
    return np.clip(values, 0, None), Minv @ vectors


class PointwiseODE(Equation):
    def __init__(self, ode):
        super().__init__()
        self.ode = ode

    def evolution(self, t, state):
        return self.ode.evolution(t, state.reshape(2, -1)).ravel()


def noise_ic(dom, rng):
    field = expm_multiply(0.02 * dom.laplacian, rng.normal(size=dom.n_points))
    field = field - (dom.mass_diagonal @ field) / dom.mass_diagonal.sum()
    return field / np.abs(field).max()


def solve(dom, system, u0):
    n = dom.n_points
    if system in ("Pendulum", "Duffing"):
        amp = 2.0 if system == "Pendulum" else 1.0
        ode = DrivenPendulum(c=0.2) if system == "Pendulum" else DuffingOscillator(c=0.2)
        x0 = amp * u0
        sol = PointwiseODE(ode).solve([0, 3.0], state0=np.concatenate([x0, 0 * x0]), t_eval=[3.0],
                                      rtol=1e-8, atol=1e-8)
        return x0, sol.y[:n, -1]
    if system == "Beam":
        eq = BeamEquation(dom, EI=0.04, rho_A=1.0)
        eq.set_initial_condition(w0=u0, wdot0=np.zeros_like(u0))
        return u0, eq.solve([0, 1.0], t_eval=[1.0]).y[:n, -1]
    eq = DiffusionEquation(dom, D=0.1) if system == "Diffusion" else ReactionDiffusion(dom, D=0.1, k=0.5)
    eq.set_initial_condition(y0=u0)
    return u0, eq.solve([0, 1.0], t_eval=[1.0]).y[:, -1]


def draw_field(ax, dom, values, lim, elev=25, azim=-60):
    tris = dom.points[dom.faces]
    face_values = values[dom.faces].mean(1)
    cmap = plt.get_cmap("RdBu_r")
    colors = cmap(0.5 + 0.5 * np.clip(face_values / lim, -1, 1))
    ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolors="none", linewidths=0))
    r = np.abs(dom.points).max()
    ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


SYSTEMS = ["Pendulum", "Duffing", "Diffusion", "Reaction-Diffusion", "Beam"]


def fig_samples():
    domains = {"Sphere": sphere(), "Torus": torus()}
    for name, dom in domains.items():
        rng = np.random.default_rng(0)
        u0 = noise_ic(dom, rng)
        fig = plt.figure(figsize=(7.2, 3.3))
        elev = 25 if name == "Sphere" else 55
        for j, system in enumerate(SYSTEMS):
            x0, xT = solve(dom, system, u0)
            lim = max(np.abs(x0).max(), np.abs(xT).max())
            for i, (values, label) in enumerate([(x0, "$u(0)$"), (xT, "$u(T)$")]):
                ax = fig.add_subplot(2, 5, 1 + j + 5 * i, projection="3d")
                ax.grid(False)
                draw_field(ax, dom, values, lim, elev=elev)
                if i == 0:
                    ax.set_title(system, fontsize=8.5, pad=-2)
                ax.text2D(0.02, 0.9, label, transform=ax.transAxes, fontsize=8, color=INK2)
                ax.text2D(0.5, -0.02, f"max |u| = {np.abs(values).max():.2f}", transform=ax.transAxes,
                          fontsize=6.5, color=MUTED, ha="center")
        fig.subplots_adjust(wspace=-0.15, hspace=0.05, left=0, right=1, top=0.93, bottom=0.02)
        save(fig, f"samples_{name.lower()}.png")


def fig_spectrum():
    dom = sphere()
    lam, _ = eigenbasis(dom)
    tor_lam, _ = eigenbasis(torus())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ax = axes[0]
    grid = np.logspace(np.log10(1 / lam[-1]), np.log10(3 / lam[1]), 12)
    x = np.linspace(0, lam[-1], 800)
    for t in grid:
        ax.plot(x, np.exp(-t * x), color=GRID if t != grid[0] else GRID, lw=1.0, zorder=1)
    ax.plot([], [], color=GRID, lw=1.0, label=r"heat basis $e^{-t_r\lambda}$ (12 times)")
    ax.plot(x, np.exp(-0.1 * x), color=BLUE, lw=2, label=r"diffusion: $e^{-DT\lambda}$, $DT=0.1$", zorder=3)
    ax.plot(x, np.cos(0.2 * x), color=ORANGE, lw=1.4, label=r"beam: $\cos(0.2\,\lambda)$", zorder=2)
    ax.axvline(lam[95], color=INK2, lw=0.8, ls="--")
    ax.text(lam[95] + 4, -0.93, "96 modes", fontsize=7, color=INK2)
    ax.set_xlabel(r"eigenvalue $\lambda$ (sphere)")
    ax.set_ylabel("multiplier of mode $\\lambda$")
    ax.set_title("Exact solution operators, per eigenmode")
    ax.set_ylim(-1.1, 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6.8, ncol=2)

    ax = axes[1]
    k = np.arange(len(lam))
    ax.plot(k, lam, color=BLUE, label="sphere (642 vertices)")
    ax.plot(np.arange(len(tor_lam)), tor_lam, color=ORANGE, label="torus (640 vertices)")
    ax.axvline(95, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("mode index $k$")
    ax.set_ylabel(r"$\lambda_k$")
    ax.set_title("Laplace-Beltrami spectrum of the meshes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    fig.tight_layout()
    save(fig, "spectrum.png")
    return lam, tor_lam


def load(job):
    f = glob.glob(os.path.join(RES, f"ed_benchmark*_{job}.json"))[0]
    d = json.load(open(f))
    s = list(d["results"])[0]
    m = list(d["results"][s])
    return s, d, m


def fig_frequencies():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=False)
    for ax, (job_old, job_new, title) in zip(axes, [(2066601, 2067115, "Sphere / Beam"),
                                                     (2066606, 2067120, "Torus / Beam")]):
        for job, color, label, dy in [(job_old, YELLOW, "osc, scale lr 1e-3", 0.12),
                                      (job_new, BLUE, "osc, scale lr 1e-2", -0.12)]:
            s, d, _ = load(job)
            row = d["results"][s]["Ours-ED+skip-osc"]
            init = np.array(row["initial_frequencies"])
            learned = np.array(row["learned_frequencies"])
            for b in range(4):
                ax.scatter(learned[b], np.full(6, b + 1 + dy), s=22, color=color, edgecolor="white",
                           linewidth=0.6, zorder=3, label=label if b == 0 else None)
        for b in range(4):
            ax.scatter(init[b], np.full(6, b + 1), s=14, marker="|", color=INK2, zorder=2,
                       label="initial value" if b == 0 else None)
        for h in (0.2, 0.4, 0.6, 0.8, 1.0):
            ax.axvline(h, color=ORANGE if h == 0.2 else GRID, lw=1.2 if h == 0.2 else 0.8, zorder=1)
        ax.text(0.205, 4.45, r"exact $\omega=0.2$", color=ORANGE, fontsize=7)
        ax.set_yticks([1, 2, 3, 4]); ax.set_yticklabels([f"block {b}" for b in range(1, 5)])
        ax.set_ylim(0.6, 4.6)
        ax.set_xlabel(r"frequency $\omega_p$")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right", fontsize=6.5, ncol=1, bbox_to_anchor=(1.0, -0.02))
    fig.tight_layout()
    save(fig, "frequencies.png")


def fig_curves():
    pairs = [("Sphere/Beam", 2066341, 2067105, 2066601, 2067115),
             ("Sphere/Pendulum", 2066337, 2067101, 2066597, 2067111),
             ("Sphere/Diffusion", 2066339, 2067103, 2066599, 2067113)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, (title, lt96, ltall, osc3, osc2) in zip(axes, pairs):
        for job, model, color, label in [(lt96, "Ours-ED+skip-LT", YELLOW, "LT, 96 modes, 1e-3"),
                                         (ltall, "Ours-ED+skip-LT", MAGENTA, "LT, all modes, 1e-2"),
                                         (osc3, "Ours-ED+skip-osc", AQUA, "osc, all modes, 1e-3"),
                                         (osc2, "Ours-ED+skip-osc", BLUE, "osc, all modes, 1e-2")]:
            s, d, _ = load(job)
            te = d["histories"][s][model]["test_error"]
            ax.plot(np.arange(1, len(te) + 1), te, color=color, lw=1.3, label=label)
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_title(title)
    axes[0].set_ylabel("test relative $L^2$ error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "curves.png")


def fig_summary():
    base = {s: d for s, d, _ in (load(j) for j in range(2016358, 2016368))}
    base = {}
    for j in range(2016358, 2016368):
        s, d, _ = load(j)
        base[s] = d["results"][s]
    new = {}
    for j in range(2067101, 2067121):
        s, d, m = load(j)
        new.setdefault(s, {}).update(d["results"][s])
    systems = [f"{dm}/{sy}" for dm in ("Sphere", "Torus") for sy in SYSTEMS]
    series = [("SFNO / FNO2d", ORANGE, "D", lambda s: base[s]["SFNO" if s.startswith("Sphere") else "FNO2d"]),
              ("FNO (1D)", AQUA, "s", lambda s: base[s]["FNO"]),
              ("Ours-ED+skip (fixed t, 96 modes)", YELLOW, "^", lambda s: base[s]["Ours-ED+skip"]),
              ("LT, all modes, scale lr 1e-2", MAGENTA, "v", lambda s: new[s]["Ours-ED+skip-LT"]),
              ("osc, all modes, scale lr 1e-2", BLUE, "o", lambda s: new[s]["Ours-ED+skip-osc"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(systems))[::-1]
    for k, (label, color, marker, get) in enumerate(series):
        vals = [get(s)["final_error"] for s in systems]
        ax.scatter(vals, y + (k - 2) * 0.12, color=color, marker=marker, s=26, edgecolor="white",
                   linewidth=0.6, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(y); ax.set_yticklabels(systems)
    ax.axhline(4.5, color=MUTED, lw=0.6)
    ax.set_xlabel("final test relative $L^2$ error (log scale, lower is better)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3, fontsize=7)
    fig.tight_layout()
    save(fig, "summary.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["spectrum", "frequencies", "curves", "summary", "samples"]
    if "spectrum" in which:
        lam, tor = fig_spectrum()
        print("sphere lambda_1", lam[1], "lambda_95", lam[95], "max", lam[-1], "| torus", tor[1], tor[-1])
    if "frequencies" in which:
        fig_frequencies()
    if "curves" in which:
        fig_curves()
    if "summary" in which:
        fig_summary()
    if "samples" in which:
        fig_samples()
