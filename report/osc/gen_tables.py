"""Writes the LaTeX result tables of report/osc/main.tex straight from the result JSONs."""
import glob
import json
import os

import numpy as np

RES = r"d:\Work\Graphs\code\cluster_results\results"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
os.makedirs(OUT, exist_ok=True)

SYSTEMS = ["Pendulum", "Duffing", "Diffusion", "Reaction-Diffusion", "Beam"]
ALL = [f"{d}/{s}" for d in ("Sphere", "Torus") for s in SYSTEMS]
SPHERE = ALL[:5]
NICE = {"Reaction-Diffusion": "React.-Diff."}

R = {}       # (tag, system, model) -> result row (with history under "_h")
META = {}    # (tag, system, model) -> json top level


def load(ids, tag):
    for i in ids:
        for f in glob.glob(os.path.join(RES, f"ed_benchmark*_{i}.json")):
            d = json.load(open(f))
            for s, models in d["results"].items():
                for m, row in models.items():
                    row = dict(row, _h=d["histories"][s][m], _job=i)
                    R[(tag, s, m)] = row
                    META[(tag, s, m)] = d


load(range(2016358, 2016368), "main")          # all baselines + fixed Ours, 4 blocks
load([2034044], "main")                       # fixed SH, 4 blocks
load([2035029, 2035985, 2035987, 2037538, 2037539], "main")   # SHgrid
load([2037620, 2037621], "1blk")              # fixed SH, 1 block
load(range(2066337, 2066347), "main")         # LT mesh 4 blocks
load(range(2066347, 2066357), "1blk")         # LT mesh 1 block
load(range(2066581, 2066586), "main")         # SH-LT 4 blocks
load(range(2066586, 2066591), "1blk")         # SH-LT 1 block
load(range(2066597, 2066607), "main")         # osc, all modes, scale lr 1e-3
load(range(2067101, 2067121), "lr2")          # LT and osc, all modes, scale lr 1e-2
load(range(2074336, 2074346), "zero")         # osc, all modes, scale lr 1e-2, A_p = B_p = 0 at init


def err(tag, s, m):
    r = R.get((tag, s, m))
    return None if r is None else r["final_error"]


def geo(s):
    return "SFNO" if s.startswith("Sphere") else "FNO2d"


def label(s, short=False):
    d, sy = s.split("/")
    sy = NICE.get(sy, sy) if short else sy
    return f"{d} / {sy}"


def fmt(x, bold=False, digits=None):
    if x is None:
        return "--"
    if digits is None:
        digits = 4 if x < 0.1 else 3 if x < 1 else 2
    t = f"{x:.{digits}f}"
    if x < 1:
        t = t[1:] if t.startswith("0") else t
    return f"\\textbf{{{t}}}" if bold else t


def row_line(cells):
    return " & ".join(cells) + r" \\"


def write(name, header, colspec, rows, groups=None):
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule", header, r"\midrule"]
    for k, r in enumerate(rows):
        if groups and k in groups:
            lines.append(r"\midrule")
        lines.append(r)
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, name), "w").write("\n".join(lines) + "\n")
    print("wrote", name)


def bold_min(values):
    finite = [v for v in values if v is not None]
    best = fmt(min(finite)) if finite else None     # ties at the printed precision are all bold
    return [fmt(v, bold=(v is not None and fmt(v) == best)) for v in values]


# ---- data statistics ------------------------------------------------------------------------------
rows = []
for s in ALL:
    d = META[("main", s, "Ours-ED+skip")]["data_stats"][s]
    rows.append(row_line([label(s), f"{d['change']:.2f}", f"{d['uT_outside_basis']:.1e}" if d['uT_outside_basis'] < 0.01
                          else f"{d['uT_outside_basis']:.2f}"]))
write("data_stats.tex", r"system & $\|u(T)-u(0)\|/\|u(0)\|$ & part of $u(T)$ outside 96 modes \\",
      "lcc", rows, groups=[5])

# ---- main benchmark -------------------------------------------------------------------------------
models = ["Ours", "Ours-ED", "Ours-ED+skip", "CNO", "FNO", "LNO"]
rows = []
for s in ALL:
    vals = [err("main", s, m) for m in models] + [err("main", s, geo(s))]
    rows.append(row_line([label(s, True)] + bold_min(vals)))
params = [R[("main", "Sphere/Pendulum", m)]["n_parameters"] for m in models]
p_geo = (R[("main", "Sphere/Pendulum", "SFNO")]["n_parameters"], R[("main", "Torus/Pendulum", "FNO2d")]["n_parameters"])
rows.append(r"\midrule")
rows.append(row_line([r"\textit{parameters}"] + [f"\\textit{{{p/1000:.1f}k}}" for p in params]
                     + [f"\\textit{{{p_geo[0]/1000:.0f}k / {p_geo[1]/1000:.0f}k}}"]))
write("main.tex", r"system & Ours (no ED) & Ours-ED & Ours-ED+skip & CNO & FNO (1D) & LNO & SFNO / FNO2d \\",
      "l" + "c" * 7, rows, groups=[5])

# ---- learnable times, mesh ------------------------------------------------------------------------
rows = []
for s in ALL:
    a, b, c = err("main", s, "Ours-ED+skip"), err("main", s, "Ours-ED+skip-LT"), err("1blk", s, "Ours-ED+skip-LT")
    change = round((b / a - 1) * 100)
    rows.append(row_line([label(s, True), fmt(a), fmt(b), f"{change:+d}\\%" if change else "0\\%", fmt(c),
                          f"{geo(s)} {fmt(err('main', s, geo(s)))}"]))
write("lt_mesh.tex", r"system & fixed $t_r$ (4 blocks) & learnable $t_r$ (4 blocks) & change & learnable $t_r$ (1 block) & SFNO / FNO2d \\",
      "lccccc", rows, groups=[5])

# ---- spherical-harmonic variants --------------------------------------------------------------------
rows = []
for s in SPHERE:
    vals = [err("main", s, "Ours-ED+skip"), err("main", s, "Ours-ED+skip-SH"), err("main", s, "Ours-ED+skip-SHgrid"),
            err("main", s, "Ours-ED+skip-SH-LT"), err("1blk", s, "Ours-ED+skip-SH"), err("1blk", s, "Ours-ED+skip-SH-LT"),
            err("main", s, "SFNO")]
    rows.append(row_line([s.split("/")[1]] + bold_min(vals)))
write("sh.tex", r" & mesh, fixed & SH, fixed & SH grid, fixed & SH, learnable & SH, fixed & SH, learnable & \\"
      "\n" + r"Sphere & \multicolumn{4}{c}{4 blocks} & \multicolumn{2}{c}{1 block} & SFNO \\",
      "lccccccc", rows)

# ---- oscillatory kernel, scale lr 1e-3 ------------------------------------------------------------------
rows = []
for s in ALL:
    a, b, c = err("main", s, "Ours-ED+skip"), err("main", s, "Ours-ED+skip-LT"), err("main", s, "Ours-ED+skip-osc")
    rows.append(row_line([label(s, True), fmt(a), fmt(b), fmt(c), f"{(c / b - 1) * 100:+.0f}\\%",
                          f"{geo(s)} {fmt(err('main', s, geo(s)))}", f"FNO {fmt(err('main', s, 'FNO'))}"]))
write("osc_lr3.tex", r"system & fixed, 96 modes & LT, 96 modes & osc, all modes & osc vs LT & \multicolumn{2}{c}{baselines} \\",
      "lcccccc", rows, groups=[5])

# ---- matched comparison: scale lr 1e-2 ------------------------------------------------------------------
rows = []
for s in ALL:
    vals = [err("main", s, geo(s)), err("main", s, "FNO"), err("main", s, "Ours-ED+skip"),
            err("main", s, "Ours-ED+skip-LT"), err("lr2", s, "Ours-ED+skip-LT"),
            err("main", s, "Ours-ED+skip-osc"), err("lr2", s, "Ours-ED+skip-osc")]
    rows.append(row_line([label(s, True)] + bold_min(vals)))
write("final.tex",
      r" & \multicolumn{2}{c}{baselines} & fixed $t_r$ & \multicolumn{2}{c}{LT} & \multicolumn{2}{c}{osc (all modes)} \\"
      "\n" + r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}\cmidrule(lr){7-8}"
      "\n" + r"system & SFNO/FNO2d & FNO (1D) & 96 modes & 96, $10^{-3}$ & all, $10^{-2}$ & $10^{-3}$ & $10^{-2}$ \\",
      "lccccccc", rows, groups=[5])

# ---- oscillatory kernel with zero init (A_p = B_p = 0), all modes, scale lr 1e-2 --------------------------
rows = []
for s in ALL:
    vals = [err("main", s, geo(s)), err("lr2", s, "Ours-ED+skip-LT"), err("main", s, "Ours-ED+skip-osc"),
            err("lr2", s, "Ours-ED+skip-osc"), err("zero", s, "Ours-ED+skip-osc")]
    rows.append(row_line([label(s, True)] + bold_min(vals)))
p = [R[("main", "Sphere/Pendulum", "SFNO")]["n_parameters"], R[("main", "Torus/Pendulum", "FNO2d")]["n_parameters"],
     R[("lr2", "Sphere/Pendulum", "Ours-ED+skip-LT")]["n_parameters"],
     R[("main", "Sphere/Pendulum", "Ours-ED+skip-osc")]["n_parameters"],
     R[("lr2", "Sphere/Pendulum", "Ours-ED+skip-osc")]["n_parameters"],
     R[("zero", "Sphere/Pendulum", "Ours-ED+skip-osc")]["n_parameters"]]
rows.append(r"\midrule")
rows.append(row_line([r"\textit{parameters}", f"\\textit{{{p[0]/1000:.0f}k / {p[1]/1000:.0f}k}}"]
                     + [f"\\textit{{{x/1000:.1f}k}}" for x in p[2:]]))
write("osc_zero.tex",
      r" & baseline & LT (all modes) & \multicolumn{3}{c}{osc (all modes)} \\"
      "\n" + r"\cmidrule(lr){3-3}\cmidrule(lr){4-6}"
      "\n" + r"system & SFNO/FNO2d & $10^{-2}$ & $10^{-3}$ & $10^{-2}$ & $10^{-2}$, zero init \\",
      "lccccc", rows, groups=[5])

# ---- optimisation diagnostics ------------------------------------------------------------------------------
rows = []
for s in ALL:
    lt, osc = R[("lr2", s, "Ours-ED+skip-LT")], R[("lr2", s, "Ours-ED+skip-osc")]
    tl, to = lt["_h"]["train_loss"][-1], osc["_h"]["train_loss"][-1]
    te = osc["_h"]["test_error"]
    rows.append(row_line([label(s, True), f"{tl:.1e}", f"{to:.1e}",
                          f"{to / tl:.1f}$\\times$" if to / tl > 0.1 else "(LT fails)",
                          fmt(te[499]), fmt(te[749]), fmt(te[-1])]))
write("train.tex", r"system & LT train loss & osc train loss & ratio & osc test @500 & @750 & @1000 \\",
      "lcccccc", rows, groups=[5])

# ---- how far the scales moved -------------------------------------------------------------------------------
rows = []
for s in ALL:
    cells = [label(s, True)]
    for tag, m in [("main", "Ours-ED+skip-LT"), ("lr2", "Ours-ED+skip-LT"), ("main", "Ours-ED+skip-osc"),
                   ("lr2", "Ours-ED+skip-osc")]:
        r = R[(tag, s, m)]
        ratio = np.array(r["learned_times"]) / np.array(r["initial_times"])
        cells.append(f"{ratio.min():.2f}--{ratio.max():.2f}")
    for tag in ("main", "lr2"):
        dm = np.array(R[(tag, s, "Ours-ED+skip-osc")]["learned_dampings"])
        cells.append(f"{dm.min():.0e}--{dm.max():.0e}".replace("e-0", "e-"))
    rows.append(row_line(cells))
write("scales.tex",
      r" & \multicolumn{4}{c}{learned $t_r$ / initial $t_r$ (min--max over 4 blocks)} & \multicolumn{2}{c}{learned damping $s_p$} \\"
      "\n" + r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}"
      "\n" + r"system & LT $10^{-3}$ & LT $10^{-2}$ & osc $10^{-3}$ & osc $10^{-2}$ & $10^{-3}$ & $10^{-2}$ \\",
      "lcccccc", rows, groups=[5])

# ---- Beam frequencies ------------------------------------------------------------------------------------
rows = []
for s in ("Sphere/Beam", "Torus/Beam"):
    for tag, lr in (("main", "$10^{-3}$"), ("lr2", "$10^{-2}$")):
        r = R[(tag, s, "Ours-ED+skip-osc")]
        for b, freqs in enumerate(r["learned_frequencies"]):
            cells = [label(s) if (b == 0 and tag == "main") else "", lr if b == 0 else "", str(b + 1)]
            cells += [("\\textbf{%.3f}" % f) if abs(f - 0.2) < 0.012 else "%.3f" % f for f in sorted(freqs)]
            rows.append(row_line(cells))
init_s = R[("main", "Sphere/Beam", "Ours-ED+skip-osc")]["initial_frequencies"][0]
init_t = R[("main", "Torus/Beam", "Ours-ED+skip-osc")]["initial_frequencies"][0]
write("freqs.tex", r"system & scale lr & block & \multicolumn{6}{c}{learned $\omega_p$, sorted} \\",
      "lll" + "c" * 6, rows, groups=[4, 8, 12])
print("initial sphere", init_s, "torus", init_t)

# ---- job ids for the appendix ----------------------------------------------------------------------------
print({k: v["_job"] for k, v in R.items() if k[1] == "Sphere/Beam"})
