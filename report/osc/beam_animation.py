"""Frames of the sphere beam animation: ground truth vs Ours-ED+skip-LT vs Ours-ED+skip-osc (zero init).

Every model frame is a separate model trained to predict u(t_k) from u(0) (benchmark_encoder_decoder.ipynb
with BEAM_T=t_k, SAVE_PREDICTIONS=1, RUN_TAG=beamanim). The predictions are read from
cluster_results/results/beam_anim/ed_predictions_beamanim_*.npz.

Writes report/osc/fig/beam_anim/frame_<k>.png (k = 0 is u(0)) for \\animategraphics, and
report/osc/fig/beam_filmstrip.png, a static strip of a few frames for viewers without animation support.
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "cluster_results", "results", "beam_anim")
OUT = os.path.join(HERE, "fig", "beam_anim")
SAMPLE = 0          # test sample shown (index into the 32 test samples)
MODELS = [("Ours-ED+skip-LT", "Ours ED+skip, LT (4 blocks)"),
          ("Ours-ED+skip-osc", "Ours ED+skip, osc. (zero init)")]
INK, MUTED = "#1f2328", "#6e7781"


def load():
    frames = {}     # T -> {"target": ..., model: prediction}
    mesh = None
    for f in glob.glob(os.path.join(SRC, "ed_predictions_beamanim_*_Sphere_Beam_*.npz")):
        d = np.load(f)
        T, model = float(d["T"]), str(d["model"])
        entry = frames.setdefault(T, {"u0": d["u0"][SAMPLE], "target": d["target"][SAMPLE]})
        if not np.allclose(entry["target"], d["target"][SAMPLE], atol=1e-6):
            raise ValueError(f"targets differ between models at T={T}: different data?")
        entry[model] = d["prediction"][SAMPLE]
        mesh = (d["points"], d["faces"])
    missing = [(T, m) for T, e in frames.items() for m, _ in MODELS if m not in e]
    if missing:
        raise ValueError(f"missing predictions: {missing}")
    return dict(sorted(frames.items())), mesh


def draw_field(ax, points, faces, values, lim, elev=25, azim=-60):
    # as draw_field in figures_osc.py
    face_values = values[faces].mean(1)
    colors = plt.get_cmap("RdBu_r")(0.5 + 0.5 * np.clip(face_values / lim, -1, 1))
    # edges in the face colour: no hairline seams between triangles
    ax.add_collection3d(Poly3DCollection(points[faces], facecolors=colors, edgecolors=colors, linewidths=0.3))
    r = np.abs(points).max()
    ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def rel_l2(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def main():
    frames, (points, faces) = load()
    times = list(frames)
    u0 = frames[times[0]]["u0"]
    # one symmetric colour scale for the whole animation: 99th percentile of |u| over all frames,
    # so the later (lower-amplitude) frames are not washed out; the few larger values saturate
    lim = float(np.percentile(np.abs(np.concatenate([u0] + [v for e in frames.values() for k, v in e.items() if k != "u0"])), 99))
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "frame_*.png")):
        os.remove(f)

    sequence = [(0.0, u0, {m: u0 for m, _ in MODELS})] + [
        (T, e["target"], {m: e[m] for m, _ in MODELS}) for T, e in frames.items()]
    for k, (t, truth, predictions) in enumerate(sequence):
        fig = plt.figure(figsize=(7.2, 2.75))
        panels = [("Ground truth", truth, None)] + [(label, predictions[m], rel_l2(predictions[m], truth) if t > 0 else None)
                                                    for m, label in MODELS]
        for j, (label, values, error) in enumerate(panels):
            ax = fig.add_axes([0.0 + j * 0.30, 0.07, 0.30, 0.76], projection="3d")
            draw_field(ax, points, faces, values, lim)
            ax.set_title(label, fontsize=9, color=INK, pad=0)
            if error is not None:
                ax.text2D(0.5, -0.04, f"rel. $L^2$ error {error:.3f}", transform=ax.transAxes,
                          fontsize=7.5, color=MUTED, ha="center")
            elif j > 0:
                ax.text2D(0.5, -0.04, "input $u(0)$", transform=ax.transAxes, fontsize=7.5, color=MUTED, ha="center")
        cax = fig.add_axes([0.925, 0.2, 0.012, 0.5])
        bar = fig.colorbar(plt.cm.ScalarMappable(Normalize(-lim, lim), "RdBu_r"), cax=cax, extend="both")
        bar.set_ticks([-lim, -lim / 2, 0, lim / 2, lim])
        bar.ax.set_yticklabels([f"{v:.2f}" for v in (-lim, -lim / 2, 0, lim / 2, lim)])
        bar.ax.tick_params(labelsize=6.5)
        fig.text(0.5, 0.94, f"Beam on the sphere,  $t = {t:.2f}$", ha="center", fontsize=10, color=INK)
        fig.savefig(os.path.join(OUT, f"frame_{k}.png"), dpi=200)
        plt.close(fig)
    print(f"{len(sequence)} frames (t = 0 ... {times[-1]}) -> {OUT}, colour limit {lim:.3f}")

    # static strip: rows = truth / models, columns = a few times
    picks = [0] + [int(round(i * (len(sequence) - 1) / 5)) for i in range(1, 6)]
    fig = plt.figure(figsize=(7.2, 3.7))
    rows = [("Ground truth", None)] + list(MODELS)
    for c, k in enumerate(picks):
        t, truth, predictions = sequence[k]
        for r, (key, label) in enumerate(rows):
            values = truth if key == "Ground truth" else predictions[key]
            ax = fig.add_axes([0.14 + c * 0.143, 0.64 - r * 0.305, 0.143, 0.29], projection="3d")
            draw_field(ax, points, faces, values, lim)
            if r == 0:
                ax.set_title(f"$t = {t:.2f}$", fontsize=8.5, color=INK, pad=-2)
            if c == 0:
                ax.text2D(-0.02, 0.5, (label or key).replace(", ", ",\n"), transform=ax.transAxes, fontsize=7,
                          color=INK, ha="right", va="center")
    fig.savefig(os.path.join(HERE, "fig", "beam_filmstrip.png"), dpi=200)
    plt.close(fig)
    print("filmstrip written")


if __name__ == "__main__":
    main()
