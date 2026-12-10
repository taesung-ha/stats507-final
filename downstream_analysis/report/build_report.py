"""Rebuild the figure and IEEE PDF: python3 downstream_analysis/report/build_report.py.

Requires matplotlib, pdflatex and IEEEtran (TeX Live). The results JSON is
produced by the historical AIS experiment, not by the synthetic demo.
"""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


REPORT = Path(__file__).resolve().parent


def draw_figure(groups, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": 0.5})
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(3.5, 3.12))
    colors = ["#444444", "#005e78", "#993f0e"]
    models = [("last_position", "Last position"),
              ("constant_velocity", "Constant velocity"),
              ("random_forest", "Velocity + forest")]
    for axis, (group, title) in zip(axes, [("all", "All origins"), ("low_speed", "Below 1 knot"),
                                            ("moving", "At least 1 knot")]):
        for i, ((model, label), color) in enumerate(zip(models, colors)):
            row = groups[group][model]
            median, p90 = row["median_m"], row["p90_m"]
            axis.plot([median, p90], [i, i], color=color, linewidth=1.5)
            axis.scatter([median], [i], color=color, s=15, marker="o", zorder=3)
            axis.scatter([p90], [i], color=color, s=18, marker=">", zorder=3)
        axis.set_xscale("log")
        axis.set_xlim(1, 1800)
        axis.set_ylim(2.48, -0.48)
        axis.set_yticks(range(3), [label for _, label in models])
        axis.set_title(f"{title}  (n = {row['n']})", loc="left", fontsize=8, weight="bold", pad=2)
        axis.grid(axis="x", which="major", color="#bfc7ca", lw=.55)
        axis.set_axisbelow(True)
        axis.spines[["top", "left", "right"]].set_visible(False)
        axis.tick_params(axis="both", which="both", length=0, pad=3)
    axes[-1].set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    axes[-1].set_xlabel("Endpoint error (m)", labelpad=2)
    figure.subplots_adjust(left=.30, right=.98, top=.95, bottom=.15, hspace=.62)
    figure.savefig(output, bbox_inches="tight", pad_inches=.02)
    plt.close(figure)


def main():
    results = json.loads((REPORT.parent / "results" / "metrics.json").read_text())
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        draw_figure(results["metrics"]["test"], work / "heldout_errors.pdf")
        shutil.copyfile(REPORT / "final_report.tex", work / "final_report.tex")
        for _ in range(2):
            subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode",
                            "final_report.tex"], cwd=work, check=True)
        shutil.copyfile(work / "final_report.pdf", REPORT / "final_report.pdf")


if __name__ == "__main__":
    main()
