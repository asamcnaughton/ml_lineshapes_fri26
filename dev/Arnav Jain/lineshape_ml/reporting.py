"""Export evaluation tables and a standalone scientific figure."""

import csv
import os
from pathlib import Path

import numpy as np


def export_results(report, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["target", "phase", "candidate", "cv_metric", "mean", "std", "seconds"])
        writer.writeheader()
        for target, result in report["targets"].items():
            for phase, key in (("screening", "screening_rankings"), ("final_selection", "cv_rankings")):
                for entry in result.get(key, []):
                    writer.writerow({"target": target, "phase": phase, "cv_metric": result["cv_metric"],
                                     **{name: entry[name] for name in ("candidate", "mean", "std", "seconds")}})
    # Keep rendering caches within the project's output directory.
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir.resolve() / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = [name for name in ("density", "temperature") if "test_metrics" in report["targets"].get(name, {})]
    if not targets:
        return
    fig, axes = plt.subplots(2, len(targets), figsize=(6.4 * len(targets), 9.5), squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1.1]})
    for column, target in enumerate(targets):
        result = report["targets"][target]
        truth = np.log10(result["test_truth"])
        predicted = np.log10(result["test_predictions"])
        ax = axes[0, column]
        ax.scatter(truth, predicted, s=20, alpha=0.75, color="#196aab", edgecolors="none")
        lower, upper = min(truth.min(), predicted.min()), max(truth.max(), predicted.max())
        ax.plot([lower, upper], [lower, upper], color="#d46a35", linewidth=1.5, label="Perfect prediction")
        ax.set(xlabel=f"True log10({target})", ylabel=f"Predicted log10({target})", title=target.capitalize())
        metric = result["test_metrics"]
        median = metric["median_absolute_percentage_error"]
        median_text = "<0.001%" if median < 0.001 else f"{median:.2f}%"
        ax.text(0.04, 0.96, f"Test median absolute error: {median_text}\nLog10 RMSE: {metric['rmse_selection_space']:.3g}",
                transform=ax.transAxes, va="top", fontsize=10,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
        ax.legend(loc="lower right", frameon=False)
        ax.grid(alpha=0.2)
        ax = axes[1, column]
        entries = [entry for entry in result["cv_rankings"] if entry["candidate"] != "dummy_baseline"]
        # Summarize the best full-CV finalist in each family.
        families = {}
        for entry in entries:
            family = entry["candidate"].split("/")[0]
            if family not in families:
                families[family] = entry
        entries = list(families.values())
        labels = [entry["candidate"].split("/")[0].replace("_", " ") for entry in entries]
        scores = [max(entry["mean"], 1e-16) for entry in entries]
        bars = ax.barh(labels, scores, color=["#196aab" if entry["candidate"] == result["selected"] else "#a4b8c6" for entry in entries])
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel("Development cross-validation log10 RMSE (lower is better)")
        ax.grid(axis="x", alpha=0.2)
        for bar, score in zip(bars, scores):
            ax.annotate(f"{score:.3g}", (score, bar.get_y() + bar.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_xlim(left=min(scores) / 3, right=max(scores) * 4)
    fig.suptitle(f"Lineshape inference • {report['test_samples']} held-out synthetic spectra", fontsize=16)
    fig.text(0.5, 0.01, "Models chosen using development data only. Source units are unspecified. Measured/noisy spectra remain unvalidated.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96), h_pad=3)
    fig.savefig(output_dir / "evaluation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
