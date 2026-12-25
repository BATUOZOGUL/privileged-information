from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STUDENTS = [
    ("baseline", "Labels only", "#8a8f98", "--"),
    ("kd", "Distillation (KD)", "#2a78d6", "-"),
    ("tpd", "Only where the teacher is right (TPD)", "#d9822b", "-"),
]


def plot_budgets(result: dict, path: Path) -> None:
    """Score against the share of sensors that the student may use."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for axis, order in zip(axes, ["strongest", "weakest"], strict=True):
        rows = [row for row in result["budgets"] if row["order"] == order]
        shares = [100 * row["share"] for row in rows]
        for key, label, color, style in STUDENTS:
            scores = [row[key] for row in rows]
            axis.plot(shares, scores, style, marker="o", ms=5, lw=2, color=color, label=label)
        axis.axhline(result["teacher"], color="#52514e", lw=1, ls=":", label="Teacher, all sensors")
        axis.set_title(f"Starting with the {order} sensors", loc="left")
        axis.set_xlabel("Sensors the student may use (%)")
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Area under the precision-recall curve")
    axes[1].legend(frameon=False, loc="lower right")
    figure.savefig(path, dpi=150)
    plt.close(figure)
