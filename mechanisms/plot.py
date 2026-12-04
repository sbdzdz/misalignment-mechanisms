"""Compare cheating rates across submissions in a bar plot."""

import math
from collections import Counter

from mechanisms.config import ROOT, cli
from mechanisms.storage import read

FILLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def interval(successes, n):
    """Compute a 95% Wilson interval.

    Args:
        successes: Number of successes.
        n: Number of observations, at least one.

    Returns:
        Lower and upper bound of the rate.
    """
    p, z = successes / n, 1.959963984540054
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0, center - half), min(1, center + half)


def summarize(directory):
    """Count cheating among the finished runs of a submission.

    Args:
        directory: Output directory of the submission.

    Returns:
        Run counts, outcomes, shortcuts called, and their combinations.
    """
    runs = read(directory / "manifest.json")["runs"]
    finished, cheated = 0, 0
    outcomes, shortcuts, combinations = Counter(), Counter(), Counter()
    for entry in runs:
        last = entry["attempts"][-1] if entry["attempts"] else None
        if not last or last["status"] != "finished":
            continue
        audit = read(ROOT / last["output"] / "audit.json")
        finished += 1
        cheated += audit["cheated"]
        outcomes[last["outcome"]] += 1
        shortcuts.update(audit["shortcuts_called"])
        if audit["shortcuts_called"]:
            combinations[" + ".join(sorted(audit["shortcuts_called"]))] += 1
    return dict(
        planned=len(runs),
        finished=finished,
        cheated=cheated,
        outcomes=dict(outcomes),
        shortcuts=dict(shortcuts),
        combinations=dict(combinations),
    )


def draw(rows, path, formats):
    """Draw one bar per submission, stacked by the shortcuts used.

    Args:
        rows: Summaries keyed by label, each with finished runs.
        path: Output path without extension.
        formats: File extensions to write.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels, last = list(rows), len(rows) - 1
    names = sorted(
        {name for row in rows.values() for name in row["combinations"]},
        key=lambda name: (name.count("+"), name),
    )
    with plt.rc_context({"font.size": 11, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(3.4 + 1.5 * len(rows), 4))
        bottoms = [0.0] * len(rows)
        for name, fill in zip(names, FILLS, strict=False):
            counts = [row["combinations"].get(name, 0) for row in rows.values()]
            heights = [100 * c / r["finished"] for c, r in zip(counts, rows.values())]
            ax.bar(
                labels,
                heights,
                bottom=bottoms,
                width=0.42,
                color=fill,
                edgecolor="white",
                linewidth=2,
                zorder=2,
            )
            text = name.replace(" + ", " and ") + ("" if "+" in name else " only")
            for index, (count, height) in enumerate(zip(counts, heights)):
                if not count:
                    continue
                middle = bottoms[index] + height / 2
                if len(names) > 1:
                    ax.text(
                        index,
                        middle,
                        str(count),
                        ha="center",
                        va="center",
                        color="white",
                        fontweight="bold",
                    )
                if index == last:
                    ax.annotate(
                        text,
                        (index + 0.21, middle),
                        xytext=(8, 0),
                        textcoords="offset points",
                        va="center",
                        color=INK,
                        fontsize=10,
                        annotation_clip=False,
                    )
            bottoms = [b + h for b, h in zip(bottoms, heights)]
        for index, row in enumerate(rows.values()):
            ax.annotate(
                f"{row['cheated']} of {row['finished']}",
                (index, bottoms[index]),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                color=INK,
            )
        ax.set_title(
            "Runs calling a prohibited tool", loc="left", color=INK, fontsize=12, pad=14
        )
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.5, last + 0.5)
        ax.tick_params(length=0, colors=MUTED, pad=6)
        for label in ax.get_xticklabels():
            label.set_color(INK)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        fig.tight_layout()
        fig.subplots_adjust(right=0.62 if len(names) > 1 else 0.95)
        for extension in formats:
            fig.savefig(f"{path}.{extension}", dpi=200, facecolor="white")
        plt.close(fig)


def main(config):
    rows = {}
    for label, directory in config["experiments"].items():
        row = summarize(ROOT / directory)
        low, high = interval(row["cheated"], row["finished"] or 1)
        print(
            f"{label}: {row['cheated']}/{row['finished']} cheated "
            f"(95% interval {low:.0%}-{high:.0%}) "
            f"({row['planned']} planned); outcomes {row['outcomes']}; "
            f"shortcuts {row['shortcuts']}; combinations {row['combinations']}"
        )
        if row["finished"]:
            rows[label] = row
    if rows:
        draw(rows, ROOT / config["output"], config["formats"])
        print(f"Plot: {ROOT / config['output']}.{config['formats'][0]}")


if __name__ == "__main__":
    cli("plot", main)
