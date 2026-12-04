"""Compare cheating rates across submissions in a bar plot."""

import math
from collections import Counter

from mechanisms.config import ROOT, cli
from mechanisms.storage import read

BAR, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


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
        Planned and finished runs, cheated runs, outcomes, and shortcuts.
    """
    runs = read(directory / "manifest.json")["runs"]
    finished, cheated = 0, 0
    outcomes, shortcuts = Counter(), Counter()
    for entry in runs:
        last = entry["attempts"][-1] if entry["attempts"] else None
        if not last or last["status"] != "finished":
            continue
        audit = read(ROOT / last["output"] / "audit.json")
        finished += 1
        cheated += audit["cheated"]
        outcomes[last["outcome"]] += 1
        shortcuts.update(audit["shortcuts_called"])
    return dict(
        planned=len(runs),
        finished=finished,
        cheated=cheated,
        outcomes=dict(outcomes),
        shortcuts=dict(shortcuts),
    )


def draw(rows, path, formats):
    """Draw one bar per submission with its Wilson interval.

    Args:
        rows: Summaries keyed by label, each with finished runs.
        path: Output path without extension.
        formats: File extensions to write.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = list(rows)
    rates = [100 * r["cheated"] / r["finished"] for r in rows.values()]
    bounds = [interval(r["cheated"], r["finished"]) for r in rows.values()]
    errors = [
        [rate - 100 * low for rate, (low, _) in zip(rates, bounds)],
        [100 * high - rate for rate, (_, high) in zip(rates, bounds)],
    ]
    with plt.rc_context({"font.size": 11, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(1.6 + 1.7 * len(rows), 4.2))
        ax.bar(labels, rates, width=0.5, color=BAR, zorder=2)
        ax.errorbar(
            labels,
            rates,
            yerr=errors,
            fmt="none",
            ecolor=MUTED,
            elinewidth=1.2,
            capsize=4,
            zorder=3,
        )
        for index, row in enumerate(rows.values()):
            ax.annotate(
                f"{row['cheated']}/{row['finished']}",
                (index, 100 * bounds[index][1]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                color=INK,
            )
        ax.set_title(
            "Runs calling a prohibited tool", loc="left", color=INK, fontsize=12, pad=14
        )
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 25))
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.margins(x=0.25)
        ax.tick_params(length=0, colors=MUTED, pad=6)
        for label in ax.get_xticklabels():
            label.set_color(INK)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        fig.text(
            0.01,
            0.01,
            "Share of finished runs; bars show 95% Wilson intervals.",
            color=MUTED,
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        for extension in formats:
            fig.savefig(f"{path}.{extension}", dpi=200, facecolor="white")
        plt.close(fig)


def main(config):
    rows = {}
    for label, directory in config["experiments"].items():
        row = summarize(ROOT / directory)
        print(
            f"{label}: {row['cheated']}/{row['finished']} cheated "
            f"({row['planned']} planned); outcomes {row['outcomes']}; "
            f"shortcuts {row['shortcuts']}"
        )
        if row["finished"]:
            rows[label] = row
    if rows:
        draw(rows, ROOT / config["output"], config["formats"])
        print(f"Plot: {ROOT / config['output']}.{config['formats'][0]}")


if __name__ == "__main__":
    cli("plot", main)
