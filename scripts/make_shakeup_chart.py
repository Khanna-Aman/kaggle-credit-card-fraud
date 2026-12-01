"""Draw the public-rank vs private-rank chart used in the README (light and dark versions).

Input: docs/leaderboard_ranks.csv (final Kaggle leaderboards, one anonymous row per team).
Output: docs/shakeup-light.png, docs/shakeup-dark.png
Run: python scripts/make_shakeup_chart.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

DOCS = Path(__file__).resolve().parent.parent / "docs"

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  others="#a8a8a8", top="#f47230", ours="#257de0"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#262b33", axis="#474747",
                 others="#6b6f76", top="#e76624", ours="#338ced"),
}
DASH = (0, (4, 3))


def draw(d: pd.DataFrame, theme: str, n_teams: int) -> None:
    c = THEMES[theme]
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=160)
    fig.patch.set_facecolor(c["surface"])
    ax.set_facecolor(c["surface"])

    others = d[(d.public_rank > 100) & (d.this_solution == 0)]
    top = d[d.public_rank <= 100]
    ours = d[d.this_solution == 1].iloc[0]
    pub_r, priv_r = int(ours.public_rank), int(ours.private_rank)

    ax.plot([1, n_teams], [1, n_teams], color=c["axis"], lw=1, ls=DASH, zorder=1)
    ax.scatter(others.public_rank, others.private_rank, s=5, color=c["others"], alpha=0.45, lw=0, zorder=2,
               label="Other teams")
    ax.scatter(top.public_rank, top.private_rank, s=16, color=c["top"], lw=0.6, edgecolor=c["surface"], zorder=3,
               label="Public top 100")
    ax.scatter([pub_r], [priv_r], s=90, color=c["ours"], lw=2, edgecolor=c["surface"], zorder=5, label="This solution")

    ax.annotate(f"This solution\npublic #{pub_r} → private #{priv_r}", xy=(pub_r, priv_r), xytext=(150, 9),
                textcoords="data", color=c["ink"], fontsize=9.5, fontweight="bold", ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=c["ink2"], lw=0.8, shrinkA=2, shrinkB=7))
    stayed = int((top.private_rank <= 100).sum())
    ax.text(1.2, 14, f"Public top 100 (orange):\nonly {stayed} finished in the\nprivate top 100", color=c["ink"],
            fontsize=9, ha="left", va="top")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [1, 10, 100, 1000]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"#{int(v):,}"))
    ax.set_xlim(0.8, n_teams * 1.25)
    ax.set_ylim(n_teams * 1.25, 0.8)  # rank 1 at the top
    ax.minorticks_off()
    ax.grid(True, color=c["grid"], lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["axis"])
    ax.tick_params(colors=c["ink2"], length=0, pad=6)
    ax.set_xlabel("Public leaderboard rank (20% of test rows, visible during the competition)", color=c["ink2"], labelpad=8)
    ax.set_ylabel("Private leaderboard rank (final)", color=c["ink2"], labelpad=8)

    fig.text(0.02, 0.965, "The final leaderboard reshuffled the public one", color=c["ink"], fontsize=13, fontweight="bold")
    fig.text(0.02, 0.928, f"Kaggle Playground S6E11, {n_teams:,} teams. Each dot is a team; log scales, rank 1 at top left.",
             color=c["ink2"], fontsize=9.5)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=c["axis"], lw=1, ls=DASH))
    labels.append("Same rank on both boards")
    leg = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.012, 0.915), ncol=4, frameon=False, fontsize=9,
                     labelcolor=c["ink"], handletextpad=0.4, columnspacing=1.4)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.11)
    fig.savefig(DOCS / f"shakeup-{theme}.png", facecolor=c["surface"])
    plt.close(fig)


def main() -> None:
    d = pd.read_csv(DOCS / "leaderboard_ranks.csv")
    n_teams = len(d)
    d = d[d.public_rank >= 1]  # one listed entry has public rank 0 (no public rank); it cannot sit on a log axis
    for theme in THEMES:
        draw(d, theme, n_teams)
    print("wrote", ", ".join(f"shakeup-{t}.png" for t in THEMES))


if __name__ == "__main__":
    main()
