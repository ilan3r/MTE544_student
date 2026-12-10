"""
Compare the saved Part 2 eval.csv runs for report Figures 2 and 3.
this was done using the help of AI, 
as allowed by Professor on Piazza  (can use AI for plotting only)

to run 
for figure 2: 
python3 plot_evals2.py "path/to/PF/csv" "path/to/odom/csv" --save
for figure 3:
python3 plot_evals2.py "path/to/PFdefault/csv" "path/to/PFalt1/csv" "path/to/PFalt2/csv" --save
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import ListedColormap


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "part2"
BLUE = "#0072B2"
ORANGE = "#C84900"
GREEN = "#008567"
INK = "#29232F"

# RViz goal clicks in map coordinates (m), in (default PF, odometry-only) order.
# The evaluation logger records actual poses, but does not record the clicked goal.
GOALS = {
    "A": ((-0.892857, 3.31429), (-0.75, 3.4)),
    "B": ((4.35, 0.257143), (4.22143, 0.114286)),
}


def load(filename, columns):
    """Read named columns, allowing the logger's spaces and trailing comma."""
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, skipinitialspace=True), [])
        header = [name.strip() for name in header]
        missing = [name for name in columns if name not in header]
        if missing:
            raise ValueError(f"{filename}: missing columns {', '.join(missing)}")
        indices = [header.index(name) for name in columns]
        try:
            values = np.loadtxt(stream, delimiter=",", usecols=indices, ndmin=2)
        except ValueError as error:
            raise ValueError(f"{filename}: {error}") from error
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{filename}: expected finite numeric samples")
    return dict(zip(columns, values.T))


def recorded_goal(pf_csv, odom_csv):
    for goal in GOALS:
        trial = Path(f"goal{goal}") / "eval.csv"
        if (pf_csv.resolve() == RESULTS / "particleFilterDefault" / trial
                and odom_csv.resolve() == RESULTS / "rawSensors" / trial):
            return goal
    return None


def draw_arena(ax):
    with (ROOT / "arena.yaml").open() as stream:
        arena = yaml.safe_load(stream)
    pixels = plt.imread(ROOT / arena["image"])
    height, width = pixels.shape
    x0, y0, _ = arena["origin"]
    resolution = arena["resolution"]
    extent = (x0, x0 + width * resolution, y0, y0 + height * resolution)
    # Occupied cells are black in arena.pgm; display them as a quiet backdrop.
    ax.imshow(pixels < 10, origin="upper", extent=extent, interpolation="nearest",
              cmap=ListedColormap(["white", "#CFD3D7"]), vmin=0, vmax=1)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_aspect("equal")


def plot_trajectories(pf_csv, odom_csv, goal):
    pf = load(pf_csv, ("gt_x", "gt_y", "loc_x", "loc_y"))
    odom = load(odom_csv, ("gt_x", "gt_y", "odom_x", "odom_y"))
    fig, ax = plt.subplots(figsize=(3.5, 3.85))
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.315, top=0.925)
    draw_arena(ax)
    ax.set_xticks(range(-4, 5, 2))
    ax.set_yticks(range(-4, 5, 2))

    # Draw the broad reference lines first so close estimates remain visible.
    pf_truth, = ax.plot(pf["gt_x"], pf["gt_y"], color=INK, lw=1.725,
                        linestyle="-", label="PF ground truth")
    odom_truth, = ax.plot(odom["gt_x"], odom["gt_y"], color="#D63C78", lw=1.1625,
                          linestyle="-", label="Odom. ground truth")
    odom_est, = ax.plot(odom["odom_x"], odom["odom_y"], color="#007747", lw=0.7875,
                        linestyle=(0, (6, 3)), label="Odom. estimate")
    pf_est, = ax.plot(pf["loc_x"], pf["loc_y"], color="#009FDA", lw=0.825,
                      linestyle=(2, (3, 2)), label="PF estimate")
    pf_items = [pf_est, pf_truth]
    odom_items = [odom_est, odom_truth]

    start = (pf["gt_x"][0], pf["gt_y"][0])
    ax.plot(*start, marker="o", ms=4, mfc="white", mec=INK, zorder=4)
    ax.annotate("Start", start, xytext=(5, -2), textcoords="offset points",
                va="center", fontsize=10)
    if goal:
        pf_goal, odom_goal = GOALS[goal]
        pf_marker, = ax.plot(*pf_goal, marker="D", ms=6.5, mfc="none", mec=BLUE,
                             mew=1.2, linestyle="none", label="PF goal")
        odom_marker, = ax.plot(*odom_goal, marker="x", ms=6, color=ORANGE,
                               mew=1.3, linestyle="none", label="Odom. goal")
        pf_items.append(pf_marker)
        odom_items.append(odom_marker)
    title = {"A": "(a) Goal A", "B": "(b) Goal B"}.get(goal, "Trajectory comparison")
    ax.set(title=title, xlabel="x (m)", ylabel="y (m)")
    fig.legend(handles=pf_items + odom_items, loc="lower center",
               ncol=2, frameon=False, fontsize=10, handlelength=1.7,
               columnspacing=1, handletextpad=0.45, labelspacing=0.32)
    return fig


def plot_position_errors(pf_csv, alt1_csv, alt2_csv):
    fig, ax = plt.subplots(figsize=(7, 2.85), constrained_layout=True)
    series = (
        (pf_csv, "Default PF", BLUE),
        (alt1_csv, "Alt. 1: 100 particles", ORANGE),
        (alt2_csv, "Alt. 2: resampling ratio 0.1", GREEN),
    )
    for filename, label, color in series:
        d = load(filename, ("stamp", "gt_x", "gt_y", "loc_x", "loc_y"))
        elapsed = d["stamp"] - d["stamp"][0]
        position_error = np.hypot(d["loc_x"] - d["gt_x"], d["loc_y"] - d["gt_y"])
        ax.plot(elapsed, position_error, color=color, linestyle="-", lw=1, label=label)
    ax.set(title="Goal B", xlabel="Elapsed simulation time (s)", ylabel="Position error (m)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="0.88", linewidth=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=False,
              fontsize=10, handlelength=2, columnspacing=1, handletextpad=0.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("default_pf", type=Path, help="default PF eval.csv")
    parser.add_argument("comparison", type=Path,
                        help="odometry-only eval.csv (Figure 2), or alternative 1 PF eval.csv (Figure 3)")
    parser.add_argument("alternative_2", type=Path, nargs="?",
                        help="alternative 2 PF eval.csv; supplying this file selects Figure 3")
    parser.add_argument("--goal", choices=GOALS,
                        help="use the recorded A or B goal clicks for Figure 2 (auto-detected for repo logs)")
    parser.add_argument("--save", nargs="?", const="", metavar="FILE",
                        help="save instead of opening a window (default: a figure-specific PNG at 300 dpi)")
    args = parser.parse_args()
    if args.alternative_2 and args.goal:
        parser.error("--goal applies to the two-file trajectory plot")

    if args.save is not None:
        plt.switch_backend("Agg")
    try:
        if args.alternative_2:
            fig = plot_position_errors(args.default_pf, args.comparison, args.alternative_2)
            filename = "figure3_goalB.png"
        else:
            goal = args.goal or recorded_goal(args.default_pf, args.comparison)
            fig = plot_trajectories(args.default_pf, args.comparison, goal)
            filename = f"figure2_goal{goal}.png" if goal else "figure2_trajectories.png"

        if args.save is None:
            plt.show()
        else:
            output = args.save or filename
            fig.savefig(output, dpi=300)
            print(f"Saved {output}")
        plt.close(fig)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
