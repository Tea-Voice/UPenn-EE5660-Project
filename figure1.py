# plot_methods_schematic.py
# Draws a clean pipeline: Data -> Temporal Slicing -> Core/Modularity -> Innovation Metric -> Plots

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import patheffects as pe

def add_box(ax, xy, text, width=3.6, height=1.1):
    x, y = xy
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=1.4, edgecolor="black", facecolor="white"
    )
    ax.add_patch(box)
    txt = ax.text(
        x + width/2, y + height/2, text,
        ha="center", va="center", fontsize=11
    )
    txt.set_path_effects([pe.Stroke(linewidth=3, foreground="white"), pe.Normal()])
    return (x + width, y + height/2)  # right-edge center for arrow start

def add_arrow(ax, start_xy, end_xy, text=None):
    ax.annotate(
        "", xy=end_xy, xytext=start_xy,
        arrowprops=dict(arrowstyle="->", lw=1.4)
    )
    if text:
        ax.text(
            (start_xy[0] + end_xy[0]) / 2,
            (start_xy[1] + end_xy[1]) / 2 + 0.2,
            text, fontsize=10, ha="center"
        )

def main():
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 4)

    # Row layout positions
    x0, y0 = 0.8, 1.5
    gap = 3.0

    r1 = add_box(ax, (x0 + 0*gap, y0), "Cit-HepPh edges\n(i → j cites)")
    r2 = add_box(ax, (x0 + 1*gap, y0), "Cit-HepPh-dates\n(pub month per paper)")
    r3 = add_box(ax, (x0 + 2*gap, y0), "Merge\n+ cleaning")
    r4 = add_box(ax, (x0 + 3*gap, y0), "Temporal Slicing\n(yearly or 3yr windows)")
    r5 = add_box(ax, (x0 + 4*gap, y0), "Core–Periphery or\nModularity")
    r6 = add_box(ax, (x0 + 5*gap, y0), "Innovation Index\n(new → core/periph)")
    r7 = add_box(ax, (x0 + 6*gap, y0), "Time-series &\nCorrelation Plots")

    centers = [r1, r2, r3, r4, r5, r6, r7]
    # Draw arrows between boxes
    for i in range(len(centers)-1):
        start = centers[i]
        end = (centers[i+1][0] - 2.4, centers[i+1][1])  # 2.4 ~ half box width
        add_arrow(ax, start, end)

    # Annotations for key variables
    ax.text(6.1, 3.2, r"$C_t$ = core fraction", fontsize=11)
    ax.text(9.2, 3.2, r"$I_t$ = innovation index", fontsize=11)

    plt.tight_layout()
    plt.savefig("figure1_methods_pipeline.pdf", bbox_inches="tight")
    plt.savefig("figure1_methods_pipeline.png", dpi=300, bbox_inches="tight")

if __name__ == "__main__":
    main()