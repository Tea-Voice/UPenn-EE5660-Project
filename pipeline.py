#!/usr/bin/env python3
# Draws a schematic "Methods" pipeline with boxes and arrows (publication quality).
# Outputs: methods_schematic.{pdf,png,svg}

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ArrowStyle
from matplotlib.lines import Line2D

# ----- small helpers ----------------------------------------------------------
def add_box(ax, xy, wh, text, fc="#F5F5F5", ec="#222222", fontsize=10, lw=1.2, r=10):
    """Add a rounded box with centered text."""
    x, y = xy; w, h = wh
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0.02,rounding_size={r}",
                         linewidth=lw, edgecolor=ec, facecolor=fc)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text,
            ha="center", va="center", fontsize=fontsize)
    return box

def add_arrow(ax, xy0, xy1, lw=1.2):
    """Add a connecting arrow from center of box A to center of box B."""
    (x0, y0), (x1, y1) = xy0, xy1
    style = ArrowStyle("Simple,head_width=6,head_length=8")
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, lw=lw, color="#222222"))

# ----- canvas -----------------------------------------------------------------
def main():
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 10, "figure.dpi": 150
    })
    fig_w, fig_h = 9, 5
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_subplot(111)
    ax.set_aspect("equal")
    ax.axis("off")

    # Grid guide (units)
    # x: 0..18, y: 0..10 for easy placement
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)

    # ----- Row 1: Inputs ------------------------------------------------------
    b_data = add_box(
        ax, (1, 7.4), (6, 1.4),
        "Input data\nCit-HepPh.txt (edges i→j)\nCit-HepPh-dates.txt (YYYY-MM-DD)"
    )

    b_slice = add_box(
        ax, (10.5, 7.4), (6, 1.4),
        r"Temporal snapshots $\{G_t\}$"+"\n"
        r"Build cumulative yearly graphs (1993–2003)"
    )

    add_arrow(ax, (1+6, 7.4+0.7), (10.5, 7.4+0.7))  # data → snapshots

    # ----- Row 2: Preprocess & Modularity ------------------------------------
    b_proj = add_box(
        ax, (1, 4.9), (6, 1.4),
        "Undirected projection & cleaning\n"
        "• drop self/parallel edges\n"
        "• (optional) keep largest component"
    )

    add_arrow(ax, (1+3, 7.4, ), (1+3, 4.9+1.4))            # down arrow (data→proj)
    add_arrow(ax, (10.5+3, 7.4), (10.5+3, 4.9+1.4))        # down arrow (snap→mod)

    b_mod = add_box(
        ax, (10.5, 4.9), (6, 1.4),
        "Community detection via modularity (Louvain)\n"
        r"Compute $Q_t$ (modularity), $k_t$ (community count)"
    )

    # ----- Row 3: Null models (branch) ---------------------------------------
    b_er = add_box(
        ax, (8.6, 2.4), (4.0, 1.4),
        r"Null A: Erdős–Rényi $G(n,p)$"+"\n"
        r"same $n,m$"
    )
    b_cfg = add_box(
        ax, (13.2, 2.4), (4.0, 1.4),
        "Null B: Configuration model\nsame degree sequence"
    )

    # split arrows from modularity box to nulls
    add_arrow(ax, (10.5+3, 4.9), (8.6+2.0, 2.4+1.4))   # to ER
    add_arrow(ax, (10.5+3, 4.9), (13.2+2.0, 2.4+1.4))  # to Config

    # ----- Row 4: Metrics & Outputs ------------------------------------------
    b_metrics = add_box(
        ax, (1, 2.4), (6, 1.4),
        r"Metrics"+"\n"+
        r"$Q_t,\,k_t$ (yearly),  $Q_{\mathrm{null}}$ ensembles,  $z_t = (Q_t-\mu)/\sigma$"
    )
    add_arrow(ax, (1+3, 4.9), (1+3, 2.4+1.4))  # proj → metrics
    add_arrow(ax, (8.6+2.0, 2.4), (1+6, 2.4+0.7))  # ER → metrics (merge)
    add_arrow(ax, (13.2, 2.4+0.7), (1+6, 2.4+0.7)) # Config → metrics (merge)

    b_outputs = add_box(
        ax, (4.8, 0.6), (8.4, 1.4),
        "Outputs / Figures\n"
        "• Time series: Q_t and k_t\n"
        "• Significance: z_t vs nulls (Fig. 2)\n"
        "• Community size distribution (Fig. 3)"
    )
    add_arrow(ax, (1+3, 2.4), (4.8+4.2, 0.6+1.4))

    # ----- Legend (minimal) ---------------------------------------------------
    # (Optional: show that boxes are stages; arrows indicate data flow)
    ax.text(0.6, 9.35, "Schematic methods pipeline", fontsize=12, weight="bold")

    # faint grid lines (comment out if not desired)
    for y in [6.9, 4.4, 1.9]:
        ax.add_line(Line2D([0.5, 17.5], [y, y], lw=0.4, color="#cccccc", ls="--", alpha=0.6))

    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"methods_schematic.{ext}", bbox_inches="tight")
    print("[DONE] Saved methods_schematic.pdf/.png/.svg")

if __name__ == "__main__":
    main()
