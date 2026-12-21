"""Read across a row to change the inflow and down a column to change cooling."""

from pathlib import Path

import matplotlib.pyplot as plt

try:
    import dbfplot
except ModuleNotFoundError:
    dbfplot = None

sonic_ratios = [0.1, 1, 10]
slopes = {-2/3: "-2/3", 0: "0", 1/2: "+1/2"}  # numerical values and their TeX labels


def regime_panels():
    if dbfplot is not None:
        dbfplot.use(font="computer-modern", latex=True)
    else:
        # Matplotlib bundles Computer Modern for readers without a TeX installation.
        plt.rc("font", family="cmr10")
        plt.rc("mathtext", fontset="cm")
        plt.rc("axes.formatter", use_mathtext=True)
        plt.rc("xtick", labelsize=8)
        plt.rc("ytick", labelsize=8)

    fig, axes = plt.subplots(3, 3, sharex=True, sharey=True, figsize=(6.5, 5.35))
    fig.subplots_adjust(left=0.096, right=0.947, bottom=0.092, top=0.942,
                        wspace=0.115, hspace=0.105)
    for ax in axes.flat:
        ax.tick_params(which="both", top=True, bottom=True, left=True, right=True, direction="in")
    for ax, S in zip(axes[0], sonic_ratios):
        ax.text(0.5, 1.055, rf"$R_{{\rm sonic}}/R_\star = {S:g}$", transform=ax.transAxes,
                ha="center", va="bottom", color="#203448", fontsize=9)
    for ax, label in zip(axes[:, -1], slopes.values()):
        ax.text(1.065, 0.5, rf"$\alpha = {label}$", transform=ax.transAxes,
                ha="left", va="center", rotation=-90, color="#203448", fontsize=9)
    return fig, axes


def save_figure(fig, filename):
    output = Path(__file__).with_name(filename)
    if dbfplot is not None:
        # Three rows need a taller canvas than the standard paper figure.
        dbfplot.savefig(fig, output, strict=True, ignore=("figure.size",))
    else:
        fig.savefig(output)
    plt.close(fig)
