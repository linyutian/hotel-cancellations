"""Every figure is saved twice, for light and dark pages: <name>_light.png and <name>_dark.png.
Colours: series slots 1-3 of the validated reference palette (model, rule, historical rate)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hotels.config import FIGURES  # noqa: E402

THEMES = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", muted="#52514e", grid="#e4e3df",
                  model="#2a78d6", rule="#eb6834", hist="#1baf7a", neutral="#8a8984"),
    "dark": dict(surface="#1a1a19", text="#f0efec", muted="#c3c2b7", grid="#34332f",
                 model="#3987e5", rule="#d95926", hist="#199e70", neutral="#8a8984"),
}


def save(draw, name, size=(7, 4.2)):
    """draw(ax, colours) fills the axes; returns the light-mode path."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for theme, c in THEMES.items():
        with plt.rc_context({
            "figure.facecolor": c["surface"], "axes.facecolor": c["surface"],
            "axes.edgecolor": c["grid"], "axes.labelcolor": c["muted"], "text.color": c["text"],
            "xtick.color": c["muted"], "ytick.color": c["muted"], "grid.color": c["grid"],
            "axes.grid": True, "grid.linewidth": 0.6, "axes.spines.top": False,
            "axes.spines.right": False, "font.size": 10, "legend.frameon": False,
            "lines.linewidth": 2, "axes.axisbelow": True,
        }):
            fig, ax = plt.subplots(figsize=size)
            draw(ax, c)
            fig.tight_layout()
            fig.savefig(FIGURES / f"{name}_{theme}.png", dpi=160)
            plt.close(fig)
    return FIGURES / f"{name}_light.png"
