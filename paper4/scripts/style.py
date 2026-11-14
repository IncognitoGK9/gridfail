"""Figure style: dataviz-skill categorical slots (validated, light mode), thin marks, recessive grid, legend + distinct markers (three slots sit below 3:1 contrast, so labels/legend are mandatory)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4", "ink": "#0b0b0b", "sec": "#52514e", "grid": "#d9d8d4"}
MODEL = {"OWN": ("#eb6834", "s"), "F1": ("#1baf7a", "^"), "COLD": ("#2a78d6", "o"), "FULL": ("#52514e", "D")}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": C["sec"], "axes.linewidth": 0.6, "axes.labelcolor": C["ink"], "xtick.color": C["sec"], "ytick.color": C["sec"],
                     "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.4, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.2, "pdf.fonttype": 42, "figure.dpi": 150})
