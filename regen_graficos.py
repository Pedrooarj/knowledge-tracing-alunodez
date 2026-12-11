"""Regera curvas.png e comparacao.png a partir de results/metrics.json e history.json, sem treinar de novo.

aluno.png depende do modelo treinado e continua vindo do kt.py.
Uso: .venv/Scripts/python.exe regen_graficos.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "results"
M = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
histories = json.loads((OUT / "history.json").read_text(encoding="utf-8"))
results = M["resultados_teste"]

INK, MUTED, GRID = "#1d2733", "#6b7480", "#e3e6ea"
COLORS = {"DKT LSTM": "#c2410c", "DKT GRU": "#2f6f8f", "DKT RNN": "#8a8f98"}
ROTULO = {"Media movel (ultimas 5)": "Média móvel (últimas 5)", "Regressao logistica (PFA)": "Regressão logística (PFA)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def virgula(ax, eixos="xy"):
    """Eixos com virgula decimal (apresentacao em portugues)."""
    from matplotlib.ticker import FuncFormatter
    for axis in [getattr(ax, e + "axis") for e in eixos]:
        def fmt(x, _, axis=axis):  # casas decimais conforme os ticks na hora de desenhar
            nd = max((len(f"{t:.6f}".rstrip("0").split(".")[1]) for t in axis.get_majorticklocs()), default=0)
            return f"{x:.{nd}f}".replace(".", ",")
        axis.set_major_formatter(FuncFormatter(fmt))

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for name, h in histories.items():
    e = [r["epoca"] for r in h]
    axs[0].plot(e, [r["loss_treino"] for r in h], color=COLORS[name], lw=2, label=f"{name} treino")
    axs[0].plot(e, [r["loss_val"] for r in h], color=COLORS[name], lw=2, ls="--", label=f"{name} validação")
    axs[1].plot(e, [r["auc_val"] for r in h], color=COLORS[name], lw=2, label=name)
axs[0].set_title("Loss (BCE) por época", color=INK, loc="left")
axs[1].set_title("AUC de validação por época", color=INK, loc="left")
axs[1].axhline(results["BKT"]["auc"], color=MUTED, ls=":", lw=1.5)
axs[1].text(1, results["BKT"]["auc"] + 0.002, "BKT (teste)", color=MUTED, fontsize=9)
for ax in axs:
    ax.set_xlabel("época")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(color=GRID, lw=0.8)
axs[0].legend(fontsize=8, frameon=False)
axs[1].legend(fontsize=9, frameon=False)
for ax in axs:
    virgula(ax)
fig.tight_layout()
fig.savefig(OUT / "curvas.png", dpi=180)

order = sorted(results, key=lambda k: results[k]["auc"])
fig, ax = plt.subplots(figsize=(8, 4))
vals = [results[k]["auc"] for k in order]
cols = [COLORS.get(k, "#b8bdc4") for k in order]
ax.barh([ROTULO.get(k, k) for k in order], vals, color=cols)
for i, v in enumerate(vals):
    ax.text(v + 0.003, i, f"{v:.3f}".replace(".", ","), va="center", color=INK, fontsize=10)
ax.set_xlim(0.6, max(vals) + 0.04)
ax.set_xlabel("AUC no teste")
ax.grid(axis="x", color=GRID, lw=0.8)
virgula(ax, "x")
fig.tight_layout()
fig.savefig(OUT / "comparacao.png", dpi=180)
print("ok")
