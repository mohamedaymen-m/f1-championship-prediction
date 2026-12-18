"""Graphiques du README, calcules a partir des donnees. Usage : python src/make_figures.py

Le graphique SHAP LIT figures/apprentissage.json, il ne recalcule rien.

Pourquoi : jusqu'au 18/12/2026 il appelait shap.TreeExplainer sur UNE SEULE graine
pendant que le tableau publie moyennait 5 graines. Les deux sorties se contredisaient
sur l'ordre des variables proches (rang d'ELO ecurie 12,3 % contre ecart a la pole
11,5 %, pour des ecarts-types de 0,018 et 0,036 : elles se chevauchent). Un lecteur
du README voyait un tableau et un graphique en desaccord. Une seule source desormais.

Lancer src/apprentissage.py avant ce script.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import model as M

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})


def clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


M.OUT.mkdir(exist_ok=True)
m = M.build_features(M.load_results())

by_season, _ = M.walk_forward(m)
years = list(by_season)
model_auc = [by_season[y]["auc"] for y in years]
grid_auc = [by_season[y]["grid_auc"] for y in years]
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=160)
y = np.arange(len(years))
ax.hlines(y, grid_auc, model_auc, color="#c3c2b7", linewidth=2)
ax.scatter(grid_auc, y, s=70, color=ORANGE, label="Starting grid only", zorder=3)
ax.scatter(model_auc, y, s=70, color=BLUE, label="Model", zorder=4)
for i in range(len(years)):
    ax.annotate(f"+{model_auc[i] - grid_auc[i]:.3f}", (model_auc[i], i), xytext=(9, -3.5),
                textcoords="offset points", color=MUTED, fontsize=9)
ax.set_yticks(y, [str(v) for v in years])
ax.invert_yaxis()
ax.set_xlim(min(grid_auc) - 0.006, max(model_auc) + 0.012)
ax.set_title("Podium ROC-AUC, each season predicted from earlier seasons", loc="left", pad=28)
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
clean(ax)
fig.tight_layout()
fig.savefig(M.OUT / "auc_by_season.png")

labels = {"GridPosition": "Grid position", "points_norm": "Points so far", "elo_team": "Team ELO",
          "elo_driver_rk": "Driver ELO rank in race", "elo_team_rk": "Team ELO rank in race",
          "points_norm_rk": "Points rank in race",
          "gap_to_pole_pct": "Gap to pole", "pos_gained_avg": "Places gained (last 5)",
          "elo_driver": "Driver ELO", "n_races_driver": "Driver experience",
          "race_number": "Race number", "era_flag": "2022+ rules",
          "dnf_rate": "Retirement rate (last 5)",
          "overtaking": "How hard this track is to pass on"}

source = M.OUT / "apprentissage.json"
if not source.exists():
    sys.exit(f"Lancer d'abord : python src/apprentissage.py  (il manque {source})")
shap_moyen = json.loads(source.read_text(encoding="utf-8"))["variables"]
shap_moyen = sorted(shap_moyen, key=lambda v: v["shap"])
noms = [labels.get(v["cle"], v["cle"]) for v in shap_moyen]
poids = [v["shap"] for v in shap_moyen]
# La barre d'erreur est la dispersion entre les 5 graines. Elle est la pour qu'on
# voie que l'ordre de deux variables voisines n'est pas tranche.
marges = [v["ecart_type"] for v in shap_moyen]

fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
ax.barh(noms, poids, height=0.6, color=BLUE,
        xerr=marges, error_kw=dict(ecolor=MUTED, elinewidth=1.2, capsize=3))
ax.set_title("What drives the podium probability (2025)", loc="left", pad=22)
ax.set_xlabel("Mean absolute SHAP value, averaged over 5 seeds (bars: spread across seeds)")
clean(ax)
fig.tight_layout()
fig.savefig(M.OUT / "shap_importance.png")
