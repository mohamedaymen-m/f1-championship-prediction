"""Graphiques de diagnostic de la prevision du champion.

Ne reentraine rien : lit figures/champion_forecast.csv, figures/results.json et data/.

Usage : python src/diagnostic.py [dossier_data] [dossier_sorties]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

# Les chemins par defaut sont calcules depuis ce fichier, pas depuis le
# dossier courant : le script marche donc quel que soit l'endroit d'ou on le lance.
RACINE = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RACINE / "figures"
sys.argv = [sys.argv[0], str(DATA), str(OUT)]
import model  # noqa: E402  (lit DATA via sys.argv)

FIG = OUT / "diagnostic"

# Palette validee (mode clair) : voir references/palette.md de la competence dataviz
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
INK, INK2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "savefig.bbox": "tight",
    "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "legend.frameon": False,
})


def dress(ax, yaxis=True):
    """Chrome discret : pas de cadre, grille en filet sur l'axe des valeurs."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    if yaxis:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    ax.tick_params(length=0)


def rounded_bars(ax, xs, heights, width, color, radius_px=5):
    """Barres a sommet arrondi, pied carre sur la ligne de base.

    Le rayon est donne en pixels : il est converti en unites de donnees pour
    chaque axe, sinon l'arrondi s'etire avec l'echelle.
    """
    ax.figure.canvas.draw()
    box = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px_x, px_y = box.width / (x1 - x0), box.height / (y1 - y0)
    r, aspect = radius_px / px_x, px_x / px_y
    for x, h in zip(xs, heights):
        if h <= 0:
            continue
        ax.add_patch(FancyBboxPatch(
            (x - width / 2, 0), width, h,
            boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=aspect,
            linewidth=0, facecolor=color, zorder=2))
        # pied carre : on recouvre l'arrondi du bas
        ax.add_patch(Rectangle((x - width / 2, 0), width,
                               min(r * aspect, h), linewidth=0,
                               facecolor=color, zorder=2))


def titre(ax, titre_txt, sous_titre):
    ax.set_title(titre_txt, loc="left", fontsize=12, fontweight="bold", pad=18)
    ax.text(0, 1.012, sous_titre, transform=ax.transAxes, fontsize=9,
            color=INK2, va="bottom")


# ---------------------------------------------------------------- donnees
cases = pd.read_csv(OUT / "champion_forecast.csv")
results = json.loads((OUT / "results.json").read_text())

cases["juste"] = cases["predicted"] == cases["champion"]
cases["naif_juste"] = cases["naive"] == cases["champion"]
cases["accord"] = cases["predicted"] == cases["naive"]
cases["brier_modele"] = (1 - cases["probability_of_champion"]) ** 2
cases["brier_naif"] = (1 - cases["naif_juste"].astype(float)) ** 2

seasons = [int(y) for y in sorted(cases["year"].unique())]
moments = [int(m) for m in sorted(cases["after_races"].unique())]

# Ecart de points champion / dauphin, calcule depuis les donnees (sprints compris)
df = model.load_results()
ecarts = {}
for y in seasons:
    tot = df[df.year == y].groupby("Abbreviation")["weekend_points"].sum().sort_values(ascending=False)
    ecarts[y] = {"champion": tot.index[0], "points": float(tot.iloc[0]),
                 "dauphin": tot.index[1], "points_dauphin": float(tot.iloc[1]),
                 "ecart": float(tot.iloc[0] - tot.iloc[1])}

FIG.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------- 1. grille des 20 cas
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for i, y in enumerate(seasons):
    for j, m in enumerate(moments):
        r = cases[(cases.year == y) & (cases.after_races == m)].iloc[0]
        couleur = GOOD if r["juste"] else CRITICAL
        ax.add_patch(FancyBboxPatch(
            (j + 0.02, i + 0.02), 0.96, 0.96,
            boxstyle="round,pad=0,rounding_size=0.06",
            linewidth=0, facecolor=couleur))
        ax.text(j + 0.5, i + 0.62, r["predicted"], ha="center", va="center",
                color="white", fontsize=11, fontweight="bold")
        ax.text(j + 0.5, i + 0.32, f"{r['probability']:.0%}", ha="center",
                va="center", color="white", fontsize=8.5)
        if not r["accord"]:
            ax.add_patch(FancyBboxPatch(
                (j + 0.02, i + 0.02), 0.96, 0.96,
                boxstyle="round,pad=0,rounding_size=0.06",
                linewidth=2.4, edgecolor=INK, facecolor="none"))
ax.set_xlim(0, len(moments)); ax.set_ylim(0, len(seasons))
ax.set_xticks(np.arange(len(moments)) + 0.5)
ax.set_xticklabels(["avant la saison", "apres 6 courses",
                    "apres 12 courses", "apres 18 courses"], fontsize=9)
ax.set_yticks(np.arange(len(seasons)) + 0.5)
ax.set_yticklabels([str(y) for y in seasons], fontsize=10, color=INK)
ax.xaxis.set_ticks_position("top"); ax.xaxis.set_label_position("top")
for side in ax.spines:
    ax.spines[side].set_visible(False)
ax.tick_params(length=0)
ax.set_title("Qui le modele annonce champion, et s'il a eu raison",
             loc="left", fontsize=12, fontweight="bold", pad=34)
ax.text(0, 1.085, "20 cas : 5 saisons x 4 moments de prevision. "
        "Cadre noir = le modele a ose un autre nom que le leader du moment.",
        transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
ax.text(0, -0.13, "  juste", transform=ax.transAxes, fontsize=9, color=INK2,
        va="center", ha="left")
ax.text(0, -0.21, "  faux", transform=ax.transAxes, fontsize=9, color=INK2,
        va="center", ha="left")
ax.scatter([-0.004], [-0.13], s=70, marker="s", color=GOOD,
           transform=ax.transAxes, clip_on=False)
ax.scatter([-0.004], [-0.21], s=70, marker="s", color=CRITICAL,
           transform=ax.transAxes, clip_on=False)
fig.savefig(FIG / "1_cas_champion.png"); plt.close(fig)

# --------------------------------- 2. proba donnee au vrai champion
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for k, y in enumerate(seasons):
    sub = cases[cases.year == y].sort_values("after_races")
    ax.plot(sub["after_races"], sub["probability_of_champion"],
            color=SERIES[k], linewidth=2, zorder=3 + k)
    ax.scatter(sub["after_races"], sub["probability_of_champion"],
               s=46, color=SERIES[k], edgecolor=SURFACE, linewidth=2,
               zorder=10 + k)
ax.axhline(0.5, color=AXIS, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
ax.text(18.3, 0.5, "pile ou face", fontsize=8, color=INK2, va="center")
dress(ax)
ax.set_xticks(moments)
ax.set_xticklabels(["avant", "apres 6", "apres 12", "apres 18"])
ax.set_ylim(-0.04, 1.06)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"])
ax.set_xlabel("moment de la prevision dans la saison")
titre(ax, "Probabilite que le modele accordait au futur champion",
      "Plus la courbe est basse, plus le modele ecartait celui qui allait gagner.")
champs = {y: ecarts[y]["champion"] for y in seasons}
ax.legend([plt.Line2D([], [], color=SERIES[k], linewidth=2)
           for k in range(len(seasons))],
          [f"{y} ({champs[y]})" for y in seasons],
          loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=5,
          fontsize=9, labelcolor=INK2, handlelength=1.4, columnspacing=1.4)
fig.savefig(FIG / "2_proba_vrai_champion.png"); plt.close(fig)

# ------------------------------------------- 3. calibration du favori
bornes = [0.0, 0.5, 0.7, 0.9, 1.0001]
noms = ["moins de 50 %", "de 50 a 70 %", "de 70 a 90 %", "plus de 90 %"]
etiquettes, annonce, reel, effectif = [], [], [], []
for nom, lo, hi in zip(noms, bornes[:-1], bornes[1:]):
    sub = cases[(cases["probability"] >= lo) & (cases["probability"] < hi)]
    if len(sub) == 0:
        continue
    etiquettes.append(nom)
    annonce.append(sub["probability"].mean())
    reel.append(sub["juste"].mean())
    effectif.append(len(sub))

fig, ax = plt.subplots(figsize=(7.4, 4.2))
for i, (a, r) in enumerate(zip(annonce, reel)):
    ax.plot([a, r], [i, i], color=AXIS, linewidth=2, zorder=2,
            solid_capstyle="round")
    ax.scatter([a], [i], s=150, color=SERIES[1], edgecolor=SURFACE,
               linewidth=2, zorder=3)
    ax.scatter([r], [i], s=150, color=SERIES[0], edgecolor=SURFACE,
               linewidth=2, zorder=4)
    gauche, droite = (a, r) if a < r else (r, a)
    ax.annotate(f"{a:.0%}", (a, i), textcoords="offset points",
                xytext=(-12 if a < r else 12, 0), ha="right" if a < r else "left",
                va="center", fontsize=9, fontweight="bold", color=INK)
    ax.annotate(f"{r:.0%}", (r, i), textcoords="offset points",
                xytext=(12 if a < r else -12, 0), ha="left" if a < r else "right",
                va="center", fontsize=9, fontweight="bold", color=INK)
    ecart = r - a
    ax.annotate("trop sur de lui" if ecart < -0.05 else
                ("trop prudent" if ecart > 0.05 else "juste"),
                (max(a, r), i), textcoords="offset points", xytext=(46, 0),
                ha="left", va="center", fontsize=8.5,
                color=CRITICAL if ecart < -0.05 else INK2)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(AXIS); ax.spines["bottom"].set_linewidth(0.8)
ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.set_ylim(-0.6, len(etiquettes) - 0.4)
ax.set_xlim(-0.02, 1.34)
ax.set_yticks(range(len(etiquettes)))
ax.set_yticklabels([f"{e}\n({n} cas)" for e, n in zip(etiquettes, effectif)],
                   fontsize=9, color=INK)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"])
ax.set_xlabel("sur les cas de la tranche")
ax.legend([plt.Line2D([], [], color=c, marker="o", linestyle="", markersize=9)
           for c in (SERIES[1], SERIES[0])],
          ["ce que le modele annoncait", "ce qui s'est reellement produit"],
          loc="lower center", bbox_to_anchor=(0.42, -0.34), ncol=2, fontsize=9,
          labelcolor=INK2, handletextpad=0.4, columnspacing=1.8)
titre(ax, "Le modele est-il aussi sur qu'il le pretend ?",
      "Les 20 cas groupes par niveau de confiance annonce. "
      "Point bleu a gauche du orange = le modele se croyait plus fort qu'il ne l'etait.")
fig.savefig(FIG / "3_calibration_favori.png"); plt.close(fig)

# ------------------------- 4. ecart de points champion / dauphin
fig, ax = plt.subplots(figsize=(7.2, 4.0))
vals = [ecarts[y]["ecart"] for y in seasons]
ax.set_xlim(-0.6, len(seasons) - 0.4)
ax.set_ylim(0, max(vals) * 1.15)
rounded_bars(ax, range(len(seasons)), vals, 0.6, SERIES[0])
for i, (y, v) in enumerate(zip(seasons, vals)):
    ax.annotate(f"{v:g} pts", (i, v), textcoords="offset points", xytext=(0, 7),
                ha="center", fontsize=10, fontweight="bold", color=INK)
    ax.annotate(f"{ecarts[y]['champion']} / {ecarts[y]['dauphin']}", (i, 0),
                textcoords="offset points", xytext=(0, -22), ha="center",
                fontsize=8.5, color=INK2, annotation_clip=False)
dress(ax)
ax.set_xticks(range(len(seasons)))
ax.set_xticklabels([str(y) for y in seasons], fontsize=10, color=INK)
ax.set_ylabel("points d'avance a la fin")
titre(ax, "Sur combien de saisons y avait-il vraiment quelque chose a predire ?",
      "Ecart final entre le champion et son dauphin, sprints compris.")
fig.savefig(FIG / "4_ecart_titre.png"); plt.close(fig)

# --------------------- 5. erreur de Brier par saison, modele vs naif
fig, ax = plt.subplots(figsize=(7.2, 4.0))
bm = [cases[cases.year == y]["brier_modele"].sum() for y in seasons]
bn = [cases[cases.year == y]["brier_naif"].sum() for y in seasons]
hi = max(max(bm), max(bn))
ax.set_xlim(-0.7, len(seasons) - 0.3)
ax.set_ylim(0, hi * 1.2)
idx = list(range(len(seasons)))
rounded_bars(ax, [i - 0.19 for i in idx], bm, 0.30, SERIES[0])
rounded_bars(ax, [i + 0.19 for i in idx], bn, 0.30, SERIES[1])
for i, y in enumerate(seasons):
    ax.annotate(f"{bm[i]:.2f}", (i - 0.19, bm[i]), textcoords="offset points",
                xytext=(0, 6), ha="center", fontsize=8.5, color=INK)
    ax.annotate(f"{bn[i]:.2f}", (i + 0.19, bn[i]), textcoords="offset points",
                xytext=(0, 6), ha="center", fontsize=8.5, color=INK)
dress(ax)
ax.set_xticks(range(len(seasons)))
ax.set_xticklabels([str(y) for y in seasons], fontsize=10, color=INK)
ax.set_ylabel("erreur cumulee sur 4 previsions (bas = mieux)")
ax.legend([plt.Line2D([], [], color=c, linewidth=6) for c in SERIES[:2]],
          ["modele", "reponse naive (le leader du moment)"],
          loc="upper left", bbox_to_anchor=(0, 1.0), fontsize=9, labelcolor=INK2,
          handlelength=1.1)
gagnees = sum(1 for a, b in zip(bm, bn) if a < b)
titre(ax, "Erreur de la probabilite donnee au vrai champion",
      f"Le modele ne gagne que sur {gagnees} saison(s) sur {len(seasons)}. "
      f"Total : {sum(bm):.2f} contre {sum(bn):.2f} pour le naif.")
fig.savefig(FIG / "5_brier_par_saison.png"); plt.close(fig)

# ------------------------------------------------------------- chiffres
resume = {
    "cas": int(len(cases)),
    "modele_juste": int(cases["juste"].sum()),
    "naif_juste": int(cases["naif_juste"].sum()),
    "meme_nom_que_le_naif": int(cases["accord"].sum()),
    "meme_nom_en_cours_de_saison": int(cases[cases.after_races > 0]["accord"].sum()),
    "cas_en_cours_de_saison": int((cases.after_races > 0).sum()),
    "brier_modele": round(float(cases["brier_modele"].mean()), 4),
    "brier_naif": round(float(cases["brier_naif"].mean()), 4),
    "brier_du_je_ne_sais_pas_50pct": 0.25,
    "par_moment": {
        int(m): {
            "modele_juste": int(cases[cases.after_races == m]["juste"].sum()),
            "naif_juste": int(cases[cases.after_races == m]["naif_juste"].sum()),
            "brier_modele": round(float(cases[cases.after_races == m]["brier_modele"].mean()), 4),
            "brier_naif": round(float(cases[cases.after_races == m]["brier_naif"].mean()), 4),
        } for m in moments},
    "ecart_titre": ecarts,
    "calibration": [{"tranche": e, "annonce": round(a, 4), "juste": round(r, 4), "n": n}
                    for e, a, r, n in zip(etiquettes, annonce, reel, effectif)],
    "podium_auc_2025": round(results["test_2025"]["model"]["auc"], 4),
    "podium_auc_2025_grille": round(results["test_2025"]["grid_only"]["auc"], 4),
}
(FIG / "diagnostic.json").write_text(json.dumps(resume, indent=1), encoding="utf-8")
print(json.dumps(resume, indent=1))
print(f"\n5 graphiques ecrits dans {FIG}")
