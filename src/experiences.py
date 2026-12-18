"""Chaque nouvelle variable testee separement, contre la reference.

Comparaison APPARIEE par graine : meme graine, meme decoupage, donc la difference
est mesuree graine par graine, ce qui annule l'essentiel du bruit. Sans cela, un
ecart de 0,001 d'AUC est indistinguable du hasard du tirage.

Regle du projet : une variable n'est gardee que si elle ameliore sur 2021-2024.
Usage : python src/experiences.py [dossier_data] [dossier_sorties]
"""
import json
import sys
import time
from pathlib import Path

# Les chemins par defaut sont calcules depuis ce fichier, pas depuis le
# dossier courant : le script marche donc quel que soit l'endroit d'ou on le lance.
RACINE = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RACINE / "figures"
sys.argv = [sys.argv[0], str(DATA), str(OUT)]

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import model

REGLAGE = [2021, 2022, 2023, 2024]
GRAINES_PODIUM, GRAINES_TITRE = 10, 5
t0 = time.time()
df = model.load_results()


def podium_par_graine(m, feats):
    """AUC et precision moyenne, moyennees sur les 4 saisons, pour chaque graine."""
    aucs, aps = [], []
    for s in range(GRAINES_PODIUM):
        a, p = [], []
        for year in REGLAGE:
            season = m[m.year == year]
            mod, fill = model.train(m, year, feats, s)
            sc = model.predict(mod, fill, season)
            a.append(roc_auc_score(season.podium, sc))
            p.append(average_precision_score(season.podium, sc))
        aucs.append(np.mean(a)); aps.append(np.mean(p))
    return np.array(aucs), np.array(aps)


def titre(m, feats):
    vrai = model.forecast_state
    model.forecast_state = lambda mm, y, a, seed=42, participation=True, features=feats: \
        vrai(mm, y, a, seed, participation, features)
    try:
        cas = model.champion_backtest(m, model.SIGMA, model.ALPHA, REGLAGE, seeds=GRAINES_TITRE)
    finally:
        model.forecast_state = vrai
    t = model.title_metrics(cas)
    return t["points_mae_model"], t["brier_model"], t["model_correct"], t["cases"]


VARIANTES = [
    ("reference", {}, (), ()),
    ("+ team_pace_quali", {"team_pace": True}, ("team_pace_quali",), ()),
    ("+ team_late_form", {"late_form": True}, ("team_late_form",), ()),
    ("+ elo_teammate", {}, ("elo_teammate",), ()),
    ("era_flag vers annees_depuis_reset", {"reset_years": True}, ("annees_depuis_reset",), ("era_flag",)),
    ("ELO écurie débridé (K>=48)", {"team_kmin": 48}, (), ()),
    ("débutants à 1420", {"rookie_elo": 1420}, (), ()),
    ("débutants à 1460", {"rookie_elo": 1460}, (), ()),
    # Memoire des abandons : la forme de l'oubli change-t-elle quelque chose ?
    ("abandons : mémoire 3 courses", {"dnf_window": 3}, (), ()),
    ("abandons : mémoire 10 courses", {"dnf_window": 10}, (), ()),
    ("abandons : oubli progressif (2)", {"dnf_halflife": 2}, (), ()),
    ("abandons : oubli progressif (5)", {"dnf_halflife": 5}, (), ()),
    ("abandons : oubli progressif (10)", {"dnf_halflife": 10}, (), ()),
    # Hierarchie dans l'ecurie : la trace des consignes dans les resultats
    ("+ team_hierarchy", {"hierarchy": True}, ("team_hierarchy",), ()),
    # Type de circuit. Pas de drapeau "urbain / permanent" ecrit a la main : les
    # sources ne s'accordent pas (Montreal, Melbourne, Djeddah et Miami sont classes
    # differemment selon les listes). On utilise a la place ce que le circuit a
    # reellement produit par le passe, ce qui est verifiable dans les donnees :
    #   overtaking      = ecart moyen |grille - arrivee| aux editions precedentes
    #   circuit_avg_pos = place moyenne de CE pilote sur CE circuit par le passe
    # Les deux ne regardent que des courses deja disputees (shift implicite dans
    # build_features : la ligne est ecrite avant la mise a jour de l'historique).
    # overtaking a ete GARDEE le 17/12/2026 : elle fait donc partie de la reference,
    # et on teste maintenant son retrait (pour montrer ce qu'elle apporte) et l'ajout
    # de sa variable soeur.
    ("circuit : SANS difficulté à doubler", {}, (), ("overtaking",)),
    ("circuit : + historique du pilote", {}, ("circuit_avg_pos",), ()),
]

out, ref = {}, None
for nom, opts, extra, retire in VARIANTES:
    base = [f for f in model.FEATURES if f not in retire]
    feats = base + [f for f in extra if f not in base]   # jamais deux fois la meme colonne
    m = model.build_features(df, opts)
    aucs, aps = podium_par_graine(m, feats)
    mae, brier, top1, cas = titre(m, feats)
    out[nom] = {"aucs": aucs.tolist(), "aps": aps.tolist(), "mae": mae,
                "brier": brier, "top1": top1, "cas": cas}
    if ref is None:
        ref = out[nom]
    print(f"  {nom:<34} fait  ({time.time() - t0:.0f} s)")

print("\n=== PODIUM : difference appariee contre la reference, "
      f"{GRAINES_PODIUM} graines, 2021-2024 ===")
print(f"{'variante':<34}{'AUC':>9}{'ecart':>10}{'+/- 2 err':>11}{'verdict':>12}")
ra = np.array(ref["aucs"])
for nom, v in out.items():
    a = np.array(v["aucs"])
    d = a - ra
    err2 = 2 * d.std(ddof=1) / np.sqrt(len(d)) if nom != "reference" else 0.0
    verdict = "" if nom == "reference" else (
        "MIEUX" if d.mean() - err2 > 0 else ("PIRE" if d.mean() + err2 < 0 else "dans le bruit"))
    print(f"{nom:<34}{a.mean():>9.4f}{d.mean():>+10.4f}{err2:>11.4f}{verdict:>12}")

print(f"\n=== PRECISION MOYENNE (podiums rares : plus severe que l'AUC) ===")
print(f"{'variante':<34}{'prec.moy':>10}{'ecart':>10}{'+/- 2 err':>11}{'verdict':>12}")
rp = np.array(ref["aps"])
for nom, v in out.items():
    a = np.array(v["aps"])
    d = a - rp
    err2 = 2 * d.std(ddof=1) / np.sqrt(len(d)) if nom != "reference" else 0.0
    verdict = "" if nom == "reference" else (
        "MIEUX" if d.mean() - err2 > 0 else ("PIRE" if d.mean() + err2 < 0 else "dans le bruit"))
    print(f"{nom:<34}{a.mean():>10.4f}{d.mean():>+10.4f}{err2:>11.4f}{verdict:>12}")

print(f"\n=== TITRE ({GRAINES_TITRE} graines) ===")
print(f"{'variante':<34}{'MAE pts':>9}{'ecart':>9}{'Brier':>9}{'top1':>9}")
for nom, v in out.items():
    print(f"{nom:<34}{v['mae']:>9.2f}{v['mae'] - ref['mae']:>+9.2f}"
          f"{v['brier']:>9.4f}{str(v['top1']) + '/' + str(v['cas']):>9}")

resume = []
for nom, v in out.items():
    d = np.array(v["aucs"]) - ra
    dp = np.array(v["aps"]) - rp
    err = 2 * d.std(ddof=1) / np.sqrt(len(d)) if nom != "reference" else 0.0
    errp = 2 * dp.std(ddof=1) / np.sqrt(len(dp)) if nom != "reference" else 0.0
    resume.append({
        "variante": nom,
        "auc": round(float(np.mean(v["aucs"])), 4),
        "auc_ecart": round(float(d.mean()), 4),
        "auc_marge": round(float(err), 4),
        "ap": round(float(np.mean(v["aps"])), 4),
        "ap_ecart": round(float(dp.mean()), 4),
        "ap_marge": round(float(errp), 4),
        "mae": round(v["mae"], 2),
        "mae_ecart": round(v["mae"] - ref["mae"], 2),
        "brier": round(v["brier"], 4),
        "top1": v["top1"], "cas": v["cas"],
        "verdict": "reference" if nom == "reference" else (
            "mieux" if d.mean() - err > 0 else ("pire" if d.mean() + err < 0 else "dans le bruit")),
    })
(OUT / "experiences.json").write_text(json.dumps(
    {"critere": "AUC podium, 2021-2024, difference appariee sur 10 graines",
     "graines_podium": GRAINES_PODIUM, "graines_titre": GRAINES_TITRE,
     "resume": resume, "brut": out}, indent=2), encoding="utf-8")
print(f"\nTotal {time.time() - t0:.0f} s")
