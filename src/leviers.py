"""Trois leviers jamais testes : variables relatives, ranker par course, monotonie.

Les 15 experiences de `experiences.py` portaient sur le CHOIX des variables, et
`variantes_modele.py` sur la forme du modele. Ces trois leviers-ci portent sur la
REPRESENTATION du probleme :

1. Variables relatives. La variable n 1 du modele (GridPosition, 41,3 % de la
   decision) est un RANG dans la course. Mais elo_driver, elo_team et points_norm
   sont des valeurs ABSOLUES, dont l'echelle derive d'une saison a l'autre : un ELO
   de 1700 ne veut pas dire la meme chose en 2018 et en 2025. On les convertit en
   rang parmi les voitures reellement engagees ce week-end.
2. XGBRanker groupe par course. Le modele actuel repond a 20 questions binaires
   independantes par Grand Prix. La vraie question est "qui est dans les 3 PARMI
   CES 20-LA". `rank:pairwise` optimise directement l'ordre dans le groupe.
   Reserve : l'AUC du projet est calculee sur la saison entiere, donc un gain
   intra-course peut ne pas s'y voir. Et le ranker ne sort pas de probabilite
   calibree : il ne peut pas alimenter la prevision de titre.
3. Contraintes de monotonie. On impose a XGBoost le sens physique evident
   (reculer sur la grille ne peut pas augmenter les chances de podium). C'est de la
   connaissance du sport injectee gratuitement, utile quand les donnees manquent.

Protocole : comparaison APPARIEE par graine sur 2021-2024, puis UNE confirmation
sur 2025. Regle du projet : garde seulement ce qui ameliore aux deux etapes.
Usage : python src/leviers.py [dossier_data] [dossier_sorties]
"""
import json
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RACINE / "figures"
sys.argv = [sys.argv[0], str(DATA), str(OUT)]

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier, XGBRanker
import model as M

REGLAGE = [2021, 2022, 2023, 2024]
CONFIRM = 2025
GRAINES = 12

# Sens physique de chaque variable, pour le levier 3. Seules les variables dont le
# sens ne fait aucun doute sont contraintes ; les autres restent libres (0).
MONO = {"GridPosition": -1, "gap_to_pole_pct": -1, "dnf_rate": -1,
        "elo_driver": 1, "elo_team": 1, "points_norm": 1,
        "elo_driver_rk": 1, "elo_team_rk": 1, "points_norm_rk": 1}
A_RANGER, RANGS = M.A_RANGER, M.RANGS
# La reference de ce fichier est le modele d'AVANT le levier 1, donc les valeurs
# absolues. On substitue chaque rang par sa valeur absolue A SA PLACE : avec
# colsample_bytree < 1, XGBoost tire ses colonnes au hasard, donc changer leur
# ORDRE change le modele meme a graine egale. Reconstruire la liste en mettant les
# absolues a la fin donnerait une fausse reference.
ABSOLU = [c[:-3] if c in RANGS else c for c in M.FEATURES]

t0 = time.time()
df = M.load_results()
base = M.build_features(df)
base["qid"] = base.groupby(["year", "round"], sort=False).ngroup()


def scores_classifieur(m, year, feats, seed, mono=None):
    params = dict(M.PARAMS)
    if mono:
        params["monotone_constraints"] = tuple(mono.get(f, 0) for f in feats)
    tr, va = m[m.year < year - 1], m[m.year == year - 1]
    season = m[m.year == year]
    fill = tr[feats].median()
    mod = XGBClassifier(**params, random_state=seed, early_stopping_rounds=20)
    mod.fit(tr[feats].fillna(fill), tr["podium"],
            eval_set=[(va[feats].fillna(fill), va["podium"])], verbose=False)
    return season, mod.predict_proba(season[feats].fillna(fill))[:, 1]


def scores_ranker(m, year, feats, seed):
    """Meme decoupage, meme arret precoce, mais l'objectif est l'ordre DANS la course."""
    tr = m[m.year < year - 1].sort_values("qid")
    va = m[m.year == year - 1].sort_values("qid")
    season = m[m.year == year]
    fill = tr[feats].median()
    mod = XGBRanker(**{k: v for k, v in M.PARAMS.items() if k != "eval_metric"},
                    objective="rank:pairwise", eval_metric="ndcg@3",
                    random_state=seed, early_stopping_rounds=20)
    mod.fit(tr[feats].fillna(fill), tr["podium"], qid=tr["qid"],
            eval_set=[(va[feats].fillna(fill), va["podium"])], eval_qid=[va["qid"]],
            verbose=False)
    return season, mod.predict(season[feats].fillna(fill))


def mesure(season, sc):
    s = season.assign(sc=sc)
    trouves = sum(r.nlargest(3, "sc")["podium"].sum() for _, r in s.groupby("round"))
    return (roc_auc_score(s.podium, s.sc), average_precision_score(s.podium, s.sc),
            int(trouves))


VARIANTES = [
    ("référence (valeurs absolues)", "clf", base, ABSOLU, None),
    ("rangs dans la course (en remplacement)", "clf", base, M.FEATURES, None),
    ("rangs dans la course (en plus)", "clf", base, ABSOLU + RANGS, None),
    ("XGBRanker groupé par course", "rnk", base, ABSOLU, None),
    ("contraintes de monotonie", "clf", base, ABSOLU, MONO),
    ("rangs + monotonie", "clf", base, M.FEATURES, MONO),
]


def par_graine(kind, m, feats, mono, saisons):
    """AUC, precision moyenne et podiums trouves, pour chaque graine."""
    A, P, T = [], [], []
    for s in range(GRAINES):
        a, p, t = [], [], []
        for year in saisons:
            if kind == "rnk":
                season, sc = scores_ranker(m, year, feats, s)
            else:
                season, sc = scores_classifieur(m, year, feats, s, mono)
            x, y, z = mesure(season, sc)
            a.append(x); p.append(y); t.append(z)
        A.append(np.mean(a)); P.append(np.mean(p)); T.append(np.sum(t))
    return np.array(A), np.array(P), np.array(T)


def verdict(d, marge):
    if marge == 0:
        return "identique"
    if abs(d) <= marge:
        return "dans le bruit"
    return "MIEUX" if d > 0 else "PIRE"


# Deuxieme question, posee une seule fois : la monotonie apporte-t-elle encore
# quelque chose PAR-DESSUS les rangs, qui sont desormais le modele publie ? La
# comparaison precedente mesure tout contre l'ancien modele, donc elle ne peut pas
# y repondre. C'est une consultation de plus de 2025, et elle est declaree comme
# telle quelle dans les notes du projet.
SUR_PUBLIE = [
    ("modèle publié (rangs)", "clf", base, M.FEATURES, None),
    ("+ contraintes de monotonie", "clf", base, M.FEATURES, MONO),
]

resultats = {"protocole": {"graines": GRAINES, "reglage": REGLAGE, "confirmation": CONFIRM,
                           "monotonie": MONO, "variables_rangees": A_RANGER},
             "reglage": [], "confirmation": [],
             "sur_publie_reglage": [], "sur_publie_confirmation": []}


def compare(jeu, etape, saisons, cle):
    ref = None
    print(f"\n=== {etape} {saisons} ===", flush=True)
    for nom, kind, m, feats, mono in jeu:
        A, P, T = par_graine(kind, m, feats, mono, saisons)
        # "retenu" se decide ici, ou l'on sait ce qu'est le modele publie, et pas
        # dans la page. Un tableau qui mesure tout contre l'ANCIEN modele rend la
        # combinaison "rangs + monotonie" verte partout alors qu'elle est rejetee :
        # son gain vient des rangs, pas de la monotonie (voir sur_publie_*).
        ligne = {"nom": nom, "auc": float(A.mean()), "ap": float(P.mean()),
                 "podiums": float(T.mean()), "n_variables": len(feats),
                 "retenu": bool(kind == "clf" and mono is None and feats == M.FEATURES)}
        if ref is None:
            ref = (A, P, T)
            ligne["verdict_auc"] = ligne["verdict_ap"] = "reference"
        else:
            for c, cur, r in (("auc", A, ref[0]), ("ap", P, ref[1]), ("podiums", T, ref[2])):
                d = cur - r
                marge = 2 * d.std(ddof=1) / np.sqrt(len(d))
                ligne[f"d_{c}"] = float(d.mean())
                ligne[f"marge_{c}"] = float(marge)
                ligne[f"verdict_{c}"] = verdict(d.mean(), marge)
        resultats[cle].append(ligne)
        print(f"  {nom:42s} AUC {ligne['auc']:.4f}  AP {ligne['ap']:.4f}  "
              f"podiums {ligne['podiums']:.1f}  {ligne.get('verdict_ap', '')}", flush=True)


compare(VARIANTES, "REGLAGE", REGLAGE, "reglage")
compare(VARIANTES, "CONFIRMATION", [CONFIRM], "confirmation")
compare(SUR_PUBLIE, "MONOTONIE SUR LE MODELE PUBLIE, REGLAGE", REGLAGE, "sur_publie_reglage")
compare(SUR_PUBLIE, "MONOTONIE SUR LE MODELE PUBLIE, CONFIRMATION", [CONFIRM],
        "sur_publie_confirmation")

# Troisieme question : la monotonie abime-t-elle la prevision de titre, comme les
# rangs le faisaient ? Il faut le savoir avant de l'adopter, pas apres.
print("\n=== TITRE 2021-2024, avec et sans monotonie ===", flush=True)
resultats["titre"] = []
for nom, mono in (("sans monotonie", None), ("avec monotonie", MONO)):
    anciens = dict(M.PARAMS)
    if mono:
        M.PARAMS["monotone_constraints"] = tuple(
            mono.get(f, 0) for f in M.features_titre())
    try:
        cas = M.champion_backtest(base, M.SIGMA, M.ALPHA, REGLAGE, seeds=5)
    finally:
        M.PARAMS.clear(); M.PARAMS.update(anciens)
    t = M.title_metrics(cas)
    resultats["titre"].append({"nom": nom, "bon_nom": t["model_correct"], "cas": t["cases"],
                               "brier": t["brier_model"], "mae": t["points_mae_model"]})
    print(f"  {nom:16s} bon nom {t['model_correct']}/{t['cases']}  "
          f"Brier {t['brier_model']:.4f}  MAE {t['points_mae_model']:.2f}", flush=True)

resultats["secondes"] = round(time.time() - t0, 1)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "leviers.json").write_text(json.dumps(resultats, indent=2, ensure_ascii=False,
                                             allow_nan=False), encoding="utf-8")
print(f"\nEcrit {OUT / 'leviers.json'} en {resultats['secondes']} s")
