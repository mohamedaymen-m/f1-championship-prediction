"""Deux leviers jamais essayes sur le modele lui-meme (17/12/2026).

Les 16 experiences du projet portaient TOUTES sur les variables. Ni les
hyperparametres ni la forme du modele n'avaient jamais ete touches : les valeurs
de PARAMS sont posees a la main depuis avril 2026 et aucun GridSearch n'existe
dans le depot.

1. MELANGE XGBoost + regression logistique. Motivation deja mesuree par
   references.py : sur 2021-2024 la logistique gagne nettement sur la precision
   moyenne (+0,040, intervalle excluant zero) et perd sur l'AUC, et l'avantage
   change de camp selon la saison (logistique devant en 2021-2022, XGBoost
   devant en 2024-2025). Deux modeles qui se trompent differemment : c'est
   exactement la situation ou un melange peut battre les deux.
   Poids fixe a 50/50, decide d'avance. La courbe des poids est calculee mais
   servira seulement de diagnostic, jamais a choisir : regler le poids sur
   2021-2024 reviendrait a mesurer sur ce qu'on a optimise.

2. REGLAGE DES HYPERPARAMETRES par recherche aleatoire.

BIAIS DE SELECTION, a lire avant les chiffres. Les deux leviers se choisissent
sur 2021-2024. Prendre le meilleur de N candidats bruites gonfle mecaniquement
le resultat sur ces memes saisons : avec 40 candidats et un bruit de +-0,002, le
maximum depasse la reference de 1,5 a 2 ecarts-types par pur hasard. Ce script
mesure cet effet au lieu de l'ignorer :
  - il compte combien de candidats battent la reference (si c'est la moitie,
    c'est du bruit et rien n'est a garder) ;
  - il repasse le candidat retenu sur 2025, qui n'a servi a aucun choix ici.
Regle du projet inchangee : on ne garde que ce qui ameliore, et 2026 reste la
seule saison vierge pour le test final.

Sortie : figures/variantes_modele.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M
from references import logistique

REGLAGE = [2021, 2022, 2023, 2024]   # les seules saisons ou l'on decide
CONFIRM = 2025                       # n'a servi a aucun choix ici
GRAINES = 5
N_CONFIGS = 40
TIRAGES = 5000

ESPACE = {
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.08, 0.12],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
    "reg_alpha": [0.0, 0.5, 1.0, 2.0],
}


def rang01(x):
    """Rang ramene entre 0 et 1. Un melange de rangs est insensible a l'echelle :
    il compare l'ORDRE des deux modeles, pas leurs probabilites, qui ne sont pas
    calibrees de la meme facon."""
    return rankdata(x) / len(x)


def scores_saison(m, year, graines=GRAINES):
    """Les deux modeles de base sur une saison, exactement comme ailleurs."""
    season = m[m.year == year]
    preds = [M.predict(*M.train(m, year, None, g), season) for g in range(graines)]
    xgb = np.mean(preds, axis=0)
    tube = logistique(m, year, M.FEATURES, jusqua_year=True)
    lr = tube.predict_proba(season[M.FEATURES])[:, 1]
    return season, xgb, lr


def melange(xgb, lr, w=0.5):
    return {"melange_proba": (1 - w) * xgb + w * lr,
            "melange_rang": (1 - w) * rang01(xgb) + w * rang01(lr)}


def bootstrap_paire(rows, a, b, n=TIRAGES, seed=0):
    """IC 95 % de metrique(a) - metrique(b), les MEMES courses re-tirees pour les
    deux modeles. L'appariement par course est ce qui rend l'intervalle lisible :
    il enleve la variabilite commune aux deux."""
    s = rows.assign(_a=a, _b=b)
    races = [g for _, g in s.groupby(["year", "round"])]
    rng = np.random.default_rng(seed)
    d_auc, d_ap = [], []
    for _ in range(n):
        bb = pd.concat([races[i] for i in rng.integers(0, len(races), len(races))])
        d_auc.append(roc_auc_score(bb.podium, bb._a) - roc_auc_score(bb.podium, bb._b))
        d_ap.append(average_precision_score(bb.podium, bb._a)
                    - average_precision_score(bb.podium, bb._b))
    out = {}
    for nom, d in (("auc", d_auc), ("average_precision", d_ap)):
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[nom] = {"ecart": float(np.mean(d)), "interval": [float(lo), float(hi)],
                    "exclut_zero": bool(lo > 0 or hi < 0)}
    out["courses"] = len(races)
    return out


# --------------------------------------------------------------- 1. le melange
def partie_melange(m):
    print("\n=== 1. Melange XGBoost + logistique ===", flush=True)
    par_saison, garde = {}, {}
    for year in REGLAGE + [CONFIRM]:
        season, xgb, lr = scores_saison(m, year)
        cand = {"xgboost": xgb, "logistique": lr}
        cand.update(melange(xgb, lr, 0.5))
        par_saison[year] = {
            nom: M.podium_metrics(season, s, proba=nom != "melange_rang")
            for nom, s in cand.items()}
        garde[year] = (season, cand)
        ligne = "  ".join(f"{n} {par_saison[year][n]['auc']:.4f}/"
                          f"{par_saison[year][n]['average_precision']:.4f}"
                          for n in cand)
        print(f"{year} (auc/precision)  {ligne}", flush=True)

    moyennes = {}
    for nom in ("xgboost", "logistique", "melange_proba", "melange_rang"):
        moyennes[nom] = {
            k: float(np.mean([par_saison[y][nom][k] for y in REGLAGE]))
            for k in ("auc", "average_precision", "podiums_found")}
    print("\nMoyennes 2021-2024 :", flush=True)
    for nom, v in moyennes.items():
        print(f"  {nom:16s} auc {v['auc']:.4f}  precision {v['average_precision']:.4f}"
              f"  podiums {v['podiums_found']:.1f}", flush=True)

    # Intervalles apparies contre XGBoost, sur les 86 courses de 2021-2024 groupees.
    rows = pd.concat([garde[y][0] for y in REGLAGE])
    ref = np.concatenate([garde[y][1]["xgboost"] for y in REGLAGE])
    ecarts = {}
    for nom in ("logistique", "melange_proba", "melange_rang"):
        a = np.concatenate([garde[y][1][nom] for y in REGLAGE])
        print(f"\n  bootstrap {nom} contre xgboost ({TIRAGES} tirages)...", flush=True)
        ecarts[nom] = bootstrap_paire(rows, a, ref)
        for k in ("auc", "average_precision"):
            e = ecarts[nom][k]
            print(f"    {k:20s} {e['ecart']:+.4f} "
                  f"[{e['interval'][0]:+.4f} ; {e['interval'][1]:+.4f}]"
                  f"  {'EXCLUT zero' if e['exclut_zero'] else 'contient zero'}", flush=True)

    # Diagnostic seulement : la forme de la courbe. Ne sert a aucun choix.
    courbe = []
    for w in np.arange(0, 1.01, 0.1):
        v = {"poids_logistique": round(float(w), 2)}
        for k, agg in (("auc", roc_auc_score), ("average_precision", average_precision_score)):
            vals = []
            for y in REGLAGE:
                season, cand = garde[y]
                vals.append(agg(season.podium, melange(cand["xgboost"], cand["logistique"], w)["melange_proba"]))
            v[k] = float(np.mean(vals))
        courbe.append(v)

    return {"par_saison": {str(k): v for k, v in par_saison.items()},
            "moyennes_reglage": moyennes,
            "ecart_contre_xgboost_2021_2024": ecarts,
            "courbe_poids_diagnostic": courbe,
            "note": "Poids 50/50 fixe d'avance. La courbe est un diagnostic, "
                    "elle n'a servi a aucun choix."}


# ------------------------------------------------------- 2. les hyperparametres
def train_params(m, year, params, seed):
    f = M.FEATURES
    tr, va = m[m.year < year - 1], m[m.year == year - 1]
    fill = tr[f].median()
    mdl = XGBClassifier(**params, random_state=seed, early_stopping_rounds=20)
    mdl.fit(tr[f].fillna(fill), tr["podium"],
            eval_set=[(va[f].fillna(fill), va["podium"])], verbose=False)
    return mdl, fill


def note_config(m, params, annees, graines):
    """AUC et precision moyennes sur les saisons demandees."""
    aucs, aps, pods = [], [], []
    for year in annees:
        season = m[m.year == year]
        preds = [M.predict(*train_params(m, year, params, g), season)
                 for g in range(graines)]
        s = np.mean(preds, axis=0)
        d = M.podium_metrics(season, s)
        aucs.append(d["auc"]); aps.append(d["average_precision"]); pods.append(d["podiums_found"])
    return {"auc": float(np.mean(aucs)), "average_precision": float(np.mean(aps)),
            "podiums_found": float(np.mean(pods))}


def partie_hyper(m):
    print(f"\n=== 2. Hyperparametres : {N_CONFIGS} configurations au hasard ===", flush=True)
    base = dict(M.PARAMS)
    t0 = time.time()
    ref3 = note_config(m, base, REGLAGE, 3)
    print(f"  reference (3 graines)  auc {ref3['auc']:.4f}  "
          f"precision {ref3['average_precision']:.4f}   [{time.time()-t0:.0f} s]", flush=True)

    rng = np.random.default_rng(0)
    essais = []
    for i in range(N_CONFIGS):
        p = dict(base)
        for k, choix in ESPACE.items():
            p[k] = choix[int(rng.integers(0, len(choix)))]
        r = note_config(m, p, REGLAGE, 3)
        essais.append({"params": {k: p[k] for k in ESPACE}, **r})
        print(f"  {i+1:2d}/{N_CONFIGS}  auc {r['auc']:.4f}  "
              f"precision {r['average_precision']:.4f}", flush=True)

    mieux_ap = sum(e["average_precision"] > ref3["average_precision"] for e in essais)
    mieux_auc = sum(e["auc"] > ref3["auc"] for e in essais)
    print(f"\n  battent la reference : {mieux_ap}/{N_CONFIGS} en precision, "
          f"{mieux_auc}/{N_CONFIGS} en AUC", flush=True)

    best_ap = max(essais, key=lambda e: e["average_precision"])
    best_auc = max(essais, key=lambda e: e["auc"])

    # Le candidat retenu repasse a 5 graines, puis sur 2025 qui n'a servi a rien ici.
    retenu = dict(base); retenu.update(best_ap["params"])
    print("\n  candidat retenu (choisi sur la precision moyenne) :", flush=True)
    print("   ", json.dumps(best_ap["params"]), flush=True)
    verif = {"reference_2021_2024_5graines": note_config(m, base, REGLAGE, GRAINES),
             "retenu_2021_2024_5graines": note_config(m, retenu, REGLAGE, GRAINES),
             "reference_2025": note_config(m, base, [CONFIRM], GRAINES),
             "retenu_2025": note_config(m, retenu, [CONFIRM], GRAINES)}
    for k, v in verif.items():
        print(f"    {k:32s} auc {v['auc']:.4f}  precision {v['average_precision']:.4f}", flush=True)

    return {"n_configs": N_CONFIGS, "graines_recherche": 3,
            "reference_3graines": ref3,
            "battent_la_reference": {"average_precision": mieux_ap, "auc": mieux_auc,
                                     "sur": N_CONFIGS},
            "meilleur_precision": best_ap, "meilleur_auc": best_auc,
            "verification": verif,
            "note": "Le candidat est choisi sur 2021-2024, donc il y parait "
                    "meilleur qu'il ne l'est. La ligne 2025 est la seule lecture "
                    "non selectionnee."}


# --------------------------------------------- 3. le verdict, apparie par graine
# Trou trouve le 17/12/2026 en revoyant le projet : un tableau de confirmation etait publie
# de confirmation apparie sur 12 graines que AUCUN script du depot ne produisait,
# il avait ete calcule a la main. Un verdict publie doit se reproduire en relancant
# le depot, sinon il ne vaut rien. Ce bloc le produit.
GRAINES_VERDICT = 12


def partie_verdict(m, retenu):
    """Comparaison APPARIEE par graine, sur les saisons qui n'ont servi a aucun choix.

    Les parties 1 et 2 repondent a "ameliore-t-il sur 2021-2024 ?". Celle-ci
    repond a "se confirme-t-il ?", et c'est elle qui tranche.
    L'appariement graine par graine annule l'essentiel du bruit de tirage : sans
    lui, un ecart de 0,001 d'AUC est indistinguable du hasard.
    """
    print(f"\n=== 3. Verdict apparie, {GRAINES_VERDICT} graines ===", flush=True)
    out = {}
    for annee in (CONFIRM, REGLAGE[-1]):
        season = m[m.year == annee]
        # La logistique ne depend pas de la graine : on l'entraine une fois.
        lr = logistique(m, annee, M.FEATURES, jusqua_year=True).predict_proba(
            season[M.FEATURES])[:, 1]
        ref = {"auc": [], "ap": []}
        cand = {"melange": {"auc": [], "ap": []}, "hyperparametres": {"auc": [], "ap": []}}
        for g in range(GRAINES_VERDICT):
            xgb = M.predict(*M.train(m, annee, M.FEATURES, g), season)
            hyp = M.predict(*train_params(m, annee, retenu, g), season)
            for cle, sc in (("ref", xgb), ("melange", melange(xgb, lr)["melange_proba"]),
                            ("hyperparametres", hyp)):
                cible = ref if cle == "ref" else cand[cle]
                cible["auc"].append(roc_auc_score(season.podium, sc))
                cible["ap"].append(average_precision_score(season.podium, sc))
        res = {}
        for cle, v in cand.items():
            res[cle] = {}
            for met in ("auc", "ap"):
                d = np.array(v[met]) - np.array(ref[met])
                marge = 2 * d.std(ddof=1) / np.sqrt(len(d))
                res[cle][met] = {
                    "ecart": float(d.mean()), "marge": float(marge),
                    "verdict": ("dans le bruit" if abs(d.mean()) <= marge
                                else ("MIEUX" if d.mean() > 0 else "PIRE"))}
                print(f"  {annee}  {cle:16s} {met:3s} {d.mean():+.4f} +- {marge:.4f}  "
                      f"{res[cle][met]['verdict']}", flush=True)
        out[str(annee)] = res
    return {"graines": GRAINES_VERDICT, "par_annee": out,
            "note": "Appariee par graine. C'est ce bloc qui tranche, pas les "
                    "moyennes de reglage des parties 1 et 2."}


def main():
    df = M.load_results()
    M.check_champions(df)
    m = M.build_features(df)
    print(f"{len(m)} lignes, saisons {sorted(m.year.unique())}", flush=True)

    out = {"genere": time.strftime("%Y-%m-%d %H:%M"),
           "reglage": REGLAGE, "confirmation": CONFIRM,
           "melange": partie_melange(m),
           "hyperparametres": partie_hyper(m)}
    retenu = dict(M.PARAMS)
    retenu.update(out["hyperparametres"]["meilleur_precision"]["params"])
    out["verdict"] = partie_verdict(m, retenu)

    M.OUT.mkdir(parents=True, exist_ok=True)
    (M.OUT / "variantes_modele.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEcrit : {M.OUT / 'variantes_modele.json'}", flush=True)


if __name__ == "__main__":
    main()
