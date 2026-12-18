"""Deux questions auxquelles le projet ne repondait pas.

1. Les probabilites de podium sont-elles mieux calibrees si on les normalise par
   course ? Le modele distribue environ 3,3 unites de probabilite par Grand Prix
   alors qu'il n'y a exactement 3 places de podium. Diviser par la somme et
   remultiplier par 3 corrige ce trop-plein sans rien reapprendre.

2. La complexite de XGBoost est-elle meritee ? On compare au meme protocole une
   regression logistique sur les memes variables que XGBoost, puis sur 3 variables
   seulement. Si l'ecart est faible, il faut l'ecrire.

Les decisions se prennent sur 2021-2024. 2025 est reporte pour information.

Usage : python src/references.py [dossier_data] [dossier_sorties]
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import model as M

REGLAGE = [2021, 2022, 2023, 2024]   # les seules saisons ou l'on decide
TOUTES = [2021, 2022, 2023, 2024, 2025]
# Meme representation que le modele, sinon la comparaison porterait sur deux
# choses a la fois (la forme du modele ET le codage des variables).
SIMPLES = ["GridPosition", "gap_to_pole_pct", "points_norm_rk"]
# Etiquette calculee : elle disait "10 variables" alors que FEATURES en compte 11
# depuis l'ajout d'overtaking. Un nom ecrit en dur finit toujours par mentir.
TOUTES_LBL = f"logistique {len(M.FEATURES)} variables"


def normalise_par_course(season, score):
    """Ramene la somme des probabilites d'une course aux 3 places de podium.

    Le classement A L'INTERIEUR d'une course est inchange : le nombre de podiums
    trouves ne peut pas bouger. Ce qui change, c'est la comparaison ENTRE courses,
    donc l'AUC groupee, le log-loss et le Brier.
    """
    s = pd.Series(score, index=season.index)
    total = s.groupby(season["round"]).transform("sum")
    return (s / total * 3).clip(upper=1.0).to_numpy()


def logistique(m, year, features, seed=0, jusqua_year=False):
    """Meme decoupage en marche avant que XGBoost.

    jusqua_year=False : apprend sur < year-1, exactement comme XGBoost, qui garde
    year-1 comme alarme d'arret precoce. C'est la comparaison a donnees egales.
    jusqua_year=True : apprend sur < year. La regression logistique n'a pas besoin
    d'alarme d'arret, donc c'est son meilleur reglage legitime. Aucune des deux ne
    touche a la saison testee.
    """
    tr = m[m.year < (year if jusqua_year else year - 1)]
    tube = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, random_state=seed))
    tube.fit(tr[features], tr["podium"])
    return tube


def main():
    df = M.load_results()
    M.check_champions(df)
    m = M.build_features(df)

    lignes, gardes = [], {}
    for year in TOUTES:
        season = m[m.year == year]
        # XGBoost : meme chiffre que model.py, moyenne de 5 graines
        xgb = np.mean([M.predict(*M.train(m, year, seed=s), season) for s in range(5)], axis=0)
        variantes = {
            "grille seule": -season["GridPosition"].to_numpy().astype(float),
            "XGBoost": xgb,
            "XGBoost normalisé par course": normalise_par_course(season, xgb),
            TOUTES_LBL: logistique(m, year, M.FEATURES).predict_proba(
                season[M.FEATURES])[:, 1],
            TOUTES_LBL + " (+ année de validation)": logistique(
                m, year, M.FEATURES, jusqua_year=True).predict_proba(season[M.FEATURES])[:, 1],
            "logistique 3 variables": logistique(m, year, SIMPLES).predict_proba(
                season[SIMPLES])[:, 1],
        }
        for nom, score in variantes.items():
            # La grille seule n'est pas une probabilite : pas de log-loss ni de Brier.
            r = M.podium_metrics(season, score, proba=(nom != "grille seule"))
            lignes.append({"saison": int(year), "variante": nom, **r})
        if year in REGLAGE:
            for nom, score in variantes.items():
                gardes.setdefault(nom, []).extend(score)
            gardes.setdefault("_saison", []).extend(season["year"])
            gardes.setdefault("_round", []).extend(season["round"])
            gardes.setdefault("_podium", []).extend(season["podium"])
        print(f"  {year} fait")

    t = pd.DataFrame(lignes)
    scores = pd.DataFrame(gardes)
    reglage = t[t.saison.isin(REGLAGE)].groupby("variante", sort=False).agg(
        auc=("auc", "mean"), precision_moyenne=("average_precision", "mean"),
        podiums=("podiums_found", "sum"), log_loss=("log_loss", "mean"),
        brier=("brier", "mean"), proba_par_course=("probabilities_per_race", "mean"))

    print("\n=== 2021-2024 : les saisons de decision ===")
    print(reglage.round(4).to_string())
    print("\n=== 2025, pour information seulement ===")
    print(t[t.saison == 2025].set_index("variante")[
        ["auc", "average_precision", "podiums_found", "log_loss", "brier",
         "probabilities_per_race"]].round(4).to_string())

    # Incertitude : on re-tire les 86 courses de 2021-2024 avec remise, 5000 fois.
    # Un intervalle qui contient zero veut dire qu'on ne peut pas departager.
    courses = list(scores.groupby(["_saison", "_round"]).indices.values())
    rng = np.random.default_rng(0)
    tirages = [np.concatenate([courses[i] for i in rng.integers(0, len(courses), len(courses))])
               for _ in range(5000)]
    from sklearn.metrics import average_precision_score, roc_auc_score
    ecarts = {}
    for nom in reglage.index:
        if nom == "XGBoost":
            continue
        da, dp = [], []
        for idx in tirages:
            y = scores["_podium"].to_numpy()[idx]
            if y.sum() == 0 or y.sum() == len(y):
                continue
            a, b = scores[nom].to_numpy()[idx], scores["XGBoost"].to_numpy()[idx]
            da.append(roc_auc_score(y, a) - roc_auc_score(y, b))
            dp.append(average_precision_score(y, a) - average_precision_score(y, b))
        ecarts[nom] = {
            "auc": [float(np.mean(da)), *map(float, np.percentile(da, [2.5, 97.5]))],
            "precision_moyenne": [float(np.mean(dp)), *map(float, np.percentile(dp, [2.5, 97.5]))],
        }

    print("\n=== Ecart contre XGBoost sur 2021-2024, et intervalle a 95 % ===")
    par_saison = t[t.saison.isin(REGLAGE)].pivot(
        index="variante", columns="saison", values="average_precision")
    for nom, e in ecarts.items():
        a, p_ = e["auc"], e["precision_moyenne"]
        gagne = int((par_saison.loc[nom] > par_saison.loc["XGBoost"]).sum())
        zero_a = "" if a[1] > 0 or a[2] < 0 else "  (contient zero)"
        zero_p = "" if p_[1] > 0 or p_[2] < 0 else "  (contient zero)"
        print(f"{nom}")
        print(f"    AUC                {a[0]:+.4f}  [{a[1]:+.4f} ; {a[2]:+.4f}]{zero_a}")
        print(f"    precision moyenne  {p_[0]:+.4f}  [{p_[1]:+.4f} ; {p_[2]:+.4f}]{zero_p}")
        print(f"    meilleure sur {gagne} saison(s) de reglage sur 4")

    M.OUT.mkdir(parents=True, exist_ok=True)
    (M.OUT / "references.json").write_text(json.dumps({
        "saisons_de_decision": REGLAGE,
        "variables_simples": SIMPLES,
        "par_saison": lignes,
        "resume_2021_2024": reglage.reset_index().to_dict("records"),
        "ecart_contre_xgboost_2021_2024": ecarts,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEcrit : {(M.OUT / 'references.json').resolve()}")


if __name__ == "__main__":
    sys.exit(main())
