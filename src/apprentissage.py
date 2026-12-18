"""Sur quoi le modele s'appuie, et apprend-il trop ou pas assez ?

Produit figures/apprentissage.json :
  - importance SHAP de chaque variable (moyenne sur 5 graines)
  - AUC sur l'entrainement, la validation et le test, par saison  -> surapprentissage
  - courbe d'apprentissage : l'AUC monte-t-elle encore si on ajoute des saisons ?
  - nombre d'arbres retenu par l'arret precoce

Usage : python src/apprentissage.py [dossier_data] [dossier_sorties]
"""
import json
import sys
from pathlib import Path

import numpy as np
import shap
from sklearn.metrics import roc_auc_score

# Les chemins par defaut sont calcules depuis ce fichier, pas depuis le
# dossier courant : le script marche donc quel que soit l'endroit d'ou on le lance.
RACINE = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RACINE / "figures"
sys.argv = [sys.argv[0], str(DATA), str(OUT)]
import model  # noqa: E402

GRAINES = 5

NOMS = {
    "elo_driver_rk": "Rang d'ELO du pilote",
    "elo_team_rk": "Rang d'ELO de l'écurie",
    "points_norm_rk": "Rang aux points cette saison",
    "elo_driver": "ELO du pilote",
    "elo_team": "ELO de l'écurie",
    "n_races_driver": "Expérience du pilote",
    "GridPosition": "Place sur la grille",
    "gap_to_pole_pct": "Écart à la pole",
    "points_norm": "Points marqués cette saison",
    "dnf_rate": "Taux d'abandon récent",
    "pos_gained_avg": "Places gagnées récemment",
    "era_flag": "Ère 2022+",
    "race_number": "Numéro de la course",
    "overtaking": "Difficulté à doubler du circuit",
}
QUAND = {  # a quel moment du week-end la variable devient connue
    "GridPosition": "samedi, après les qualifications",
    "gap_to_pole_pct": "samedi, après les qualifications",
    "era_flag": "un an à l'avance (calendrier)",
    "race_number": "un an à l'avance (calendrier)",
    # Propre au circuit, pas au week-end : connue des la publication du calendrier.
    "overtaking": "un an à l'avance (calendrier)",
}


def main():
    OUT.mkdir(exist_ok=True)
    m = model.build_features(model.load_results())
    res = {}

    # ------------------------------------------------- 1. importance SHAP
    poids = []
    for s in range(GRAINES):
        mod, fill = model.train(m, 2025, seed=s)
        X = m.loc[m.year == 2025, model.FEATURES].fillna(fill)
        poids.append(np.abs(shap.TreeExplainer(mod).shap_values(X)).mean(0))
    moy, ecart = np.mean(poids, axis=0), np.std(poids, axis=0)
    total = moy.sum()
    res["variables"] = sorted(
        [{"cle": f, "nom": NOMS.get(f, f), "shap": float(moy[i]),
          "part": float(moy[i] / total), "ecart_type": float(ecart[i]),
          "connue": QUAND.get(f, "dimanche soir de la course précédente")}
         for i, f in enumerate(model.FEATURES)],
        key=lambda r: -r["shap"])

    # ------------------- 2. entrainement / validation / test par saison
    #  Un grand ecart entre entrainement et test = le modele apprend par coeur.
    lignes = []
    for year in model.SEASONS:
        tr, va, te = m[m.year < year - 1], m[m.year == year - 1], m[m.year == year]
        a_tr, a_va, a_te, arbres = [], [], [], []
        for s in range(GRAINES):
            mod, fill = model.train(m, year, seed=s)
            a_tr.append(roc_auc_score(tr.podium, model.predict(mod, fill, tr)))
            a_va.append(roc_auc_score(va.podium, model.predict(mod, fill, va)))
            a_te.append(roc_auc_score(te.podium, model.predict(mod, fill, te)))
            arbres.append(int(mod.best_iteration) + 1)
        lignes.append({"saison": int(year),
                       "entrainement": float(np.mean(a_tr)),
                       "validation": float(np.mean(a_va)),
                       "test": float(np.mean(a_te)),
                       "ecart": float(np.mean(a_tr) - np.mean(a_te)),
                       "arbres": float(np.mean(arbres)),
                       "saisons_apprises": int(tr.year.nunique()),
                       "lignes_apprises": int(len(tr))})
    res["apprentissage"] = lignes

    # --------------------------- 3. courbe d'apprentissage (test = 2025)
    #  On teste 2025 en apprenant sur de plus en plus de saisons passees.
    courbe = []
    for debut in range(2018, 2024):
        tr = m[(m.year >= debut) & (m.year < 2024)]
        va, te = m[m.year == 2024], m[m.year == 2025]
        aucs = []
        for s in range(GRAINES):
            fill = tr[model.FEATURES].median()
            mod = model.XGBClassifier(**model.PARAMS, random_state=s, early_stopping_rounds=20)
            mod.fit(tr[model.FEATURES].fillna(fill), tr["podium"],
                    eval_set=[(va[model.FEATURES].fillna(fill), va["podium"])], verbose=False)
            aucs.append(roc_auc_score(te.podium, model.predict(mod, fill, te)))
        courbe.append({"depuis": debut, "saisons": int(tr.year.nunique()),
                       "lignes": int(len(tr)), "auc_2025": float(np.mean(aucs)),
                       "ecart_type": float(np.std(aucs))})
    res["courbe"] = courbe
    res["grille_2025"] = float(roc_auc_score(
        m[m.year == 2025].podium, -m[m.year == 2025].GridPosition))

    (OUT / "apprentissage.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Variables, de la plus utilisee a la moins utilisee :")
    for v in res["variables"]:
        print(f"  {v['nom']:<30} {v['part']:>6.1%}")
    print("\nSaison  entrainement  test   ecart   arbres  saisons apprises")
    for l in lignes:
        print(f"  {l['saison']}      {l['entrainement']:.4f}    {l['test']:.4f}  "
              f"{l['ecart']:+.4f}   {l['arbres']:>5.1f}   {l['saisons_apprises']}")
    print("\nCourbe d'apprentissage (test 2025) :")
    for c in courbe:
        print(f"  depuis {c['depuis']} ({c['saisons']} saisons, {c['lignes']:>4} lignes) "
              f"-> AUC {c['auc_2025']:.4f}")
    print(f"  grille seule -> {res['grille_2025']:.4f}")
    print(f"\nEcrit dans {OUT / 'apprentissage.json'}")


if __name__ == "__main__":
    main()
