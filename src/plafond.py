"""Plafond atteignable : jusqu'ou un modele peut-il monter sur ces deux taches ?

Sans plafond, un AUC de 0,95 ne veut rien dire. On borne donc le possible avec
des oracles qui TRICHENT volontairement : ils connaissent le resultat de la saison.
Aucun chiffre produit ici n'est une performance du modele.

Usage : python src/plafond.py [dossier_data] [dossier_sorties]
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

# Les chemins par defaut sont calcules depuis ce fichier, pas depuis le
# dossier courant : le script marche donc quel que soit l'endroit d'ou on le lance.
RACINE = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RACINE / "figures"
sys.argv = [sys.argv[0], str(DATA), str(OUT)]
import model  # noqa: E402


def main():
    OUT.mkdir(exist_ok=True)
    m = model.build_features(model.load_results())
    res = {"note": "Oracles qui connaissent le resultat de la saison. "
                   "Bornes du possible, jamais des performances du modele."}

    # ---------------------------------------------------------------- podium
    # Oracle : la place moyenne REELLEMENT obtenue par le pilote sur la saison.
    # C'est la meilleure mesure de force possible, et elle est inconnaissable avant.
    podium = {}
    for year in model.SEASONS:
        season = m[m.year == year]
        moyenne = season.groupby("Abbreviation")["Position"].transform("mean")
        podium[int(year)] = {
            "grille_seule": round(float(roc_auc_score(season.podium, -season.GridPosition)), 4),
            "oracle_hierarchie_reelle": round(float(roc_auc_score(season.podium, -moyenne)), 4),
        }
    res["podium"] = podium

    # Part d'aleatoire : ce qu'aucune variable d'avant-course ne peut attraper
    alea = {}
    for year in model.SEASONS:
        season = m[m.year == year]
        pod = season[season.podium == 1]
        top3 = season[season["GridPosition"] <= 3]
        alea[int(year)] = {
            "podiums_partis_au_dela_de_P5": round(float((pod["GridPosition"] > 5).mean()), 3),
            "abandons_du_top3_de_la_grille": round(float(top3["retired"].mean()), 3),
        }
    res["aleatoire"] = alea

    # ----------------------------------------------------------------- titre
    # Oracle : on remplace la force estimee par la force reellement constatee sur
    # toute la saison (logit du taux de podium realise), puis on simule normalement.
    # Question posee : meme en connaissant l'avenir, pouvait-on appeler le titre ?
    titre, justes, briers = {}, 0, []
    for year in model.SEASONS:
        season = m[m.year == year]
        vrai = model.CHAMPIONS[int(year)]
        taux = season.groupby("Abbreviation")["podium"].mean().clip(1e-3, 1 - 1e-3)
        force = np.log(taux / (1 - taux))
        for after in (0, 6, 12, 18):
            etat = dict(model.forecast_state(m, year, after, seed=0))
            etat["strength"] = force.reindex(etat["drivers"]).fillna(force.min()).to_numpy()
            dist, _ = model.simulate_title(etat, model.SIGMA, model.ALPHA, seed=0)
            p = float(dist.get(vrai, 0.0))
            justes += int(dist.index[0] == vrai)
            briers.append((1 - p) ** 2)
            titre.setdefault(str(year), {})[after] = {
                "favori": dist.index[0], "probabilite_favori": round(float(dist.iloc[0]), 3),
                "probabilite_vrai_champion": round(p, 3),
                "juste": bool(dist.index[0] == vrai)}
    res["titre"] = titre
    res["titre_resume"] = {"cases": len(briers), "bon_nom": justes,
                           "brier": round(float(np.mean(briers)), 4)}

    (OUT / "plafond.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["podium"], indent=1))
    print(json.dumps(res["titre_resume"], indent=1))
    print(f"\nEcrit dans {OUT / 'plafond.json'}")


if __name__ == "__main__":
    main()
