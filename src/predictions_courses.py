"""Exporte la prediction du modele pour CHAQUE pilote de CHAQUE course testee.

Pourquoi : jusqu'ici le projet ne publiait que des agregats (AUC, precision
moyenne, intervalles). Un lecteur ne peut ni les verifier ni les ressentir. Ce
fichier rend le modele verifiable course par course : on choisit un Grand Prix,
on voit ce que le modele a dit et ce qui s'est passe, erreurs comprises.

DEUX MOMENTS, c'est le point interessant. Le projet contient en realite deux
modeles qui parlent a deux instants du week-end :
  - "avant le week-end" : les 9 variables connues des le dimanche soir precedent,
    sans la grille ni l'ecart a la pole ;
  - "apres les qualifications" : les 11 variables, donc samedi vers 17 h.
La difference entre les deux colonnes mesure exactement ce que les qualifications
apprennent au modele. C'est le resultat que le projet affirmait (51,3 % de la
decision vient du samedi) sans jamais le montrer.

`overtaking` reste dans les DEUX modeles : la difficulte a doubler du circuit est
connue des mois a l'avance, elle n'est donc pas une information du samedi. Elle
n'est retiree que de la prevision de TITRE, et pour une autre raison (voir
SAISON_FEATURES dans model.py).

Aucune fuite : `train()` n'apprend que sur les saisons anterieures et s'arrete sur
year-1. La saison affichee n'a jamais ete vue par le modele qui la predit.

Le nom d'ecurie affiche est celui d'ORIGINE, pas celui de LINEAGE : le modele
traite Toro Rosso 2019 et Racing Bulls 2025 comme une seule ecurie, ce qui est
juste pour l'ELO, mais afficher "Racing Bulls" sur une course de 2019 serait faux
pour un lecteur.

Sortie : figures/predictions_courses.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M

GRAINES = 5
AVANT = [f for f in M.FEATURES if f not in M.QUALI_FEATURES]


def main():
    df = M.load_results()
    M.check_champions(df)
    m = M.build_features(df)

    # Nom d'ecurie d'origine, repris du fichier brut avant le remappage LINEAGE.
    brut = (df[["year", "round", "Abbreviation", "TeamName"]]
            .drop_duplicates(subset=["year", "round", "Abbreviation"])
            .rename(columns={"TeamName": "ecurie_origine"}))
    m = m.merge(brut, on=["year", "round", "Abbreviation"], how="left")

    print(f"{len(M.FEATURES)} variables apres les qualifs, {len(AVANT)} avant le week-end",
          flush=True)
    print(f"retirees avant le week-end : {M.QUALI_FEATURES}", flush=True)

    saisons = {}
    for year in M.SEASONS:
        season = m[m.year == year]
        apres = np.mean([M.predict(*M.train(m, year, None, g), season)
                         for g in range(GRAINES)], axis=0)
        avant = np.mean([M.predict(*M.train(m, year, AVANT, g), season)
                         for g in range(GRAINES)], axis=0)
        s = season.assign(p_apres=apres, p_avant=avant)

        courses, trouves = [], []
        for rnd, g in s.groupby("round"):
            g = g.sort_values("p_apres", ascending=False)
            pilotes = [[r.Abbreviation,
                        r.ecurie_origine if isinstance(r.ecurie_origine, str) else r.TeamName,
                        None if pd.isna(r.GridPosition) else int(r.GridPosition),
                        round(float(r.p_apres), 4), round(float(r.p_avant), 4),
                        None if pd.isna(r.Position) else int(r.Position),
                        float(r.Points)] for r in g.itertuples()]
            courses.append({"r": int(rnd), "nom": g.gp_name.iloc[0],
                            "pays": g.country.iloc[0], "circuit": g.circuit.iloc[0],
                            "p": pilotes})
            trouves.append(int(g.nlargest(3, "p_apres")["podium"].sum()))
        saisons[str(year)] = courses
        print(f"{year} : {len(courses)} courses, podiums trouves {sum(trouves)}/"
              f"{int(s.podium.sum())}", flush=True)

    out = {"genere": time.strftime("%Y-%m-%d %H:%M"), "graines": GRAINES,
           "champs": ["pilote", "ecurie", "grille", "proba_apres_qualifs",
                      "proba_avant_week_end", "arrivee", "points"],
           "variables_apres": M.FEATURES, "variables_avant": AVANT,
           "saisons": saisons}

    M.OUT.mkdir(parents=True, exist_ok=True)
    cible = M.OUT / "predictions_courses.json"
    cible.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"),
                                allow_nan=False), encoding="utf-8")
    print(f"\nEcrit : {cible} ({cible.stat().st_size // 1024} Ko)", flush=True)


if __name__ == "__main__":
    main()
