"""Championnat constructeurs : meme modele, meme simulation, cible plus facile.

Pourquoi c'est interessant : une ecurie aligne deux voitures, donc son total de
points moyenne deux pilotes. Le bruit se divise, les ecarts sont plus nets, et la
reponse naive (« celle qui mene ») devrait etre plus dure a battre, pas plus facile.
C'est donc un vrai second test du modele, pas une facilite.

Protocole identique au titre pilote : decoupage en marche avant, modele prive des
qualifications, forces figees a la date de la prevision, abandons et sprints simules,
et toujours une reponse naive a cote. Reglages SIGMA et ALPHA repris tels quels du
titre pilote, sans reglage sur les constructeurs : aucun chiffre n'est optimise ici.

Usage : python src/constructeurs.py [dossier_data] [dossier_sorties]
"""
import json
import sys

import numpy as np
import pandas as pd

import model as M

# Champions constructeurs officiels. Verite terrain codee en dur, comme pour les
# pilotes : un total recalcule ne doit jamais servir de reference a lui-meme.
CHAMPIONS = {2018: "Mercedes", 2019: "Mercedes", 2020: "Mercedes", 2021: "Mercedes",
             2022: "Red Bull Racing", 2023: "Red Bull Racing",
             2024: "McLaren", 2025: "McLaren", 2026: "Mercedes"}


def check_constructors(df, seasons=M.FINISHED):
    """Le total par ecurie doit retrouver le champion officiel. Sinon, on s'arrete."""
    for year, season in df.groupby("year"):
        if int(year) not in seasons or season["round"].nunique() < 15:
            continue
        total = season.groupby("TeamName")["weekend_points"].sum().sort_values(ascending=False)
        attendu = CHAMPIONS.get(int(year))
        if attendu and total.index[0] != attendu:
            raise SystemExit(
                f"{year} : le total donne {total.index[0]} ({total.iloc[0]:g} pts) "
                f"mais le champion officiel est {attendu} ({total.get(attendu, 0):g} pts)")
    return True


def forecast_constructors(m, year, after, sigma, alpha, n_sim=5000, seed=42):
    """Probabilite de titre constructeurs et points attendus, par ecurie."""
    st = M.forecast_state(m, year, after, seed=seed)
    total, rng = M.simulate_points(st, sigma, alpha, n_sim, seed)

    noms = list(st["team_start"].index)
    place = {t: i for i, t in enumerate(noms)}
    # Matrice pilote -> ecurie actuelle. On n'additionne que les points SIMULES :
    # les points deja acquis sont repris par ecurie, pour ne pas faire suivre a un
    # pilote ayant change d'ecurie les points marques sous son ancien maillot.
    agg = np.zeros((len(st["drivers"]), len(noms)))
    agg[np.arange(len(st["drivers"])), [place[t] for t in st["teams"]]] = 1.0
    gagnes = (total - st["start"]) @ agg
    cumul = gagnes + st["team_start"].to_numpy(float)

    winner = (cumul + rng.random(cumul.shape) * 1e-6).argmax(axis=1)
    wins = np.bincount(winner, minlength=len(noms)) / n_sim
    return (pd.Series(wins, index=noms).sort_values(ascending=False),
            pd.Series(cumul.mean(axis=0), index=noms))


def backtest(m, sigma, alpha, seasons=M.SEASONS, checkpoints=(0, 6, 12, 18), seeds=5):
    rows = []
    for year in seasons:
        season = m[m.year == year]
        rounds = sorted(season["round"].unique())
        final = season.groupby("TeamName")["weekend_points"].sum()
        vrai = CHAMPIONS.get(int(year), final.idxmax())
        avant = m[m.year == year - 1].groupby("TeamName")["weekend_points"].sum()
        for after in checkpoints:
            dists, points = [], []
            for s in range(seeds):
                d, pts = forecast_constructors(m, year, after, sigma, alpha, seed=s)
                dists.append(d); points.append(pts)
            tous = pd.concat(dists, axis=1).fillna(0.0)
            dist = tous.mean(axis=1).sort_values(ascending=False)
            pts = pd.concat(points, axis=1).fillna(0.0).mean(axis=1)
            done = season[season["round"].isin(rounds[:after])]
            if after == 0:
                naif = avant.idxmax() if len(avant) else dist.index[0]
                naif_pts = avant.reindex(final.index).fillna(0.0)
            else:
                acquis = done.groupby("TeamName")["weekend_points"].sum()
                naif = acquis.idxmax()
                naif_pts = (acquis * len(rounds) / after).reindex(final.index).fillna(0.0)
            rows.append({
                "year": int(year), "after_races": after, "predicted": dist.index[0],
                "probability": float(dist.iloc[0]), "naive": naif, "champion": vrai,
                "probability_of_champion": float(dist.get(vrai, 0.0)),
                "top1_agree_across_seeds": int(sum(d.index[0] == dist.index[0] for d in dists)),
                "points_mae": float((pts.reindex(final.index).fillna(0.0) - final).abs().mean()),
                "points_mae_naive": float((naif_pts - final).abs().mean()),
            })
    return pd.DataFrame(rows)


def metrics(cas):
    c = cas.copy()
    c["juste"] = c.predicted == c.champion
    c["naif_juste"] = c.naive == c.champion

    def bloc(x):
        return {"cas": int(len(x)),
                "modele_bon_nom": int(x.juste.sum()),
                "naif_bon_nom": int(x.naif_juste.sum()),
                "meme_nom_que_le_naif": int((x.predicted == x.naive).sum()),
                "brier_modele": float(((1 - x.probability_of_champion) ** 2).mean()),
                "brier_naif": float(((1 - x.naif_juste.astype(float)) ** 2).mean()),
                "mae_modele": float(x.points_mae.mean()),
                "mae_naif": float(x.points_mae_naive.mean())}

    return {**bloc(c),
            "par_moment": {int(k): bloc(v) for k, v in c.groupby("after_races")},
            "par_saison": {int(k): bloc(v) for k, v in c.groupby("year")}}


def main():
    df = M.load_results()
    M.check_champions(df)
    check_constructors(df)
    print("Totaux par ecurie : les champions officiels sont retrouves.")
    m = M.build_features(df)

    cas = backtest(m, M.SIGMA, M.ALPHA)
    r = metrics(cas)

    print("\n=== Les 20 previsions de titre constructeurs ===")
    aff = cas.copy()
    aff["juste"] = np.where(aff.predicted == aff.champion, "oui", "non")
    print(aff[["year", "after_races", "predicted", "probability", "naive",
               "champion", "juste"]].to_string(index=False,
               formatters={"probability": "{:.3f}".format}))

    print("\n=== Resume ===")
    print(f"  bon nom      modele {r['modele_bon_nom']}/{r['cas']}   "
          f"naif {r['naif_bon_nom']}/{r['cas']}")
    print(f"  meme nom que le naif : {r['meme_nom_que_le_naif']}/{r['cas']}")
    print(f"  Brier        modele {r['brier_modele']:.4f}   naif {r['brier_naif']:.4f}")
    print(f"  erreur points modele {r['mae_modele']:.1f}   naif {r['mae_naif']:.1f}")

    print("\n=== Par moment de prevision ===")
    for k, v in r["par_moment"].items():
        print(f"  apres {k:2d} courses : modele {v['modele_bon_nom']}/{v['cas']}  "
              f"naif {v['naif_bon_nom']}/{v['cas']}  Brier {v['brier_modele']:.3f} "
              f"contre {v['brier_naif']:.3f}  erreur {v['mae_modele']:.1f} "
              f"contre {v['mae_naif']:.1f}")

    M.OUT.mkdir(parents=True, exist_ok=True)
    cas.to_csv(M.OUT / "constructeurs_forecast.csv", index=False)
    (M.OUT / "constructeurs.json").write_text(json.dumps(
        {"resume": r, "sigma": M.SIGMA, "alpha": M.ALPHA,
         "champions_officiels": {str(k): v for k, v in CHAMPIONS.items()}},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEcrit : {(M.OUT / 'constructeurs.json').resolve()}")


if __name__ == "__main__":
    sys.exit(main())
