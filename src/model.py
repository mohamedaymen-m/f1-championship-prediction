"""Formule 1 : probabilites de podium apres qualifications, et prevision du champion.

Usage : python src/model.py [dossier_data] [dossier_sorties]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier

# Les chemins par defaut sont calcules depuis ce fichier, pas depuis le
# dossier courant : le script marche donc quel que soit l'endroit d'ou on le lance.
RACINE = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RACINE / "figures"

FEATURES = ["elo_driver_rk", "elo_team_rk", "n_races_driver", "GridPosition",
            "gap_to_pole_pct", "points_norm_rk", "dnf_rate", "pos_gained_avg",
            "era_flag", "race_number", "overtaking"]
# Ces variables ne sont connues qu'apres les qualifications
QUALI_FEATURES = ["GridPosition", "gap_to_pole_pct"]
# Variables propres au circuit du week-end. Elles sont connues des mois a l'avance,
# donc parfaitement legitimes pour predire UNE course. Mais forecast_state fige
# l'etat d'une seule course et l'applique a toutes les suivantes : y laisser une
# variable de circuit reviendrait a appliquer la difficulte de doubler de Monaco
# aux vingt courses restantes. Elles sont donc retirees de la prevision de titre,
# pour la meme raison que les qualifications, et pas pour arranger un chiffre.
CIRCUIT_FEATURES = ["overtaking"]
SAISON_FEATURES = QUALI_FEATURES + CIRCUIT_FEATURES

# Variables absolues converties en rang dans la course (voir build_features).
A_RANGER = ["elo_driver", "elo_team", "points_norm"]
RANGS = [c + "_rk" for c in A_RANGER]


def features_titre(features=None):
    """Variables utilisables par la prevision de titre.

    Deux retraits, pour deux raisons mesurees :
    - QUALI_FEATURES et CIRCUIT_FEATURES, que forecast_state ne peut pas porter
      (il fige l'etat d'une seule course et l'applique aux suivantes) ;
    - les RANGS, remplaces par leurs valeurs absolues. Mesure sur 2021-2024 :
      avec les rangs seuls le titre tombe a 12/16 et le Brier a 0,2725, contre
      13/16 et 0,2449 avec les valeurs absolues.
      Deux causes, la seconde verifiee par un test : (a) l'etat fige melange des
      lignes venues de courses differentes, donc des rangs calcules sur des
      plateaux differents, qui ne sont pas comparables entre eux, alors que des
      ELO le sont ; (b) un rang porte l'ORDRE et jette l'ECART, or la simulation a
      besoin de l'ecart pour distinguer une saison ecrasee d'une saison disputee.
      Prediction de (b), verifiee : garder les valeurs absolues EN PLUS des rangs
      recupere le bon nom (13/16) et la moitie du Brier (0,2573).

    L'ORDRE des colonnes est conserve. Avec colsample_bytree < 1, XGBoost tire ses
    colonnes au hasard : changer leur ordre change le modele, meme a graine egale.
    Mesure : reconstruire la liste dans un autre ordre faisait passer le Brier du
    titre de 0,2959 a 0,3034 sans qu'aucune variable ait change.
    """
    f = features or FEATURES
    out = []
    for c in f:
        if c in SAISON_FEATURES:
            continue
        c = c[:-3] if c in RANGS else c   # elo_driver_rk -> elo_driver
        if c not in out:
            out.append(c)
    return out

POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
ELO_INIT, K_MIN, K_MAX, N_THRESHOLD, WINDOW = 1500, 16, 48, 50, 5
SEASONS = [2021, 2022, 2023, 2024, 2025]

# Une ecurie qui change de nom reste la meme ecurie
LINEAGE = {"Toro Rosso": "Racing Bulls", "AlphaTauri": "Racing Bulls", "RB": "Racing Bulls",
           "Renault": "Alpine",
           "Force India": "Aston Martin", "Racing Point": "Aston Martin",
           "Sauber": "Sauber", "Alfa Romeo Racing": "Sauber", "Alfa Romeo": "Sauber",
           "Kick Sauber": "Sauber", "Audi": "Sauber",
           # La source nomme Red Bull "Red Bull Racing" jusqu'au 13e GP 2020 puis
           # "Red Bull" : sans cette ligne l'ecurie repart d'un ELO neuf en 2020.
           "Red Bull": "Red Bull Racing"}
# Meme circuit, deux noms selon l'annee de collecte : sans cette ligne l'historique
# par circuit de Singapour est coupe en deux (2018-2019 d'un cote, 2022-2025 de l'autre).
CIRCUITS = {"Monte Carlo": "Monaco", "Miami Gardens": "Miami", "Yas Island": "Yas Marina",
            "Marina Bay": "Singapore"}
# Statuts qui ne comptent pas comme un abandon
NOT_A_RETIREMENT = ["Finished", "Lapped", "Disqualified", "Did not start", "Withdrew", "Illness"]

# Champions officiels : verite terrain, pour ne pas dependre d'un total recalcule (3.3)
CHAMPIONS = {2018: "HAM", 2019: "HAM", 2020: "HAM", 2021: "VER", 2022: "VER",
             2023: "VER", 2024: "VER", 2025: "NOR", 2026: "ANT"}


# Saisons terminees : les seules ou le total doit retrouver le champion officiel.
# Une saison en cours donnerait evidemment un autre nom en tete.
FINISHED = {2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026}


def check_champions(df, seasons=FINISHED):
    """Verifie que les points recalcules retrouvent le champion officiel.

    Ne porte que sur les saisons terminees et completes : une saison partielle
    (collecte en cours, prevision en direct) est ignoree au lieu de faire echouer.
    """
    ecarts = []
    for year, season in df.groupby("year"):
        officiel = CHAMPIONS.get(int(year))
        complete = season["round"].nunique() >= 15
        if officiel is None or int(year) not in seasons or not complete:
            continue
        calcule = season.groupby("Abbreviation")["weekend_points"].sum().idxmax()
        if calcule != officiel:
            ecarts.append(f"{int(year)} : calcule {calcule}, officiel {officiel}")
    if ecarts:
        raise AssertionError("Total de points incoherent avec le classement officiel : "
                             + " ; ".join(ecarts))
    return True


def race_max(year):
    """Points maximum pour un pilote sur un Grand Prix, hors sprint.

    Le point du meilleur tour existe de 2019 a 2024 : pas en 2018, supprime en 2025.
    """
    return 26 if 2019 <= year <= 2024 else 25


def load_results():
    names = ["2018_2020", "2021", "2022", "2023", "2024", "2025"]
    df = pd.concat([pd.read_csv(DATA / f"f1_{n}.csv") for n in names], ignore_index=True)
    # Saison 2020 recollectee en entier (voir collecte.py)
    full_2020 = DATA / "f1_2020.csv"
    if full_2020.exists():
        new = pd.read_csv(full_2020)
        if new["round"].nunique() > df.loc[df.year == 2020, "round"].nunique():
            df = pd.concat([df[df.year != 2020], new], ignore_index=True)
    df = df.drop(columns=["Q1", "Q2", "Q3", "Time"], errors="ignore")
    df = df[df["Position"].notna()].copy()  # forfaits sans classement
    df["GridPosition"] = df["GridPosition"].replace(0, 20).fillna(20)  # depart des stands
    df["TeamName"] = df["TeamName"].replace(LINEAGE)
    df["circuit"] = df["circuit"].replace(CIRCUITS)
    # Depuis 2023 la source ne donne plus la cause : on compte tous les abandons
    status = df["Status"].astype(str)
    df["retired"] = (~status.isin(NOT_A_RETIREMENT) & ~status.str.startswith("+")).astype(int)

    df["sprint_points"], df["sprint_max"] = 0.0, 0.0
    sprints = DATA / "f1_sprints.csv"
    if sprints.exists():
        s = pd.read_csv(sprints)[["year", "round", "Abbreviation", "Points"]]
        s = s.rename(columns={"Points": "sp"})
        df = df.merge(s, on=["year", "round", "Abbreviation"], how="left")
        weekends = set(zip(s["year"], s["round"]))
        has = [(y, r) in weekends for y, r in zip(df.year, df["round"])]
        df["sprint_points"] = df.pop("sp").fillna(0)
        df["sprint_max"] = np.where(has, np.where(df.year == 2021, 3, 8), 0)
    df["weekend_points"] = df["Points"] + df["sprint_points"]
    return df.sort_values(["year", "round", "Position"]).reset_index(drop=True)


# Annees de remise a zero du reglement technique. 2022 : effet de sol.
# 2026 : nouveau groupe propulseur. 2014 sert d'origine pour 2018-2021.
RESETS = (2014, 2022, 2026)


def years_since_reset(year):
    return year - max(r for r in RESETS if r <= year)


def k_factor(n, kmin=K_MIN):
    return kmin if n >= N_THRESHOLD else K_MAX - (K_MAX - kmin) * n / N_THRESHOLD


def update_elo(elo, count, race, key, kmin=K_MIN):
    """Duels deux a deux entre tous les classes de la course.

    Une ecurie a deux voitures : ses duels sont moyennes, et les duels entre
    coequipiers sont ignores.
    """
    names, pos = race[key].tolist(), race["Position"].tolist()
    cars = {n: names.count(n) for n in names}
    delta = {n: 0.0 for n in cars}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a == b:
                continue
            score = 1.0 if pos[i] < pos[j] else 0.0
            expected = 1 / (1 + 10 ** ((elo.get(b, ELO_INIT) - elo.get(a, ELO_INIT)) / 400))
            delta[a] += k_factor(count.get(a, 0), kmin) * (score - expected) / cars[a]
            delta[b] += k_factor(count.get(b, 0), kmin) * (expected - score) / cars[b]
    for n in cars:
        elo[n] = elo.get(n, ELO_INIT) + delta[n]
        count[n] = count.get(n, 0) + 1


def update_elo_teammate(elo, count, race):
    """ELO "pilote pur" : seuls les duels entre coequipiers comptent (meme voiture)."""
    for _, team in race.groupby("TeamName"):
        if len(team) == 2:
            a, b = team.sort_values("Position")["Abbreviation"]
            expected = 1 / (1 + 10 ** ((elo.get(b, ELO_INIT) - elo.get(a, ELO_INIT)) / 400))
            ka, kb = k_factor(count.get(a, 0)), k_factor(count.get(b, 0))
            elo[a] = elo.get(a, ELO_INIT) + ka * (1 - expected)
            elo[b] = elo.get(b, ELO_INIT) - kb * (1 - expected)
        for d in team["Abbreviation"]:
            count[d] = count.get(d, 0) + 1


# Options testables une par une (voir experiences.py). Les valeurs par defaut
# reproduisent exactement le comportement d'origine.
DEFAUTS = {
    "team_kmin": K_MIN,    # plancher du K de l'ELO ecurie (16 = fige des 2020)
    "rookie_elo": ELO_INIT,  # ELO de depart d'un debutant (1500 = la moyenne)
    "shrink_reset": 0.0,   # retour de l'ELO ecurie vers 1500 en annee de reset
    "team_pace": False,    # ajoute team_pace_quali
    "late_form": False,    # ajoute team_late_form
    "reset_years": False,  # ajoute annees_depuis_reset
    "dnf_window": WINDOW,  # longueur de la memoire des abandons
    "dnf_halflife": None,  # si donne : memoire a decroissance exponentielle
    "hierarchy": False,    # ajoute team_hierarchy (part des points dans l'ecurie)
}


def build_features(df, opts=None):
    """Toutes les variables sont connues avant le depart (qualifications comprises)."""
    o = {**DEFAUTS, **(opts or {})}
    # Un debutant demarre sous la moyenne, mais seulement s'il arrive APRES la
    # premiere saison des donnees : sinon tout le plateau 2018 serait decale, et
    # un decalage uniforme ne change rien a un arbre de decision.
    premiere_saison = int(df["year"].min())
    elo_d, n_d, elo_t, n_t, elo_m, n_m, rows = {}, {}, {}, {}, {}, {}, []
    team_log, team_pts, driver_circuit, circuit_moves = {}, {}, {}, {}
    season, max_so_far, pts_d, pts_t = None, 0, {}, {}
    for (year, rnd), race in df.groupby(["year", "round"]):
        race = race.sort_values("Position")
        if year != season:
            # Annee de remise a zero du reglement : l'ELO ecurie decrit la voiture
            # de l'an dernier, qui n'existe plus. On le ramene vers la moyenne.
            if o["shrink_reset"] and season is not None and year in RESETS:
                for t in elo_t:
                    elo_t[t] = ELO_INIT + (1 - o["shrink_reset"]) * (elo_t[t] - ELO_INIT)
            season, max_so_far, pts_d, pts_t = year, 0, {}, {}
        circuit = race["circuit"].iloc[0]
        depart_pilote = ELO_INIT if year == premiere_saison else o["rookie_elo"]
        moves = circuit_moves.get(circuit, [])
        for _, r in race.iterrows():
            d, t = r["Abbreviation"], r["TeamName"]
            past = driver_circuit.get((d, circuit), [])
            log = team_log.get(t, [])[-2 * WINDOW:]
            rows.append({
                "year": year, "round": rnd, "Abbreviation": d,
                "elo_driver": elo_d.get(d, depart_pilote), "elo_team": elo_t.get(t, ELO_INIT),
                "elo_teammate": elo_m.get(d, ELO_INIT), "n_races_driver": n_d.get(d, 0),
                # part des points possibles depuis le debut de la saison
                "points_norm": pts_d.get(d, 0) / max_so_far if max_so_far else 0.0,
                "team_points_norm": pts_t.get(t, 0) / max_so_far if max_so_far else 0.0,
                "team_dnf_rate": np.mean(log) if log else np.nan,
                "circuit_avg_pos": np.mean(past) if past else np.nan,
                "overtaking": np.mean(moves) if moves else np.nan,
            })
        for d in race["Abbreviation"]:
            elo_d.setdefault(d, depart_pilote)
        update_elo(elo_d, n_d, race, "Abbreviation")
        update_elo(elo_t, n_t, race, "TeamName", kmin=o["team_kmin"])
        update_elo_teammate(elo_m, n_m, race)
        for _, r in race.iterrows():
            d, t = r["Abbreviation"], r["TeamName"]
            pts_d[d] = pts_d.get(d, 0) + r["weekend_points"]
            pts_t[t] = pts_t.get(t, 0) + r["weekend_points"]
            team_log.setdefault(t, []).append(r["retired"])
            driver_circuit.setdefault((d, circuit), []).append(r["Position"])
            if not r["retired"]:
                circuit_moves.setdefault(circuit, []).append(abs(r["GridPosition"] - r["Position"]))
        max_so_far += race_max(year) + race["sprint_max"].max()

    m = df.merge(pd.DataFrame(rows), on=["year", "round", "Abbreviation"], how="left")
    m = m.sort_values(["Abbreviation", "year", "round"]).reset_index(drop=True)
    past = lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean()
    # Memoire des abandons. Par defaut : moyenne plate sur les 5 dernieres courses,
    # qui oublie d'un coup la 6e. Avec dnf_halflife : decroissance exponentielle,
    # qui oublie progressivement (une mauvaise serie s'efface au lieu de disparaitre).
    if o["dnf_halflife"]:
        m["dnf_rate"] = m.groupby("Abbreviation")["retired"].transform(
            lambda x: x.shift(1).ewm(halflife=o["dnf_halflife"], min_periods=1).mean())
    else:
        m["dnf_rate"] = m.groupby("Abbreviation")["retired"].transform(
            lambda x: x.shift(1).rolling(o["dnf_window"], min_periods=1).mean())
    m["pos_gained"] = m["GridPosition"] - m["Position"]
    m["pos_gained_avg"] = m.groupby("Abbreviation")["pos_gained"].transform(past)
    m["podium_rate"] = m.assign(p=(m.Position <= 3).astype(int)).groupby("Abbreviation")["p"].transform(
        lambda x: x.shift(1).rolling(2 * WINDOW, min_periods=1).mean())
    m["era_flag"] = (m["year"] >= 2022).astype(int)
    m["race_number"] = m["round"]
    if o["reset_years"]:
        m["annees_depuis_reset"] = m["year"].map(years_since_reset)
    if o["hierarchy"]:
        # Hierarchie dans l'ecurie : part des points de l'ecurie que ce pilote a
        # prise, moyennee sur ses 10 dernieres courses. 0,5 = les deux a egalite,
        # au-dessus = premier pilote. C'est la seule facon de mesurer une consigne
        # d'ecurie sans donnees de consigne : par sa trace dans les resultats.
        # Le shift(1) garantit qu'on n'utilise que des courses deja disputees.
        ecurie = m.groupby(["year", "round", "TeamName"])["weekend_points"].transform("sum")
        part = np.where(ecurie > 0, m["weekend_points"] / ecurie.replace(0, np.nan), 0.5)
        m["part_ecurie"] = part
        m["team_hierarchy"] = m.groupby("Abbreviation")["part_ecurie"].transform(
            lambda x: x.shift(1).rolling(2 * WINDOW, min_periods=1).mean())
    if o["late_form"]:
        # Forme de fin de saison precedente : part des points de l'ecurie sur les
        # 5 dernieres courses de l'an dernier. Connue avant le depart, zero fuite.
        forme = {}
        for year in sorted(df["year"].unique()):
            prev = df[df.year == year - 1]
            if prev.empty:
                continue
            fin = prev[prev["round"].isin(sorted(prev["round"].unique())[-WINDOW:])]
            total = fin.groupby("TeamName")["weekend_points"].sum()
            if total.sum():
                forme[year] = total / total.sum()
        m["team_late_form"] = [forme.get(y, {}).get(t, np.nan)
                               for y, t in zip(m["year"], m["TeamName"])]

    q = pd.read_csv(DATA / "f1_qualifying_2018_2025.csv")
    q.loc[q["gap_to_pole_pct"] > 10, "gap_to_pole_pct"] = np.nan  # temps aberrants
    m = m.merge(q[["year", "round", "Abbreviation", "gap_to_pole_pct"]],
                on=["year", "round", "Abbreviation"], how="left")
    if o["team_pace"]:
        # Rythme de la voiture : meilleur ecart a la pole des deux pilotes, moyenne
        # sur les 5 dernieres courses. Le shift(1) garantit qu'on n'utilise que des
        # qualifications deja disputees. A la difference de gap_to_pole_pct, elle est
        # connue AVANT le week-end, donc utilisable par la prevision de titre.
        tp = (m.groupby(["TeamName", "year", "round"])["gap_to_pole_pct"]
                .min().reset_index().sort_values(["TeamName", "year", "round"]))
        tp["team_pace_quali"] = tp.groupby("TeamName")["gap_to_pole_pct"].transform(
            lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean())
        m = m.merge(tp[["TeamName", "year", "round", "team_pace_quali"]],
                    on=["TeamName", "year", "round"], how="left")
    # Variables relatives : rang du pilote parmi les engages de SA course.
    # La variable la plus forte du modele, GridPosition, est deja un rang dans la
    # course. elo_driver, elo_team et points_norm sont au contraire des valeurs
    # absolues, dont l'echelle derive d'une saison a l'autre : un ELO de 1700 ne
    # veut pas dire la meme chose en 2018 et en 2025, et le nombre de points
    # distribues change avec le calendrier. Les classer parmi les voitures
    # reellement engagees ce week-end supprime cette derive.
    # Aucune fuite : on ne classe que des valeurs deja connues avant le depart.
    for c in A_RANGER:
        m[c + "_rk"] = m.groupby(["year", "round"])[c].rank(pct=True)
    m["podium"] = (m["Position"] <= 3).astype(int)
    return m


PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
              colsample_bytree=0.8, reg_lambda=2.0, reg_alpha=0.5, eval_metric="logloss")


def train(m, year, features=None, seed=42, weight_recent=1.0, refit=False):
    """Entraine sur les saisons avant year-1, arret precoce sur year-1.

    Avec refit, on reentraine ensuite sur entrainement + validation avec le nombre
    d'arbres retenu. Teste (3.5) : sur 2021-2024 cela DEGRADE tout (AUC 0,9334 ->
    0,9313 ; precision moyenne 0,6575 -> 0,6524 ; 178,2 -> 175,0 podiums), donc
    desactive par defaut. Garder year-1 comme alarme d'arret vaut mieux que de
    l'ajouter aux exemples. Aucune donnee de la saison testee n'est utilisee.
    """
    features = features or FEATURES
    tr, va = m[m.year < year - 1], m[m.year == year - 1]
    fill = tr[features].median()
    model = XGBClassifier(**PARAMS, random_state=seed, early_stopping_rounds=20)
    model.fit(tr[features].fillna(fill), tr["podium"],
              sample_weight=weight_recent ** (tr.year - tr.year.max()),
              eval_set=[(va[features].fillna(fill), va["podium"])], verbose=False)
    if not refit:
        return model, fill
    both = m[m.year < year]
    fill = both[features].median()
    arbres = max(int(model.best_iteration) + 1, 1)
    final = XGBClassifier(**{**PARAMS, "n_estimators": arbres}, random_state=seed)
    final.fit(both[features].fillna(fill), both["podium"],
              sample_weight=weight_recent ** (both.year - both.year.max()), verbose=False)
    return final, fill


def predict(model, fill, rows):
    features = list(fill.index)
    return model.predict_proba(rows[features].fillna(fill))[:, 1]


def podium_metrics(season, score, proba=True):
    s = season.assign(score=score)
    hits = sum(r.nlargest(3, "score")["podium"].sum() for _, r in s.groupby("round"))
    out = {"auc": roc_auc_score(s.podium, s.score),
           "average_precision": average_precision_score(s.podium, s.score),
           "podiums_found": int(hits), "podiums_total": int(s.podium.sum())}
    if proba:
        out["log_loss"] = log_loss(s.podium, s.score)
        out["brier"] = brier_score_loss(s.podium, s.score)
        out["probabilities_per_race"] = float(s.groupby("round")["score"].sum().mean())
    return out


def walk_forward(m, features=None, seasons=SEASONS, seeds=5, weight_recent=1.0):
    """Pour chaque saison : apprendre sur le passe, mesurer sur la saison.

    Renvoie aussi le score moyen entre graines, pour que toutes les mesures
    publiees viennent du meme chiffre (3.11), et la dispersion entre graines,
    a comparer a l'ecart contre la grille (3.13 d).
    """
    out, scores = {}, {}
    for year in seasons:
        season = m[m.year == year]
        preds = [predict(*train(m, year, features, s, weight_recent), season)
                 for s in range(seeds)]
        moyen = np.mean(preds, axis=0)
        # Chiffre de tete : les metriques du score moyen entre graines. C'est sur
        # ce meme score qu'est calcule l'intervalle de confiance, donc l'ecart
        # publie et l'intervalle parlent bien de la meme quantite (3.11).
        out[year] = podium_metrics(season, moyen)
        aucs = [roc_auc_score(season.podium, p) for p in preds]
        out[year]["auc_mean_of_seeds"] = float(np.mean(aucs))
        out[year]["auc_sd_across_seeds"] = float(np.std(aucs))
        out[year]["seeds"] = seeds
        out[year]["grid_auc"] = roc_auc_score(season.podium, -season.GridPosition)
        out[year]["grid_average_precision"] = average_precision_score(season.podium, -season.GridPosition)
        scores[year] = moyen
    return out, scores


def bootstrap_vs_grid(rows, score, n=5000, seed=0):
    """Intervalle a 95 % de l'ecart d'AUC modele - grille, en re-tirant les courses.

    `rows` peut couvrir plusieurs saisons : le re-tirage se fait alors sur
    l'ensemble des courses, ce qui resserre nettement l'intervalle (24 courses
    pour une saison seule, 114 pour cinq).
    """
    s = rows.assign(score=score)
    races = [g for _, g in s.groupby(["year", "round"])]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        b = pd.concat([races[i] for i in rng.integers(0, len(races), len(races))])
        diffs.append(roc_auc_score(b.podium, b.score) - roc_auc_score(b.podium, -b.GridPosition))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"races": len(races), "gap_mean": float(np.mean(diffs)),
            "interval": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0)}


def forecast_state(m, year, after, seed=42, participation=True, features=None):
    """Etat fige des pilotes a la date de la prevision : force, abandons, presence.

    La partie couteuse (entrainement) est separee de la simulation pour pouvoir
    balayer (alpha, sigma) sans reentrainer.
    """
    features = features_titre(features)
    model, fill = train(m, year, features, seed)
    season = m[m.year == year]
    rounds = sorted(season["round"].unique())
    done = season[season["round"].isin(rounds[:after])]
    nxt = rounds[after]

    # Union des engages de la prochaine course et de ceux deja vus cette saison :
    # un titulaire absent ce week-end-la ne doit pas disparaitre du titre (3.12).
    entrants = season[season["round"] == nxt]
    recent = done.sort_values("round", ascending=False)
    state = pd.concat([entrants, recent]).drop_duplicates("Abbreviation", keep="first")
    state = state.reset_index(drop=True)

    proba = np.clip(predict(model, fill, state), 1e-4, 1 - 1e-4)
    strength = np.log(proba / (1 - proba))
    dnf = state["dnf_rate"].fillna(0.12).to_numpy()
    dnf = (dnf * WINDOW + 0.12 * WINDOW) / (2 * WINDOW)  # ramene vers la moyenne
    drivers = state["Abbreviation"].to_numpy()

    # Taux de participation aux courses restantes, estime sur les presences recentes
    # plus la presence a la prochaine course. Un remplacant d'un seul week-end n'est
    # donc pas traite comme un titulaire.
    # En dessous de WINDOW courses disputees le denominateur est trop petit : une
    # seule absence donnerait 50 %. Mesure : SAI, absent une course en 2024, serait
    # credite de 0,50 avant le rond 2. On neutralise plutot que d'inventer.
    if participation and after >= WINDOW:
        w = WINDOW
        last = season[season["round"].isin(rounds[after - w:after])]
        starts = last.groupby("Abbreviation")["round"].nunique().reindex(drivers).fillna(0)
        engage = np.isin(drivers, entrants["Abbreviation"].to_numpy()).astype(float)
        part = np.clip((starts.to_numpy() + engage) / (w + 1), 0.0, 1.0)
    else:
        part = np.ones(len(drivers))

    # Sprints restants : la simulation doit distribuer les memes points que la
    # realite, sinon le reglage de alpha compense un trou au lieu de mesurer (3.13).
    reste = season[season["round"].isin(rounds[after:])]
    bareme = reste.groupby("round")["sprint_max"].max().reindex(rounds[after:]).fillna(0)
    sprints = []
    for maxi in bareme:
        table = np.zeros(len(drivers))
        if maxi >= 8:
            table[:min(8, len(drivers))] = [8, 7, 6, 5, 4, 3, 2, 1][:min(8, len(drivers))]
        elif maxi >= 3:
            table[:min(3, len(drivers))] = [3, 2, 1][:min(3, len(drivers))]
        sprints.append(table if maxi > 0 else None)

    earned = done.groupby("Abbreviation")["weekend_points"].sum()
    # Points deja acquis par ecurie. Lus directement sur les courses disputees :
    # les 14 points de Lawson chez Red Bull en 2026 doivent rester a Red Bull, pas
    # suivre le pilote chez Racing Bulls. Resommer les pilotes actuels se tromperait.
    team_start = done.groupby("TeamName")["weekend_points"].sum()
    teams = state["TeamName"].to_numpy()
    return {"drivers": drivers, "teams": teams, "strength": strength, "dnf": dnf,
            "part": part, "start": earned.reindex(drivers).fillna(0).to_numpy(float),
            "team_start": team_start.reindex(sorted(set(teams))).fillna(0.0),
            "remaining": len(rounds) - after, "races": len(rounds), "year": year,
            "sprints": sprints}


def simulate_points(state, sigma, alpha=1.0, n_sim=5000, seed=42):
    """Points de chaque pilote dans chaque simulation. Renvoie (tableau, generateur).

    Le generateur est rendu encore vivant, pour que l'appelant departage les ex aequo
    dans la meme suite de tirages qu'avant l'extraction de cette fonction : sortir la
    simulation de simulate_title ne devait rien changer aux chiffres publies, et ne
    change rien (verifie).
    """
    drivers = state["drivers"]
    n = len(drivers)
    rng = np.random.default_rng(seed)
    total = np.tile(state["start"], (n_sim, 1))
    form = alpha * state["strength"] + rng.normal(0, sigma, (n_sim, n))
    table = np.zeros(n)
    k = min(10, n)
    table[:k] = [POINTS[i] for i in range(1, k + 1)]
    def une_course(bareme):
        score = form + rng.gumbel(0, 1, form.shape)
        absent = rng.random(form.shape) >= state["part"]
        out = absent | (rng.random(form.shape) < state["dnf"])
        score[out] = -np.inf
        rank = np.argsort(np.argsort(-score, axis=1), axis=1)
        return bareme[rank] * ~out

    sprints = state.get("sprints") or [None] * state["remaining"]
    for i in range(state["remaining"]):
        total += une_course(table)
        if sprints[i] is not None:  # sprint du meme week-end, tirage separe
            total += une_course(sprints[i])
    return total, rng


def simulate_title(state, sigma, alpha=1.0, n_sim=5000, seed=42):
    """Simule les courses restantes. Renvoie (probabilites de titre, points attendus)."""
    drivers = state["drivers"]
    total, rng = simulate_points(state, sigma, alpha, n_sim, seed)
    # Ex aequo departages au hasard, et non par l'ordre d'arrivee d'une course a venir
    winner = (total + rng.random(total.shape) * 1e-6).argmax(axis=1)
    wins = np.bincount(winner, minlength=len(drivers)) / n_sim
    return (pd.Series(wins, index=drivers).sort_values(ascending=False),
            pd.Series(total.mean(axis=0), index=drivers))


def forecast_champion(m, year, after, sigma, alpha=1.0, n_sim=5000, seed=42):
    """Probabilite de titre en ne connaissant que les `after` premieres courses."""
    return simulate_title(forecast_state(m, year, after, seed), sigma, alpha, n_sim, seed)[0]


def champion_backtest(m, sigma, alpha=1.0, seasons=SEASONS, checkpoints=(0, 6, 12, 18),
                      seeds=5):
    """Compare la prevision a la reponse naive : le leader du moment.

    Les graines sont moyennees (distribution puis points), et la dispersion de la
    probabilite du favori entre graines est reportee (3.11).
    """
    rows = []
    for year in seasons:
        season = m[m.year == year]
        rounds = sorted(season["round"].unique())
        final = season.groupby("Abbreviation")["weekend_points"].sum()
        real = CHAMPIONS.get(int(year), final.idxmax())
        avant = m[m.year == year - 1].groupby("Abbreviation")["weekend_points"].sum()
        for after in checkpoints:
            dists, points = [], []
            for s in range(seeds):
                st = forecast_state(m, year, after, seed=s)
                d, pts = simulate_title(st, sigma, alpha, seed=s)
                dists.append(d)
                points.append(pts)
            tous = pd.concat(dists, axis=1).fillna(0.0)
            dist = tous.mean(axis=1).sort_values(ascending=False)
            pts = pd.concat(points, axis=1).fillna(0.0).mean(axis=1)
            done = season[season["round"].isin(rounds[:after])]
            if after == 0:  # avant la saison : le champion sortant, a son rythme de l'an dernier
                naive = avant.idxmax() if len(avant) else dist.index[0]
                naive_pts = avant.reindex(final.index).fillna(0.0)
            else:
                earned = done.groupby("Abbreviation")["weekend_points"].sum()
                naive = earned.idxmax()
                naive_pts = (earned * len(rounds) / after).reindex(final.index).fillna(0.0)
            rows.append({
                "year": int(year), "after_races": after, "predicted": dist.index[0],
                "probability": float(dist.iloc[0]), "naive": naive, "champion": real,
                "probability_of_champion": float(dist.get(real, 0.0)),
                "probability_spread": float(tous.loc[dist.index[0]].std()),
                "top1_agree_across_seeds": int(sum(d.index[0] == dist.index[0] for d in dists)),
                "points_mae": float((pts.reindex(final.index).fillna(0.0) - final).abs().mean()),
                "points_mae_naive": float((naive_pts - final).abs().mean()),
            })
    return pd.DataFrame(rows)


def title_metrics(cases):
    """Metriques de la prevision de titre, au total et par moment de prevision."""
    c = cases.copy()
    c["juste"] = c.predicted == c.champion
    c["naif_juste"] = c.naive == c.champion
    c["brier"] = (1 - c.probability_of_champion) ** 2
    c["brier_naif"] = (1 - c.naif_juste.astype(float)) ** 2

    def bloc(x):
        return {"cases": int(len(x)),
                "model_correct": int(x.juste.sum()),
                "current_leader_correct": int(x.naif_juste.sum()),
                "same_name_as_leader": int((x.predicted == x.naive).sum()),
                "brier_model": float(x.brier.mean()),
                "brier_naive": float(x.brier_naif.mean()),
                "points_mae_model": float(x.points_mae.mean()),
                "points_mae_naive": float(x.points_mae_naive.mean())}

    out = bloc(c)
    out["probability_spread_max"] = float(c.probability_spread.max())
    out["by_checkpoint"] = {int(a): bloc(g) for a, g in c.groupby("after_races")}
    out["by_season"] = {int(y): bloc(g) for y, g in c.groupby("year")}
    return out


def fit_sigma_alpha(m, seasons=(2021, 2022, 2023, 2024), checkpoints=(0, 6, 12, 18),
                    alphas=(0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0), seeds=3,
                    sigmas=(0.1, 0.25, 0.5, 0.75, 1.0, 1.5), n_sim=2000):
    """Choisit (alpha, sigma) sur les seules saisons de reglage, jamais sur 2025+.

    alpha est le facteur d'echelle entre le logit de probabilite de podium et
    l'utilite de classement (3.2) ; sigma est l'incertitude sur la forme (3.1bis).
    Les deux etaient auparavant fixes en dur a 1,0 et 0,5 sans code de reglage.

    Critere principal : erreur absolue moyenne sur les points finaux de chaque
    pilote, soit environ 20 pilotes x 16 cas au lieu des 16 reponses « qui sera
    champion » (3.1quinquies). Le Brier sur le vrai champion est reporte a cote :
    les deux criteres ne vont pas dans le meme sens, et il faut le voir.
    """
    assert all(y < 2025 for y in seasons), "2025 et au-dela sont des saisons de test"
    etats, finaux, vrais = {}, {}, {}
    for year in seasons:
        finaux[year] = m[m.year == year].groupby("Abbreviation")["weekend_points"].sum()
        vrais[year] = CHAMPIONS.get(int(year), finaux[year].idxmax())
        for after in checkpoints:
            for s in range(seeds):
                etats[(year, after, s)] = forecast_state(m, year, after, seed=s)
    grille, best = [], None
    for a in alphas:
        for sg in sigmas:
            erreurs, briers = [], []
            for year in seasons:
                cible, vrai = finaux[year], vrais[year]
                for after in checkpoints:
                    runs = [simulate_title(etats[(year, after, s)], sg, a, n_sim, s)
                            for s in range(seeds)]
                    moy = pd.concat([r[1] for r in runs], axis=1).fillna(0.0).mean(axis=1)
                    dist = pd.concat([r[0] for r in runs], axis=1).fillna(0.0).mean(axis=1)
                    erreurs.append(float((moy.reindex(cible.index).fillna(0.0) - cible).abs().mean()))
                    briers.append((1 - float(dist.get(vrai, 0.0))) ** 2)
            mae, brier = float(np.mean(erreurs)), float(np.mean(briers))
            grille.append({"alpha": a, "sigma": sg, "points_mae": round(mae, 3),
                           "brier": round(brier, 4)})
            if best is None or mae < best[0]:
                best = (mae, a, sg, brier)
    return {"alpha": best[1], "sigma": best[2], "points_mae": round(best[0], 3),
            "brier": round(best[3], 4), "criterion": "points_mae",
            "grid": sorted(grille, key=lambda r: r["points_mae"])}


# Reglage de la simulation, choisi par fit_sigma_alpha sur 2021-2024 UNIQUEMENT.
# Critere annonce d'avance : erreur absolue moyenne sur les points finaux.
#
#   alpha = 2,0  sigma = 1,5  ->  MAE 27,88  (retenu : minimum du critere)
#   alpha = 1,5  sigma = 0,5  ->  MAE 27,92
#   alpha = 1,0  sigma = 0,5  ->  MAE 29,00   (alpha = 1 etait l'ancienne valeur implicite)
#   alpha = 0,75 sigma = 1,5  ->  MAE 35,08   (le pire de la grille)
#
# Trois mises en garde a ne pas cacher :
# 1. La surface est plate : les 8 meilleures combinaisons tiennent dans 0,18 point.
#    Le choix est donc faiblement determine ; c'est alpha qui compte, pas sigma.
# 2. Le second critere ne designe pas le meme point : le Brier sur le vrai champion
#    vaut 0,245 ici contre 0,205 a (1,5 ; 0,25). On publie le minimum du critere
#    annonce d'avance plutot que de choisir apres coup celui qui arrange.
# 3. Trois des quatre saisons de reglage sont des titres joues d'avance. Tout
#    critere y recompense l'assurance. C'est une limite du jeu de reglage, pas
#    un resultat.
SIGMA, ALPHA = 1.5, 2.0


def fastest_lap_stats(df):
    """Combien de points de meilleur tour la simulation ne distribue pas, et a qui.

    Le simulateur distribue le bareme POINTS et rien d'autre : il n'a aucune
    variable sur les pneus, les arrets ou la strategie de fin de course, donc
    aucun moyen de designer l'auteur du meilleur tour. Chaque saison simulee de
    2019 a 2024 distribue donc environ 19 points de moins que la realite.

    Un point de meilleur tour se reconnait a un point de plus que le bareme de la
    place obtenue. Les courses a demi-points (Spa 2021) ne declenchent pas la
    detection, ce qui est correct : aucun point de meilleur tour n'y a ete donne.

    On mesure aussi A QUI ils vont, parce que la reponse change la portee de la
    limite : s'ils etaient tires au hasard, les ignorer serait neutre. Ils vont en
    majorite a des pilotes du podium, donc les ignorer retire des points surtout
    aux pretendants au titre.
    """
    d = df.drop_duplicates(subset=["year", "round", "Abbreviation"], keep="last").copy()
    attendu = d["Position"].map(lambda p: POINTS.get(int(p), 0) if pd.notna(p) else 0)
    mt = d[(d["Points"] - attendu).round(2) == 1.0]
    par_saison = {int(y): int(len(g)) for y, g in mt.groupby("year")}
    avec = mt[mt.year.between(2019, 2024)]
    n = len(avec)
    return {"par_saison": par_saison,
            "saisons_concernees": [2019, 2024],
            "points_par_saison": round(n / 6, 1) if n else 0.0,
            "part_au_podium": round(float((avec.Position <= 3).mean()), 3) if n else 0.0,
            "pilotes_differents": int(avec.Abbreviation.nunique()),
            "part_des_deux_premiers": round(
                float(avec.Abbreviation.value_counts().head(2).sum() / n), 3) if n else 0.0}


def main():
    OUT.mkdir(exist_ok=True)
    df = load_results()
    check_champions(df)
    m = build_features(df)
    by_season, scores = walk_forward(m)
    season = m[m.year == 2025]
    champion = champion_backtest(m, SIGMA, ALPHA)
    champion.to_csv(OUT / "champion_forecast.csv", index=False)
    results = {
        "data": {"rows": len(m), "seasons": int(df["year"].nunique()),
                 "races_2020": int(df.loc[df.year == 2020, "round"].nunique()),
                 "sprints_included": bool(df["sprint_max"].max() > 0),
                 "official_standings_check": "ok"},
        "meilleur_tour_non_simule": fastest_lap_stats(df),
        # Un seul chiffre par quantite : test_2025 est la ligne 2025 de by_season,
        # et l'intervalle est calcule sur le meme score moyen entre graines (3.11).
        "test_2025": {"model": by_season[2025],
                      "grid_only": podium_metrics(season, -season.GridPosition, proba=False),
                      "auc_gap_95pct_interval": bootstrap_vs_grid(season, scores[2025])},
        # Sur une seule saison l'intervalle contient zero faute de courses ; groupe
        # sur les cinq saisons il l'exclut. Reserve : 2021-2024 ont servi au choix
        # des variables, ce groupage n'est donc pas entierement hors echantillon.
        "auc_gap_pooled": bootstrap_vs_grid(
            pd.concat([m[m.year == y] for y in SEASONS]),
            np.concatenate([scores[y] for y in SEASONS])),
        "by_season": by_season,
        "champion_forecast": {**title_metrics(champion), "sigma": SIGMA, "alpha": ALPHA},
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(champion.to_string(index=False))


if __name__ == "__main__":
    main()
