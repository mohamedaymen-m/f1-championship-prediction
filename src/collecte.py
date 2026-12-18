"""Collecte des donnees manquantes : saison 2020 complete et sprints.

Les ESSAIS LIBRES sont abandonnes depuis le 17/12/2026 : l'archive de chronometrage
de la F1 exige un abonnement F1 TV Access depuis octobre 2026, et la meteo passe par
la meme archive. Le code qui les telechargeait reste en place mais ne peut plus
aboutir. C'est une limite subie, documentee dans le README, pas un choix.

Usage : python src/collecte.py

Le script peut etre arrete puis relance : il reprend ou il s'etait arrete.
Quand la limite de requetes est atteinte, il attend une heure et continue seul.
"""
import os
import time
from pathlib import Path

import fastf1
import pandas as pd
from fastf1.exceptions import RateLimitExceededError

ROOT = Path(__file__).resolve().parent.parent
OUT, CACHE = ROOT / "data", ROOT / "f1_cache"
WAIT = 61 * 60
RESULT_COLUMNS = ["year", "round", "gp_name", "circuit", "country", "DriverNumber",
                  "Abbreviation", "FullName", "TeamName", "GridPosition", "Position",
                  "Points", "Status"]


def patient(action):
    """Execute une action ; si la limite de requetes est atteinte, attend puis reessaie."""
    while True:
        try:
            return action()
        except RateLimitExceededError:
            print(f"  Limite de requetes atteinte ({time.strftime('%H:%M')}). "
                  f"Reprise dans 61 minutes, laisse la fenetre ouverte.", flush=True)
            time.sleep(WAIT)


def schedule(year):
    events = patient(lambda: fastf1.get_event_schedule(year, include_testing=False))
    if len(events) == 0:
        raise RuntimeError(f"calendrier {year} vide")
    return events


def session_names(event):
    return [str(event.get(f"Session{i}", "")) for i in range(1, 6)]


def load(year, rnd, name, laps, weather=False):
    def action():
        session = fastf1.get_session(year, rnd, name)
        session.load(laps=laps, telemetry=False, weather=weather, messages=False)
        return session
    return patient(action)


def results_of(year, event, name):
    """Classement d'une course ou d'un sprint, verifie avant d'etre garde."""
    table = load(year, event["RoundNumber"], name, laps=False).results.copy()
    # FastF1 n'arrete pas le script quand le telechargement echoue : on verifie
    if len(table) < 18 or table["Position"].isna().mean() > 0.2 or table["Points"].sum() <= 0:
        raise RuntimeError("classement vide ou incomplet")
    table["year"], table["round"] = year, event["RoundNumber"]
    table["gp_name"] = event["EventName"]
    table["circuit"], table["country"] = event.get("Location", ""), event.get("Country", "")
    return table[RESULT_COLUMNS]


def practice_of(year, event, name):
    """Meilleur tour et rythme en serie longue (5 tours propres ou plus) par pilote."""
    session = load(year, event["RoundNumber"], name, laps=True, weather=True)
    laps = session.laps
    if len(laps) == 0:
        raise RuntimeError("aucun tour")
    clean = laps[(laps["IsAccurate"] == True) & (laps["TrackStatus"] == "1")].copy()  # noqa: E712
    clean["seconds"] = clean["LapTime"].dt.total_seconds()
    best = (laps["LapTime"].dt.total_seconds()).groupby(laps["Driver"]).min()
    size = clean.groupby(["Driver", "Stint"])["seconds"].transform("size")
    long_runs = clean[size >= 5].groupby("Driver")["seconds"].agg(["median", "size"])
    table = pd.DataFrame({"best_s": best}).join(long_runs)
    table = table.rename(columns={"median": "longrun_s", "size": "longrun_laps"})
    table = table.rename_axis("Abbreviation").reset_index()
    # Meteo de la seance : connue avant la course, donc utilisable sans fuite.
    # La meteo mesuree PENDANT la course serait une fuite : seule une prevision
    # emise avant le depart conviendrait.
    try:
        weather = session.weather_data
    except Exception:  # DataNotLoadedError : le chargement meteo a echoue, on garde les tours
        weather = None
    if weather is not None and len(weather):
        table["air_temp"] = weather["AirTemp"].mean()
        table["track_temp"] = weather["TrackTemp"].mean()
        table["humidity"] = weather["Humidity"].mean()
        table["rain_share"] = weather["Rainfall"].mean()
    else:
        table["air_temp"] = table["track_temp"] = float("nan")
        table["humidity"] = table["rain_share"] = float("nan")
    table.insert(0, "session", name)
    table.insert(0, "round", event["RoundNumber"])
    table.insert(0, "year", year)
    return table


def collect(filename, wanted, fetch, keys):
    """Telecharge chaque element voulu et sauvegarde au fur et a mesure.

    Le fichier final n'est cree que quand tout est la ; avant, il porte le nom
    .partiel.csv.
    """
    final, partial = OUT / filename, OUT / filename.replace(".csv", ".partiel.csv")
    if final.exists():
        print(f"{filename} : deja complet")
        return True
    table = pd.read_csv(partial) if partial.exists() else pd.DataFrame()
    done = set(map(tuple, table[keys].drop_duplicates().values.tolist())) if len(table) else set()
    failed = []
    for key, args in wanted:
        if key in done:
            continue
        try:
            table = pd.concat([table, fetch(*args)], ignore_index=True)
            table.to_csv(partial, index=False)
            print("  ok", *key, flush=True)
        except Exception as error:
            failed.append(key)
            print("  ECHEC", *key, "->", error, flush=True)
    if failed or not len(table):
        print(f"{filename} : {len(failed)} echec(s). Relance le script pour reessayer.")
        return False
    partial.replace(final)
    print(f"{filename} : complet ({len(table)} lignes)")
    return True


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE))

    print("\n1/3 - Saison 2020 complete")
    events = schedule(2020)
    collect("f1_2020.csv",
            [((2020, e["RoundNumber"]), (2020, e, "R")) for _, e in events.iterrows()],
            results_of, ["year", "round"])

    print("\n2/3 - Courses sprint 2021-2025")
    wanted = []
    for year in range(2021, 2026):
        for _, e in schedule(year).iterrows():
            names = session_names(e)
            # En 2021 le sprint s'appelait "Sprint Qualifying" ; depuis 2024
            # ce nom designe les qualifications du sprint
            name = "Sprint" if "Sprint" in names else (
                "Sprint Qualifying" if year == 2021 and "Sprint Qualifying" in names else None)
            if name:
                wanted.append(((year, e["RoundNumber"]), (year, e, name)))
    collect("f1_sprints.csv", wanted, results_of, ["year", "round"])

    # Depuis octobre 2026, l'archive de chronometrage de la F1 renvoie une erreur 401
    # sans authentification, et celle-ci exige un abonnement F1 TV (Access ou superieur).
    # Les tours et la meteo sont donc inaccessibles ; les classements, eux, restent ouverts.
    if not (os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD")):
        print("\n3/3 - Essais libres : IGNORE")
        print("  L'archive de chronometrage exige une authentification depuis octobre 2026")
        print("  (abonnement F1 TV Access ou superieur). Les tours et la meteo sont")
        print("  inaccessibles sans elle. Definis F1_USERNAME et F1_PASSWORD pour reessayer.")
        return

    print("\n3/3 - Essais libres 2018-2025 (long : plusieurs heures)")
    wanted = []
    for year in range(2018, 2026):
        for _, e in schedule(year).iterrows():
            for name in session_names(e):
                if name.startswith("Practice"):
                    wanted.append(((year, e["RoundNumber"], name), (year, e, name)))
    collect("f1_practice.csv", wanted, practice_of, ["year", "round", "session"])


if __name__ == "__main__":
    main()
