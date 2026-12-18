"""Aucune variable ne doit utiliser le resultat d'une course a venir.

C'est la regle numero un du projet, et elle etait jusqu'ici verifiee a la main,
variable par variable, au moment d'en ajouter une. Ce fichier la verifie pour
TOUTES les variables a la fois, par une methode qui ne depend pas de la lecture
du code : on casse les resultats des courses posterieures a une coupe, on
reconstruit les variables, et on exige que celles des courses anterieures soient
identiques au bit pres. Une variable qui regarde l'avenir bouge forcement.

COUPES A LA COURSE, depuis le 18/12/2026. Les coupes etaient annuelles jusque-la,
et c'etait un angle mort : melanger les saisons POSTERIEURES ne touche pas la
saison comparee, donc une variable qui regarde les courses SUIVANTES DE LA MEME
SAISON passait au travers. Mesure a l'epoque, en injectant trois fuites : deux
sur trois n'etaient pas vues (moyenne de la saison entiere, total de points
final). Une coupe au milieu d'une saison melange la fin de cette saison-la en
plus de toutes les suivantes, donc elle couvre les deux cas.

Le controle porte son propre TEMOIN : on injecte des fuites connues et on exige
qu'il les voie, plus une variable saine dont on exige qu'il la laisse passer.
Sans cela, "aucune fuite" ne prouve rien. Trois controles du projet ont deja
annonce "ok" sans rien regarder.

Usage : python tests/verifie_fuites.py
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
sys.argv = [sys.argv[0], str(RACINE / "data"), str(RACINE / "figures")]

import numpy as np
import model as M

CLE = ["year", "round", "Abbreviation"]
# (annee, manche) : tout ce qui suit cette course est melange. Choisies en milieu
# de saison pour que la fin de la saison coupee soit melangee elle aussi.
COUPES = [(2020, 8), (2022, 10), (2024, 12)]

# Toutes les colonnes calculees par build_features, y compris celles qui ne sont
# pas dans FEATURES : elles documentent des idees testees et pourraient etre
# reactivees un jour.
CALCULEES = sorted(set(M.FEATURES + M.A_RANGER + M.RANGS + [
    "elo_teammate", "team_dnf_rate", "circuit_avg_pos", "team_points_norm",
    "podium_rate", "team_hierarchy", "annees_depuis_reset"]))

# Fuites injectees pour le temoin. Chacune regarde l'avenir autrement.
FUITES_TEMOIN = {
    # la saison entiere, courses futures de la MEME saison comprises
    "temoin_moyenne_saison":
        lambda d: d.groupby(["year", "Abbreviation"])["Position"].transform("mean"),
    # le resultat de la course suivante du meme pilote
    "temoin_course_suivante":
        lambda d: d.groupby("Abbreviation")["Position"].shift(-1),
    # le total de points final du pilote sur la saison
    "temoin_points_finaux":
        lambda d: d.groupby(["year", "Abbreviation"])["weekend_points"].transform("sum"),
}
# Variable saine de controle : cumul STRICTEMENT anterieur, connue avant le
# depart. cumsum garde l'ordre des lignes, contrairement a groupby.apply.
SAINES_TEMOIN = {
    "temoin_points_avant":
        lambda d: (d.groupby(["year", "Abbreviation"])["weekend_points"].cumsum()
                   - d["weekend_points"]),
}


def avant(d, annee, manche):
    """Les lignes jusqu'a la coupe incluse."""
    return (d["year"] < annee) | ((d["year"] == annee) & (d["round"] <= manche))


def build_avec_fuites(df, opts=None):
    """build_features, plus les colonnes du temoin, greffees PAR JOINTURE.

    Par jointure et non par position : build_features ne renvoie pas forcement
    ses lignes dans l'ordre de son entree, et un alignement positionnel melangeait
    la variable saine, ce qui faisait crier le temoin a tort au premier essai.
    """
    out = M.build_features(df, opts)
    base = df.sort_values(CLE).reset_index(drop=True)
    inj = base[CLE].copy()
    for nom, f in {**FUITES_TEMOIN, **SAINES_TEMOIN}.items():
        inj[nom] = f(base).to_numpy()
    return out.merge(inj, on=CLE, how="left", validate="one_to_one")


def colonnes_qui_bougent(df, construire, colonnes, bavard=True):
    """Reconstruit les variables apres avoir casse l'avenir, a chaque coupe.

    Renvoie {colonne: [(coupe, ecart max), ...]} pour celles qui ont bouge.
    """
    ok = construire(df)
    bilan = {}
    for annee, manche in COUPES:
        futur = ~avant(df, annee, manche)
        if not futur.any():
            continue
        casse = df.copy()
        rng = np.random.default_rng(0)
        for col in ("Position", "Points", "GridPosition", "weekend_points"):
            if col in casse.columns:
                casse.loc[futur, col] = rng.permutation(casse.loc[futur, col].to_numpy())
        apres = construire(casse)

        a = ok[avant(ok, annee, manche)].sort_values(CLE).reset_index(drop=True)
        b = apres[avant(apres, annee, manche)].sort_values(CLE).reset_index(drop=True)
        assert len(a) == len(b), f"coupe {annee}/{manche} : {len(a)} lignes contre {len(b)}"

        bouge = []
        for c in colonnes:
            if c not in a.columns:
                continue
            d = float((a[c].fillna(-9e9) - b[c].fillna(-9e9)).abs().max())
            if d > 1e-12:
                bouge.append(c)
                bilan.setdefault(c, []).append((f"{annee}/{manche}", d))
        if bavard:
            etat = f"{len(bouge)} variable(s) bougent" if bouge else "aucune fuite"
            print(f"  coupe {annee} manche {manche} : {etat} "
                  f"({len(a)} lignes comparees)")
    return bilan


def temoin():
    """Le controle attrape-t-il des fuites qu'on y met expres ?"""
    df = M.load_results()
    bilan = colonnes_qui_bougent(df, build_avec_fuites,
                                 list(FUITES_TEMOIN) + list(SAINES_TEMOIN), bavard=False)
    ratees = [c for c in FUITES_TEMOIN if c not in bilan]
    alertes = [c for c in SAINES_TEMOIN if c in bilan]
    vues = len(FUITES_TEMOIN) - len(ratees)
    print(f"  {vues}/{len(FUITES_TEMOIN)} fuites injectees vues, "
          f"{len(alertes)} fausse(s) alerte(s)")
    for c in ratees:
        print(f"      RATEE : {c}")
    for c in alertes:
        print(f"      FAUSSE ALERTE : {c}")
    return ratees, alertes


def main():
    print("1. Temoin : le controle voit-il des fuites qu'on y injecte ?")
    ratees, alertes = temoin()

    df = M.load_results()
    ok = M.build_features(df)
    colonnes = [c for c in CALCULEES if c in ok.columns]
    print(f"\n2. Les vraies variables : {len(colonnes)} controlees, "
          f"{len(COUPES)} coupes a la course")
    bilan = colonnes_qui_bougent(df, M.build_features, colonnes)
    for c, v in sorted(bilan.items()):
        print(f"      {c} bouge de {max(d for _, d in v):.6g}")

    # La cible elle-meme ne doit pas etre melangee par erreur.
    assert (ok["podium"] == (ok["Position"] <= 3).astype(int)).all(), "cible podium incoherente"
    print("\n3. Cible podium coherente avec Position <= 3 : ok")

    if ratees or alertes:
        print(f"\nECHEC : le controle lui-meme est casse "
              f"({len(ratees)} fuite(s) ratee(s), {len(alertes)} fausse(s) alerte(s))")
        return 1
    if bilan:
        print(f"\nECHEC : {len(bilan)} variable(s) regardent l'avenir")
        return 1
    print("\nTout est propre.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
