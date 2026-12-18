"""Chaque chiffre vedette doit se retrouver tel quel dans le README et dans la page.

Pourquoi ce fichier existe : le 17/12/2026, le passage aux rangs dans la course a
change TOUS les chiffres du projet d'un coup. Relire 900 lignes de notes a la main
pour les mettre a jour est le genre de tache ou l'on en oublie trois. Ce test
recalcule les chiffres depuis les fichiers de sortie et verifie qu'ils sont
reellement ecrits aux deux endroits.

La page est lue APRES execution de son JavaScript (`--dump-dom`) : elle calcule
ses nombres au rendu, ils ne sont donc pas dans le fichier source.

Il verifie aussi qu'aucune tournure en "pas ceci... mais cela" n'a reparu dans le
texte publie, et que les compteurs ecrits a la main collent aux donnees.

Usage : python tests/verifie_chiffres.py
"""
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
FIG, PAGE = RACINE / "figures", RACINE / "index.html"
README = RACINE / "README.md"
# Notes de travail locales, absentes du depot. Controlees quand elles sont la,
# ignorees sinon : sans ce "sinon", `pytest tests/` plantait sur FileNotFoundError
# chez quiconque clonait le depot. Mesure le 18/12/2026 en retirant le fichier.
NOTES = RACINE / "CLAUDE.md"

NAVIGATEURS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
# Tournures interdites par Momo le 17/12/2026 dans tout texte publie.
INTERDITS = [
    r"[^.]{0,80}(?:n'est pas|ne sont pas|ne fait pas|jamais|aucune?) [^.]{0,40} mais [^.]{0,60}",
    r"[^.]{0,80}, pas [^.]{0,50}",
    r"[^.]{0,60}plut\u00f4t que[^.]{0,50}",
    r"[^.]{0,60}au lieu de[^.]{0,50}",
    r"[^.]{0,60}et non [^.]{0,50}",
    # La meme figure sans "mais" : on nie une chose pour en affirmer une autre
    # a sa place, la virgule tenant lieu de conjonction. Trouvee le 18/12/2026
    # dans le dashboard, ou le detecteur la laissait passer.
    r"[^.]{0,80}(?:n'est pas|ne sont pas|ne fait pas|n'etait pas|n'\u00e9tait pas)"
    r" [^.]{0,60}, (?:c'est|ce sont|il s'agit|c'\u00e9tait)[^.]{0,60}",
]
# Les memes, en anglais : le README est publie aussi.
INTERDITS_EN = [
    r"[^.]{0,70}\b(?:not|never|no|none|nothing)\b[^.]{0,70}\bbut\b[^.]{0,50}",
    r"[^.]{0,60}rather than[^.]{0,50}",
    r"[^.]{0,60}instead of[^.]{0,50}",
    r"[^.]{0,60}, (?:not|never) [^.]{0,50}",
    # La meme figure sans "but", la virgule tenant lieu de conjonction.
    r"[^.]{0,70}\b(?:is|are|was|were) not\b[^.]{0,60},"
    r" (?:it|they|that|this) (?:is|are|was|were)\b[^.]{0,50}",
]


def lire(nom):
    return json.loads((FIG / nom).read_text(encoding="utf-8"))


def dom(locale="fr-FR"):
    """Le HTML APRES execution du JavaScript. Sans cela on lirait le gabarit.

    La page choisit sa langue d'apres navigator.language, donc --lang donne
    l'une ou l'autre version. Les deux sont publiees et les deux se controlent.
    """
    exe = next((e for e in NAVIGATEURS if os.path.exists(e)), None)
    if not exe:
        return None
    with tempfile.TemporaryDirectory() as prof:
        r = subprocess.run(
            [exe, "--headless=new", "--disable-gpu", f"--user-data-dir={prof}",
             f"--lang={locale}",
             "--virtual-time-budget=6000", "--dump-dom", PAGE.resolve().as_uri()],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    return r.stdout or None


def texte_de(page):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))


def main():
    res, pl, ap = lire("results.json"), lire("plafond.json"), lire("apprentissage.json")
    ref, cons = lire("references.json"), lire("constructeurs.json")
    lev, var, exp = lire("leviers.json"), lire("variantes_modele.json"), lire("experiences.json")
    notes = NOTES.read_text(encoding="utf-8") if NOTES.exists() else None
    readme = README.read_text(encoding="utf-8") if README.exists() else None
    page = dom("fr-FR")
    page_en = dom("en-US")
    if readme is None:
        print("Pas de README.md : il n'est pas verifie.")
    if notes is None:
        print("Pas de notes de travail locales : seuls le README et la page sont verifies.")
    if page is None:
        print("Aucun navigateur trouve : la page n'est PAS verifiee.")

    f = lambda v, d=4: f"{v:.{d}f}".replace(".", ",")
    t25, g, c = res["test_2025"], res["auc_gap_pooled"], res["champion_forecast"]
    X = next(v for v in ref["resume_2021_2024"] if v["variante"] == "XGBoost")
    E3 = ref["ecart_contre_xgboost_2021_2024"]["logistique 3 variables"]
    EG = ref["ecart_contre_xgboost_2021_2024"]["grille seule"]
    samedi = 100 * sum(v["part"] for v in ap["variables"] if "samedi" in v["connue"])
    rk = next(r for r in lev["reglage"] if r.get("retenu"))

    # (libelle, texte attendu, present aussi dans la page ?)
    VEDETTES = [
        ("AUC podium 2025", f(t25["model"]["auc"]), True),
        ("precision moyenne 2025", f(t25["model"]["average_precision"]), True),
        ("AUC grille 2025", f(t25["grid_only"]["auc"]), True),
        ("precision grille 2025", f(t25["grid_only"]["average_precision"]), True),
        ("ecart groupe contre la grille", f(g["gap_mean"]), True),
        ("borne basse de l'IC", f(g["interval"][0]), True),
        ("borne haute de l'IC", f(g["interval"][1]), True),
        ("part du samedi", f(samedi, 1) + " %", True),
        ("Brier du titre", f(c["brier_model"], 3), True),
        ("Brier du plafond", f(pl["titre_resume"]["brier"], 3), True),
        ("AUC XGBoost 2021-2024", f(X["auc"]), False),
        ("ecart d'AUC contre la logistique 3 var.", f(abs(E3["auc"][0])), False),
        ("ecart de precision contre la grille", f(abs(EG["precision_moyenne"][0])), False),
        ("rangs : ecart de precision sur 2021-2024", f(rk["d_ap"]), False),
    ]
    echecs = []
    print(f"1. Chiffres vedettes ({len(VEDETTES)})")
    for nom, attendu, aussi_page in VEDETTES:
        dans_notes = (attendu in notes) if notes else True
        dans_page = (attendu in page) if (page and aussi_page) else True
        # Le README est en anglais : point decimal, et le signe % colle au nombre.
        en = attendu.replace(",", ".").replace(" %", "")
        dans_readme = (en in readme) if readme else True
        bon = dans_notes and dans_page and dans_readme
        if not bon:
            echecs.append(f"{nom} ({attendu}) : notes={dans_notes} page={dans_page} "
                          f"readme={dans_readme}")
        print(f"   {'ok ' if bon else 'MANQUE'}  {nom:42s} {attendu}")

    print("\n2. Compteurs")
    COMPTEURS = [
        ("variantes de variables testees", len(exp["resume"]) - 1, 15),
        ("leviers de representation testes", len(lev["reglage"]) - 1, 5),
        ("courses de test", g["races"], 114),
        ("cas de titre", c["cases"], 20),
        ("variables du modele", len(ap["variables"]), 11),
        ("leviers retenus", sum(1 for r in lev["reglage"] if r.get("retenu")), 1),
    ]
    for nom, vu, attendu in COMPTEURS:
        bon = vu == attendu
        if not bon:
            echecs.append(f"{nom} : {vu} au lieu de {attendu}")
        print(f"   {'ok ' if bon else 'ECART '}  {nom:42s} {vu}")

    print("\n3. Coherences croisees")
    CROISE = [
        ("meme nombre de cas, titre pilote et constructeurs",
         c["cases"] == cons["resume"]["cas"]),
        ("le verdict apparie est bien dans variantes_modele.json", "verdict" in var),
        ("la comparaison sur le modele publie est dans leviers.json",
         bool(lev.get("sur_publie_confirmation"))),
        ("l'ecart de precision contre la grille exclut zero",
         EG["precision_moyenne"][1] < 0 and EG["precision_moyenne"][2] < 0),
        ("l'ecart d'AUC contre la logistique 3 var. exclut zero",
         E3["auc"][1] < 0 and E3["auc"][2] < 0),
    ]
    for nom, bon in CROISE:
        if not bon:
            echecs.append(nom)
        print(f"   {'ok ' if bon else 'FAUX '}  {nom}")

    print("\n4. Tournures interdites dans le texte publie")
    if page:
        trouves = [t for m in INTERDITS for t in re.findall(m, texte_de(page))]
        for t in trouves[:10]:
            print(f"   > page FR : {t.strip()[:130]}")
            echecs.append(f"tournure interdite (page FR) : {t.strip()[:60]}")
        print(f"   page FR : {len(trouves)} occurrence(s)")
    else:
        print("   page FR : non verifiee (pas de navigateur)")
    # La version anglaise est publiee au meme titre que la francaise. Sans ce
    # passage, la moitie du texte visible echapperait au detecteur.
    if page_en:
        trouves = [t for m in INTERDITS_EN for t in re.findall(m, texte_de(page_en))]
        for t in trouves[:10]:
            print(f"   > page EN : {t.strip()[:130]}")
            echecs.append(f"tournure interdite (page EN) : {t.strip()[:60]}")
        print(f"   page EN : {len(trouves)} occurrence(s)")
    else:
        print("   page EN : non verifiee (pas de navigateur)")
    if readme:
        trouves = [t for m in INTERDITS_EN for t in re.findall(m, readme)]
        for t in trouves[:10]:
            print(f"   > README : {t.strip()[:130]}")
            echecs.append(f"tournure interdite (README) : {t.strip()[:60]}")
        print(f"   README : {len(trouves)} occurrence(s)")

    print("\n5. Le README reste propre")
    if readme:
        PROPRE = [
            ("aucun tiret cadratin", "\u2014" not in readme),
            ("aucun emoji", not re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", readme)),
            ("la licence est citee", "LICENSE" in readme),
            ("la page est citee", "index.html" in readme),
            ("CLAUDE.md n'est jamais mentionne", "CLAUDE.md" not in readme),
        ]
        for nom, bon in PROPRE:
            if not bon:
                echecs.append(f"README : {nom}")
            print(f"   {'ok ' if bon else 'FAUX '}  {nom}")
    else:
        print("   non verifie (pas de README)")

    if echecs:
        print(f"\nA CORRIGER ({len(echecs)}) :")
        for e in echecs:
            print("  -", e)
        return 1
    if page is None:
        print("\nNON VERIFIE : sans navigateur, les chiffres de la page restent"
              " incontroles.")
        return 2
    print("\nTout concorde.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
