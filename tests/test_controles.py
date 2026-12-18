"""Les quatre controles du projet, sous pytest.

Chacun existe deja comme script autonome (`python tests/verifie_*.py`) et le
reste : c'est la forme qu'on lance a la main apres une execution de la chaine.
Ce fichier les passe sous `pytest` pour qu'une integration continue puisse les
executer d'un seul coup et s'arreter sur un echec.

Ils tournent en SOUS-PROCESSUS, pas par import. Raison mesuree : `verifie_fuites`
reecrit `sys.argv` et `sys.path` au chargement du module pour parler a `model.py`.
Importe dans la session pytest, il contaminerait les autres tests. Un sous-processus
isole cet effet et donne le vrai code de retour du script.

Les deux controles qui ouvrent la page dans Chrome sont marques `lent` :
    pytest tests/                  les quatre
    pytest tests/ -m "not lent"    les deux rapides (aucun navigateur requis)
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
# Le temps mesure le 17/12/2026 : fuites ~40 s, palette ~2 s, chiffres ~30 s,
# dashboard ~25 s. La marge couvre une machine lente ou un cache FastF1 froid.
DELAI = 900

SORTIES = ["results.json", "plafond.json", "apprentissage.json", "references.json",
           "constructeurs.json", "leviers.json", "variantes_modele.json",
           "experiences.json"]


def lance(nom):
    """Execute un controle et renvoie (code de retour, sortie complete)."""
    script = RACINE / "tests" / nom
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([PYTHON, str(script)], cwd=RACINE, env=env,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=DELAI)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


@pytest.fixture(scope="session", autouse=True)
def sorties_presentes():
    """Les controles lisent figures/ et index.html : sans eux ils ne veulent rien dire."""
    manquants = [n for n in SORTIES if not (RACINE / "figures" / n).exists()]
    if not (RACINE / "index.html").exists():
        manquants.append("index.html")
    if manquants:
        pytest.skip("relancer la chaine d'abord, il manque : " + ", ".join(manquants),
                    allow_module_level=True)


@pytest.fixture(scope="session")
def fuites():
    """Lance le controle de fuites une seule fois : il coute environ 40 s."""
    return lance("verifie_fuites.py")


def test_aucune_fuite_de_donnees(fuites):
    """Aucune variable ne regarde une course a venir (19 variables, 3 coupes a la course)."""
    code, sortie = fuites
    assert code == 0, sortie


def test_le_detecteur_de_fuites_voit_une_fuite_injectee(fuites):
    """Le controle de fuites porte son temoin : trois fuites connues, aucune fausse alerte.

    Les coupes etaient annuelles jusqu'au 18/12/2026, et deux des trois fuites
    injectees passaient alors au travers : melanger les saisons suivantes ne
    touche pas la saison comparee, donc une variable qui regarde la suite de la
    MEME saison restait invisible. Les coupes sont desormais a la course.
    """
    _, sortie = fuites
    assert "3/3 fuites injectees vues" in sortie, sortie
    assert "0 fausse(s) alerte(s)" in sortie, sortie


def test_palette_lisible_pour_un_daltonien():
    """Toutes les paires de couleurs restent distinguables, et les contrastes tiennent."""
    code, sortie = lance("verifie_palette.py")
    assert code == 0, sortie


@pytest.mark.lent
def test_chiffres_publies_collent_aux_sorties():
    """Chaque chiffre vedette du README et de la page sort bien des fichiers de sortie."""
    code, sortie = lance("verifie_chiffres.py")
    assert code == 0, sortie


@pytest.fixture(scope="session")
def page():
    """Lance le controle de la page une seule fois : il ouvre cinq fois Chrome."""
    return lance("verifie_dashboard.py")


@pytest.mark.lent
def test_la_page_s_affiche_vraiment(page):
    """Le dashboard execute son JavaScript, remplit ses graphiques et garde ses accents."""
    code, sortie = page
    assert code == 0, sortie


@pytest.mark.lent
def test_la_page_ne_deborde_pas_sur_telephone(page):
    """Aucun defilement lateral a 320, 390 et 414 px de large.

    Trouve le 18/12/2026 : les cinq tableaux entrainaient toute la page en
    defilement horizontal, 481 px de contenu pour 375 px de vue, et la barre de
    navigation de l'explorateur ajoutait 25 px. Ce test existe pour que la mesure
    reste faite, et pas seulement la correction.
    """
    _, sortie = page
    assert "Vue mobile" in sortie, sortie
    for largeur in (320, 390, 414):
        assert re.search(rf"largeur {largeur} : vue \d+, contenu \d+\s+ok", sortie), sortie


@pytest.mark.lent
def test_la_page_n_est_pas_vide_a_l_ecran(page):
    """La page montre vraiment son contenu, mesure sur les pixels.

    Trou trouve le 18/12/2026 : le controle comptait les formes du DOM, ou une
    forme a `opacity:0` figure comme les autres. Une page entierement invisible
    passait donc. On photographie desormais : page saine 8,2 % de pixels
    differents du fond sous l'en-tete, page invisible 3,0 % pile.
    """
    _, sortie = page
    m = re.search(r"pixels differents du fond sous l'en-tete : ([\d.]+) %", sortie)
    assert m, sortie
    assert float(m.group(1)) >= 5.0, sortie



# Le detecteur de tournures interdites est lui-meme teste. Lecon du 17/12/2026 :
# la premiere version de verifie_palette.py annoncait "toutes les paires passent"
# parce qu'elle n'en regardait que quatre sur dix. Un controle qui ne teste pas la
# bonne chose donne une fausse assurance, donc on verifie qu'il attrape vraiment.
A_ATTRAPER = [
    "The model is not a ranking tool, but a probability estimator.",
    # Ajoutee le 18/12/2026 : la meme figure sans "but", la virgule tenant lieu
    # de conjonction. Le detecteur la laissait passer, et deux phrases du
    # dashboard etaient dans ce cas.
    "This is not a code defect, it is the nature of the problem.",
    "Use ranks rather than absolute values.",
    "It reads the DOM instead of the source file.",
    "Paths come from the file, not from the directory.",
    "This is an order of magnitude, never a fine comparison.",
]
A_LAISSER_PASSER = [
    "The model reaches 0.9521 AUC in 2025.",
    "The limit comes from the problem itself, since nobody knows a starting grid six months ahead.",
    "Grid position carries 42.0 percent of the decision.",
    "The oracle finds the champion 15 times out of 20.",
    "Average precision tells the same story on the tuning seasons.",
]


def motifs_anglais():
    sys.path.insert(0, str(RACINE / "tests"))
    import verifie_chiffres
    return verifie_chiffres.INTERDITS_EN


@pytest.mark.parametrize("phrase", A_ATTRAPER)
def test_le_detecteur_attrape_les_tournures_interdites(phrase):
    import re
    assert any(re.findall(m, phrase) for m in motifs_anglais()), phrase


@pytest.mark.parametrize("phrase", A_LAISSER_PASSER)
def test_le_detecteur_laisse_passer_une_phrase_saine(phrase):
    import re
    trouves = [t for m in motifs_anglais() for t in re.findall(m, phrase)]
    assert not trouves, f"faux positif sur : {phrase} -> {trouves}"
