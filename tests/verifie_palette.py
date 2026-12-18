"""Verifie que les couleurs du dashboard restent distinctes pour un daltonien.

Pourquoi en Python : le validateur du guide de dataviz est en JavaScript et il n'y
a pas de Node sur cette machine. La regle « on calcule, on ne juge pas a l'oeil »
compte plus que l'outil, donc les memes controles sont refaits ici.

Methode : simulation dichromate de Vienot 1999 (protanopie, deuteranopie,
tritanopie), puis distance entre les deux couleurs dans l'espace OKLab, qui est
construit pour que la distance corresponde a la difference percue.

Seuils du guide : ecart OKLab x100
  >= 8  : correct
  6 a 8 : acceptable SEULEMENT si un second encodage existe (forme, texte, label)
  < 6   : a refaire
  vision normale < 15 : echec sans appel, meme un non-daltonien ne distingue pas.

Usage : python tests/verifie_palette.py
"""
import itertools
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
GABARIT = RACINE / "src" / "make_dashboard.py"

# --- conversions ------------------------------------------------------------
def vers_lineaire(c):
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_lineaire(h):
    h = h.lstrip("#")
    return [vers_lineaire(int(h[i:i + 2], 16)) for i in (0, 2, 4)]


def oklab(rgb):
    r, g, b = rgb
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = [x ** (1 / 3) if x > 0 else -((-x) ** (1 / 3)) for x in (l, m, s)]
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def simule(rgb, type_):
    """Vienot 1999 : passage en LMS, projection dichromate, retour en RGB."""
    r, g, b = rgb
    L = 17.8824 * r + 43.5161 * g + 4.11935 * b
    M = 3.45565 * r + 27.1554 * g + 3.86714 * b
    S = 0.0299566 * r + 0.184309 * g + 1.46709 * b
    if type_ == "protanopie":
        L = 2.02344 * M - 2.52581 * S
    elif type_ == "deuteranopie":
        M = 0.494207 * L + 1.24827 * S
    else:                                  # tritanopie
        S = -0.395913 * L + 0.801109 * M
    return (0.0809444479 * L - 0.130504409 * M + 0.116721066 * S,
            -0.0102485335 * L + 0.0540193266 * M - 0.113614708 * S,
            -0.000365296938 * L - 0.00412161469 * M + 0.693511405 * S)


def ecart(a, b, type_=None):
    ra, rb = hex_lineaire(a), hex_lineaire(b)
    if type_:
        ra, rb = simule(ra, type_), simule(rb, type_)
    pa, pb = oklab(ra), oklab(rb)
    return 100 * sum((x - y) ** 2 for x, y in zip(pa, pb)) ** 0.5


def luminance(h):
    r, g, b = hex_lineaire(h)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contraste(a, b):
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# --- lecture de la palette reellement ecrite dans le gabarit ----------------
def palette():
    """Le bloc :root, c'est-a-dire le mode sombre."""
    src = GABARIT.read_text(encoding="utf-8")
    bloc = src.split(":root{", 1)[1].split("}", 1)[0]
    return dict(re.findall(r"--([a-z0-9]+):(#[0-9a-fA-F]{6})", bloc))


def palette_claire():
    """Le bloc prefers-color-scheme:light, complete par le mode sombre pour les
    variables qu'il ne redefinit pas."""
    src = GABARIT.read_text(encoding="utf-8")
    bloc = src.split("prefers-color-scheme:light", 1)[1].split("\n}", 1)[0]
    clair = dict(re.findall(r"--([a-z0-9]+):(#[0-9a-fA-F]{6})", bloc))
    return {**palette(), **clair}


def controle(p, surface, nom):
    """Toutes les paires de series, pas seulement les voisines.

    Les cinq couleurs sont tracees ENSEMBLE sur le graphique des trajectoires :
    c'est donc chaque paire qui doit tenir, pas seulement les voisines dans
    l'ordre d'attribution. Verifier les voisines seules laissait passer
    orange/or a 9,8 en vision normale.
    """
    series = [k for k in ("s1", "s2", "s3", "s4", "s5") if k in p]
    print(f"\n--- {nom} (fond {surface}) ---")
    print("  " + "  ".join(f"--{k} {p[k]}" for k in series))
    echecs = []
    pires = []
    for a, b in itertools.combinations(series, 2):
        n = ecart(p[a], p[b])
        cvd = {t: ecart(p[a], p[b], t) for t in
               ("protanopie", "deuteranopie", "tritanopie")}
        pt = min(cvd, key=cvd.get)
        if n < 15:
            etat = "ECHEC vision normale"
        elif cvd[pt] >= 8:
            etat = "ok"
        elif cvd[pt] >= 6:
            etat = "limite, second encodage obligatoire"
        else:
            etat = "ECHEC daltonisme"
        pires.append(min(n, cvd[pt]))
        if etat.startswith("ECHEC"):
            echecs.append(f"{nom} {a}/{b} : {etat} "
                          f"(normal {n:.1f}, {pt} {cvd[pt]:.1f})")
        print(f"  --{a}/--{b}  normal {n:5.1f}  pire {cvd[pt]:5.1f} ({pt[:5]})  {etat}")
    print(f"  pire cas du jeu : {min(pires):.1f}")

    print("  contrastes sur le fond :")
    for k in series + ["ink", "ink2", "red"]:
        if k not in p:
            continue
        c = contraste(p[k], surface)
        etat = "ok" if c >= 4.5 else ("gros texte seulement" if c >= 3 else "FAIBLE")
        print(f"    --{k:6s} {c:4.1f}:1  {etat}")
        if c < 3:
            echecs.append(f"{nom} --{k} : contraste {c:.1f}:1 insuffisant")
    return echecs


# Couleurs d'etat des cellules chiffrees (verdicts MIEUX / PIRE des tableaux).
# Elles portent du texte courant, donc le seuil est 4,5:1 et non 3:1. Elles sont
# lues dans make_dashboard.py pour qu'une retouche du CSS fasse echouer ce test.
ETATS = ["td.ok", "td.pire"]


def etats(source, surface, nom):
    """Contraste des couleurs d'etat, qui habillent des chiffres lisibles."""
    echecs = []
    print(f"\n--- couleurs d'état, {nom} (fond {surface}) ---")
    for cle in ETATS:
        for col in re.findall(re.escape(cle) + r"\{color:(#[0-9a-fA-F]{6})\}", source):
            c = contraste(col, surface)
            ok = c >= 4.5
            print(f"    {cle:8s} {col}  {c:4.1f}:1  "
                  f"{'ok' if ok else 'INSUFFISANT pour du texte courant'}")
            if not ok:
                echecs.append(f"{nom} {cle} {col} : contraste {c:.1f}:1 sous 4,5:1")
    return echecs


def main():
    sombre = palette()
    clair = palette_claire()
    echecs = controle(sombre, sombre["surface"], "mode sombre")
    echecs += controle(clair, clair["surface"], "mode clair")
    src = GABARIT.read_text(encoding="utf-8")
    # Le bloc du mode clair est dans un @media : on le separe du bloc par defaut.
    coupe = src.find("@media(prefers-color-scheme:light)")
    echecs += etats(src[:coupe], sombre["surface"], "mode sombre")
    echecs += etats(src[coupe:], clair["surface"], "mode clair")
    print()
    if echecs:
        print("A CORRIGER :")
        for e in echecs:
            print("  -", e)
        return 1
    print("Toutes les paires passent, dans les deux modes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
