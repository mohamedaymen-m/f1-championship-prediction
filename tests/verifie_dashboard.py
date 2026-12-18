"""Verifie que index.html s'affiche vraiment, en l'ouvrant dans un navigateur.

Pourquoi ce fichier existe : le 17/12/2026 le dashboard a ete publie casse. Le JSON
embarque contenait NaN, que json.loads de Python accepte mais que JSON.parse de
JavaScript refuse. Toutes les verifications cote Python passaient et la page restait
blanche. Une verification qui n'execute pas le JavaScript ne verifie pas une page.

Deux niveaux :
  1. JSON strictement valide, avec le meme refus de NaN et Infinity que JSON.parse.
  2. Rendu reel dans Chrome ou Edge en mode headless, puis controle que chaque
     conteneur de graphique contient bien un SVG rempli.

Usage : python tests/verifie_dashboard.py [chemin/index.html]
"""
import html as html_mod
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
CIBLE = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "index.html"

NAVIGATEURS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser",
]


def refuse(x):
    raise ValueError(f"JSON.parse refuserait cette valeur : {x}")


def verifie_json(html):
    """Exactement ce que fait JSON.parse : NaN et Infinity sont des erreurs."""
    m = re.search(r'id="donnees">(.*?)</script>', html, re.S)
    if not m:
        raise SystemExit("ECHEC : bloc de donnees introuvable")
    json.loads(m.group(1), parse_constant=refuse)
    print("  JSON strictement valide (JSON.parse l'accepterait)")


def trouve_navigateur():
    for n in NAVIGATEURS:
        if Path(n).exists() or shutil.which(n):
            return n
    return None


def verifie_rendu(chemin):
    nav = trouve_navigateur()
    if not nav:
        print("  AUCUN navigateur trouve : le rendu n'a pas pu etre verifie.")
        print("  Ouvre index.html a la main et regarde la console (F12).")
        return False
    with tempfile.TemporaryDirectory() as tmp:
        sortie = subprocess.run(
            [nav, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--virtual-time-budget=6000", f"--user-data-dir={tmp}",
             "--dump-dom", chemin.resolve().as_uri()],
            capture_output=True, text=True, timeout=180, encoding="utf-8", errors="replace")
    dom = sortie.stdout.split('<script type="application/json"')[0]
    if len(dom) < 2000:
        raise SystemExit("ECHEC : la page n'a rien rendu. Ouvre-la et regarde la console.")

    manques = []
    for i in range(1, 20):
        bloc = re.search(r'<div id="c%d">(.*?)</div>' % i, dom, re.S)
        if not bloc:
            continue
        formes = sum(bloc.group(1).count(t) for t in ("<circle", "<rect", "<path", "<polyline"))
        etat = "ok" if "<svg" in bloc.group(1) and formes else "VIDE"
        if etat == "VIDE":
            manques.append(f"c{i}")
        print(f"  graphique c{i} : {etat}  ({formes} formes)")
    if manques:
        raise SystemExit(f"ECHEC : graphiques vides : {', '.join(manques)}. "
                         "Une fonction de dessin a probablement leve une erreur.")
    # L'explorateur est construit en JavaScript apres coup : il faut le voir rendu,
    # pas seulement present dans le gabarit.
    ex = re.search(r'<div class="expl" id="expl">(.*?)</section>', dom, re.S)
    if not ex:
        raise SystemExit("ECHEC : l'explorateur de courses n'est pas dans la page.")
    bloc = ex.group(1)
    barres = bloc.count("<rect")
    options = bloc.count("<option")
    boutons = bloc.count("<button")
    print(f"  explorateur : {barres} rectangles, {options} courses au menu, "
          f"{boutons} boutons")
    if "<svg" not in bloc or barres < 40:
        raise SystemExit("ECHEC : l'explorateur n'a pas trace ses barres.")
    if options < 20:
        raise SystemExit("ECHEC : le menu des courses est vide ou incomplet.")
    if not re.search(r'class="score"', bloc):
        raise SystemExit("ECHEC : le verdict de la course n'est pas calcule.")

    # Le pied de page portait cette preuve jusqu'au 18/12/2026 ; il a ete retire de
    # l'affichage a la demande de Momo. La derniere ligne du script pose desormais
    # data-rendu sur <body> : invisible, et toujours verifiable.
    if not re.search(r'<body[^>]*\sdata-rendu="\d{4}-\d{2}-\d{2}"', dom):
        raise SystemExit("ECHEC : la marque de fin manque, le script s'est arrete avant la fin.")
    marque = re.search(r'data-rendu="([^"]+)"', dom).group(1)
    print(f"  marque de fin : {marque}, {dom.count('<section>')} sections rendues")
    return True


SONDE_MOBILE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0}iframe{width:__LARGEUR__px;height:900px;border:0;display:block}
</style></head><body><iframe src="__PAGE__"></iframe><pre id="SONDE">en cours</pre>
<script>
window.addEventListener('load', () => setTimeout(() => {
  const f=document.querySelector('iframe'), w=f.contentWindow, d=w.document, de=d.documentElement;
  const h=de.scrollHeight; for(let y=0;y<h;y+=400) w.scrollTo(0,y); w.scrollTo(0,0);
  setTimeout(() => {
    const defile = e => { for(let p=e.parentElement;p;p=p.parentElement){
        const o=w.getComputedStyle(p).overflowX;
        if(o==='auto'||o==='scroll'||o==='hidden') return true;} return false; };
    const coup=[...d.querySelectorAll('body *')].map(e=>[e,e.getBoundingClientRect()])
      .filter(([e,r])=>r.width>0 && r.right>de.clientWidth+1 && !defile(e))
      .slice(0,5).map(([e,r])=>e.tagName+(e.className?'.'+String(e.className).split(' ')[0]:'')
                               +' droite='+Math.round(r.right));
    document.getElementById('SONDE').textContent = JSON.stringify(
      {vue: de.clientWidth, contenu: de.scrollWidth, coupables: coup});
  }, 2200);
}, 2200));
</script></body></html>"""


def verifie_mobile(chemin, largeurs=(320, 390, 414)):
    """Aucun defilement lateral sur telephone.

    Trouve le 18/12/2026 : les cinq tableaux depassaient la largeur de l'ecran et
    entrainaient TOUTE la page en defilement horizontal, 481 px de contenu pour
    375 px de vue ; la barre de navigation de l'explorateur en ajoutait 25.
    Chrome sous Windows refuse une fenetre sous ~485 px, donc la mesure passe par
    une iframe de largeur exacte : c'est elle qui fait reagir les media queries.
    """
    nav = trouve_navigateur()
    if not nav:
        print("  AUCUN navigateur : la vue mobile n'a pas pu etre verifiee.")
        return False
    echecs = []
    for largeur in largeurs:
        cadre = chemin.parent / f".sonde_mobile_{largeur}.html"
        cadre.write_text(SONDE_MOBILE.replace("__LARGEUR__", str(largeur))
                                     .replace("__PAGE__", chemin.name), encoding="utf-8")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                r = subprocess.run(
                    # --allow-file-access-from-files : sans lui, deux fichiers locaux
                    # sont d'origines distinctes et la sonde ne peut pas lire le
                    # document de l'iframe. Elle restait muette.
                    [nav, "--headless=new", "--disable-gpu", "--no-sandbox",
                     "--allow-file-access-from-files",
                     "--force-device-scale-factor=1", f"--window-size={largeur + 700},1000",
                     "--virtual-time-budget=20000", f"--user-data-dir={tmp}",
                     "--dump-dom", cadre.resolve().as_uri()],
                    capture_output=True, text=True, timeout=180,
                    encoding="utf-8", errors="replace")
            m = re.search(r'<pre id="SONDE">(.*?)</pre>', r.stdout or "", re.S)
            if not m or m.group(1).strip() == "en cours":
                print(f"  largeur {largeur} : sonde muette, non verifiee")
                echecs.append(f"{largeur}px : la sonde n'a pas repondu")
                continue
            o = json.loads(html_mod.unescape(m.group(1)))
        finally:
            cadre.unlink(missing_ok=True)
        trop = o["contenu"] - o["vue"]
        etat = "ok" if trop <= 2 else f"DEBORDE de {trop}px"
        print(f"  largeur {largeur} : vue {o['vue']}, contenu {o['contenu']}  {etat}")
        if trop > 2:
            echecs.append(f"{largeur}px : {trop}px de trop, {', '.join(o['coupables'])}")
    for e in echecs:
        print(f"      {e}")
    return not echecs


# Part minimale de pixels differents du fond, sous l'en-tete. Mesuree le
# 18/12/2026 sur trois rendus : page saine 8,05 a 8,22 %, page dont tout le
# contenu reste invisible 3,00 % pile. Le seuil est pose a mi-chemin.
PART_MINIMALE = 5.0
BANDE = (1100, 4200)   # sous l'en-tete, qui s'affiche meme sans animation


def verifie_visible(chemin):
    """La page affiche-t-elle vraiment quelque chose, ou seulement dans le DOM ?

    Trou trouve le 18/12/2026 : l'etape 3 compte les formes presentes dans le
    DOM, et des formes a `opacity:0` y figurent exactement comme les autres. Une
    page dont tout le contenu resterait invisible passait donc le controle.
    Ici on photographie et on compte les pixels, ce qui ne se trompe pas.
    """
    nav = trouve_navigateur()
    if not nav:
        print("  AUCUN navigateur : la visibilite n'a pas pu etre verifiee.")
        return False
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg

    with tempfile.TemporaryDirectory() as tmp:
        photo = Path(tmp) / "page.png"
        subprocess.run(
            [nav, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--force-device-scale-factor=1", "--window-size=1280,4200",
             # 60 s de temps virtuel, et non 15. Mesure du 18/12/2026 : a 15 s la
             # capture partait avant que l'IntersectionObserver ait fait apparaitre
             # les blocs, et ce controle refusait une page saine 2 fois sur 4.
             # A 60 s : 8,06 a 8,22 % quatre fois sur quatre, et le temoin force a
             # opacity:0 reste refuse a 3,00 % trois fois sur trois.
             "--virtual-time-budget=60000", f"--user-data-dir={tmp}/profil",
             f"--screenshot={photo}", chemin.resolve().as_uri()],
            capture_output=True, text=True, timeout=180,
            encoding="utf-8", errors="replace")
        if not photo.exists():
            print("  La capture n'a pas ete produite.")
            return False
        img = mpimg.imread(str(photo))[:, :, :3][BANDE[0]:BANDE[1]].reshape(-1, 3)

    octets = (img * 255).astype(np.uint8)
    cles, comptes = np.unique(
        octets.view([("r", "u1"), ("g", "u1"), ("b", "u1")]), return_counts=True)
    fond = np.array([cles[comptes.argmax()][c] for c in "rgb"], float) / 255
    part = 100 * (np.abs(img - fond).max(axis=1) > 0.10).mean()
    etat = "ok" if part >= PART_MINIMALE else "PAGE QUASI VIDE"
    print(f"  pixels differents du fond sous l'en-tete : {part:.2f} % "
          f"(minimum {PART_MINIMALE} %)  {etat}")
    return part >= PART_MINIMALE


def main():
    if not CIBLE.exists():
        raise SystemExit(f"ECHEC : {CIBLE} introuvable. Lance d'abord src/make_dashboard.py")
    html = CIBLE.read_text(encoding="utf-8")
    print(f"Verification de {CIBLE.name} ({len(html.encode()) // 1024} Ko)")

    print("\n1. Donnees embarquees")
    verifie_json(html)

    print("\n2. Texte")
    for nom, motif, bon in (("tirets cadratins", "\u2014", 0),
                            ("gabarit non remplace", "__DONNEES__", 0),
                            ("gabarit de scripts reapparu", "__SCRIPTS__", 0)):
        n = html.count(motif)
        print(f"  {nom} : {n}", "" if n == bon else "  <-- A CORRIGER")
        if n != bon:
            raise SystemExit("ECHEC")
    accents = sum(html.count(c) for c in "éèêàçôûîïù")
    print(f"  lettres accentuees : {accents}")
    if accents < 100:
        raise SystemExit("ECHEC : les accents ont disparu du gabarit.")

    print("\n3. Rendu dans un navigateur")
    # Sans navigateur, le rendu n'est pas verifie : annoncer "tout est bon" serait
    # une fausse assurance, le defaut que ce fichier existe precisement pour eviter.
    if not verifie_rendu(CIBLE):
        print("\nNON VERIFIE : aucun navigateur. Le rendu n'a pas ete controle.")
        return 2

    print("\n4. Vue mobile : aucun defilement lateral")
    if not verifie_mobile(CIBLE):
        raise SystemExit("ECHEC : la page deborde lateralement sur telephone.")

    print("\n5. La page affiche vraiment son contenu")
    if not verifie_visible(CIBLE):
        raise SystemExit("ECHEC : la page est quasi vide a l'ecran, "
                         "alors que son DOM est rempli.")
    print("\nTout est bon.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
