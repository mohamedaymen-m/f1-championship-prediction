"""Genere index.html, un fichier autonome : double-clic pour l'ouvrir.

Nomme index.html et non dashboard.html depuis le 18/12/2026 : GitHub Pages sert
index.html a la racine du site, donc l'adresse du depot mene droit a la page,
sans second clic ni redirection.

Toutes les valeurs viennent des sorties de model.py, plafond.py, diagnostic.py,
apprentissage.py et experiences.py. Rien n'est ecrit en dur ici.

Usage : python src/make_dashboard.py [dossier_data] [dossier_sorties]
"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

# Les chemins par defaut sont calcules depuis ce fichier, pas depuis le
# dossier courant : le script marche donc quel que soit l'endroit d'ou on le lance.
RACINE = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RACINE / "figures"
CIBLE = RACINE / "index.html"


def lire(nom, defaut=None):
    f = OUT / nom
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else defaut


results = lire("results.json")
plafond = lire("plafond.json")
diag = json.loads((OUT / "diagnostic" / "diagnostic.json").read_text(encoding="utf-8"))
appr = lire("apprentissage.json")
exp = lire("experiences.json", {"resume": []})
refs = lire("references.json")
cons = lire("constructeurs.json")
pred = lire("predictions_courses.json", {"saisons": {}, "champs": []})
lev = lire("leviers.json", {"reglage": [], "confirmation": []})
var = lire("variantes_modele.json", {})
cases = pd.read_csv(OUT / "champion_forecast.csv")
cons_cases = pd.read_csv(OUT / "constructeurs_forecast.csv")
COURT = {"Red Bull Racing": "RED BULL", "Haas F1 Team": "HAAS", "Racing Bulls": "RACING BULLS"}

# Les deux tableaux de seuils marquent une ligne « ici » ecrite a la main. Si un
# chiffre sortait de sa bande, la page mentirait sans prevenir. On arrete plutot
# la generation, comme pour allow_nan=False plus bas.
_gap = results["auc_gap_pooled"]["gap_mean"]
_brier = results["champion_forecast"]["brier_model"]
assert 0.02 <= _gap < 0.03, (
    f"ecart groupe {_gap:.4f} : il n'est plus dans la bande « Bon » (+0,02 a +0,03) "
    "du tableau des seuils. Deplacer la ligne « ici » avant de regenerer.")
assert 0.25 <= _brier < 0.30, (
    f"Brier du titre {_brier:.4f} : il n'est plus dans la bande « Moyen » (0,25 a 0,30) "
    "du tableau des seuils. Deplacer la ligne « ici » avant de regenerer.")

champ = results["champion_forecast"]
saisons = sorted(results["by_season"], key=int)
samedi = [v for v in appr["variables"] if "samedi" in v["connue"]]

donnees = {
    "genere_le": date.today().isoformat(),
    "data": results["data"],
    "podium": [{
        "saison": int(y),
        "modele": results["by_season"][y]["auc"],
        "grille": results["by_season"][y]["grid_auc"],
        "oracle": plafond["podium"][y]["oracle_hierarchie_reelle"],
        "ecart_type_graines": results["by_season"][y]["auc_sd_across_seeds"],
        "precision_moyenne": results["by_season"][y]["average_precision"],
        "podiums": results["by_season"][y]["podiums_found"],
        "podiums_total": results["by_season"][y]["podiums_total"],
        "surprises": plafond["aleatoire"][y]["podiums_partis_au_dela_de_P5"],
        "casse": plafond["aleatoire"][y]["abandons_du_top3_de_la_grille"],
    } for y in saisons],
    "courses": pred["saisons"],
    "meilleur_tour": results["meilleur_tour_non_simule"],
    "pooled": results["auc_gap_pooled"],
    "test_2025": {"modele": results["test_2025"]["model"]["auc"],
                  "grille": results["test_2025"]["grid_only"]["auc"],
                  "precision": results["test_2025"]["model"]["average_precision"],
                  "precision_grille": results["test_2025"]["grid_only"]["average_precision"],
                  "ic": results["test_2025"]["auc_gap_95pct_interval"]["interval"]},
    "titre": {
        "cas": champ["cases"], "modele": champ["model_correct"],
        "naif": champ["current_leader_correct"], "oracle": plafond["titre_resume"]["bon_nom"],
        "brier_modele": champ["brier_model"], "brier_naif": champ["brier_naive"],
        "brier_oracle": plafond["titre_resume"]["brier"],
        "mae_modele": champ["points_mae_model"], "mae_naif": champ["points_mae_naive"],
        "meme_nom": champ["same_name_as_leader"],
        "sigma": champ["sigma"], "alpha": champ["alpha"],
        "par_moment": champ["by_checkpoint"],
    },
    "cas": [{
        "saison": int(r.year), "apres": int(r.after_races), "predit": r.predicted,
        "proba": float(r.probability), "naif": r.naive, "champion": r.champion,
        "proba_champion": float(r.probability_of_champion),
        "accord_graines": int(r.top1_agree_across_seeds),
    } for r in cases.itertuples()],
    "ecarts_titre": diag["ecart_titre"],
    "variables": appr["variables"],
    "part_samedi": sum(v["part"] for v in samedi),
    "apprentissage": appr["apprentissage"],
    "courbe": appr["courbe"],
    "grille_2025": appr["grille_2025"],
    "experiences": exp["resume"],
    "leviers": {"reglage": lev["reglage"], "confirmation": lev["confirmation"],
                "sur_publie_reglage": lev.get("sur_publie_reglage", []),
                "sur_publie_confirmation": lev.get("sur_publie_confirmation", [])},
    "variantes": {
        "melange": var.get("melange", {}).get("ecart_contre_xgboost_2021_2024", {}),
        "hyper": var.get("hyperparametres", {}).get("verification", {}),
        "battent": var.get("hyperparametres", {}).get("battent_la_reference", {}),
        "par_saison": var.get("melange", {}).get("par_saison", {}),
    },
    "references": {
        "par_saison": refs["par_saison"],
        "resume": refs["resume_2021_2024"],
        "ecarts": refs["ecart_contre_xgboost_2021_2024"],
        "variables_simples": refs["variables_simples"],
    },
    "constructeurs": {
        "resume": cons["resume"],
        "cas": [{"saison": int(r.year), "apres": int(r.after_races),
                 "predit": COURT.get(r.predicted, r.predicted.upper()),
                 "proba": float(r.probability),
                 "naif": COURT.get(r.naive, r.naive.upper()),
                 "champion": COURT.get(r.champion, r.champion.upper()),
                 "proba_champion": float(r.probability_of_champion),
                 "accord_graines": int(r.top1_agree_across_seeds)}
                for r in cons_cases.itertuples()],
    },
}

GABARIT = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prédiction du champion de Formule 1 : résultats</title>
<meta name="claude:search" content="Tableau de bord animé, style retransmission de Formule 1, des résultats d'un modèle XGBoost qui prédit les podiums et le champion du monde à partir des saisons 2018-2025. Fond sombre, accents rouges, silhouette de monoplace dessinée, compteurs animés. Chaque graphique est accompagné de ce qu'il montre, d'où regarder et de ce qu'on en conclut : AUC par saison contre la grille de départ, importance des variables, surapprentissage, les vingt prévisions de champion, et les variables testées sans succès. Ressemble à un rapport d'évaluation de modèle présenté comme une fiche technique d'écurie.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Titillium+Web:wght@300;400;600;700;900&display=swap" rel="stylesheet">
<style>
:root{
  color-scheme:dark;
  --surface:#17171f; --raised:#1e1e28; --plane:#0c0c11;
  --ink:#f2f2f4; --ink2:#9a9aa8; --line:rgba(255,255,255,.09);
  --red:#e10600;
  /* Cinq series tracees ensemble (chartTraj) : toutes les paires doivent rester
     distinctes pour un daltonien. L'ancien jeu echouait sur 4 paires sur 10,
     dont orange/or a 9,8 meme en vision normale. Verifie par
     tests/verifie_palette.py : pire cas 14,2 sur ce jeu. */
  --s1:#338ced; --s2:#e76624; --s3:#ffac47; --s4:#fff30a; --s5:#47ffc8;
  --good:#0aac23; --bad:#dc3c3d;
  --grid:#2b2b36; --axis:#4a4a5a;
}
@media (prefers-color-scheme:light){
  :root:where(:not([data-theme="dark"])){
    color-scheme:light;
    --surface:#ffffff; --raised:#f4f4f6; --plane:#ececed;
    --ink:#191919; --ink2:#666666; --line:rgba(11,11,11,.12);
    /* Meme exigence sur fond blanc : pire cas 16,8. */
    --s1:#0070e0; --s2:#c25700; --s3:#115674; --s4:#850000; --s5:#000085;
    --grid:#e7e7e7; --axis:#c2c2c2;
  }
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--plane);color:var(--ink);
  font-family:"Titillium Web",ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
  font-size:15.5px;line-height:1.65;-webkit-font-smoothing:antialiased}
.wrap{max-width:1080px;margin:0 auto;padding:0 22px}

/* ---------------------------------------------------------- en-tete */
.hero{position:relative;overflow:hidden;background:
    radial-gradient(1100px 420px at 78% -8%,rgba(225,6,0,.22),transparent 62%),
    linear-gradient(175deg,#1b1b24 0%,#0c0c11 100%);
  border-bottom:1px solid var(--line);padding:70px 0 48px}
@media (prefers-color-scheme:light){
  :root:where(:not([data-theme="dark"])) .hero{background:
    radial-gradient(1100px 420px at 78% -8%,rgba(225,6,0,.10),transparent 62%),
    linear-gradient(175deg,#ffffff 0%,#ececed 100%)}
}
.speed{position:absolute;inset:0;pointer-events:none;opacity:.5}
.speed span{position:absolute;height:2px;border-radius:2px;
  background:linear-gradient(90deg,transparent,var(--red),transparent);
  animation:zoom 2.6s linear infinite}
@keyframes zoom{0%{transform:translateX(-45vw) scaleX(.3);opacity:0}
  12%{opacity:.85}60%{opacity:.5}100%{transform:translateX(115vw) scaleX(1.5);opacity:0}}
.flag{height:9px;background-size:18px 18px;background-position:0 0,9px 9px;
  background-image:
    linear-gradient(45deg,var(--ink) 25%,transparent 25%,transparent 75%,var(--ink) 75%),
    linear-gradient(45deg,var(--ink) 25%,transparent 25%,transparent 75%,var(--ink) 75%);
  opacity:.14}
.kicker{display:inline-flex;align-items:center;gap:9px;font-size:12px;font-weight:700;
  letter-spacing:.22em;text-transform:uppercase;color:var(--red);margin-bottom:14px}
.kicker::before{content:"";width:26px;height:3px;background:var(--red);border-radius:2px}
h1{font-size:clamp(34px,6vw,60px);line-height:1.02;margin:0 0 18px;font-weight:900;
  letter-spacing:-.025em;text-transform:uppercase;font-style:italic}
h1 em{font-style:italic;color:var(--red);font-weight:900}
.lede{font-size:18px;color:var(--ink2);max-width:62ch;font-weight:300;margin:0}
.car{position:absolute;right:-26px;bottom:-4px;width:min(54%,560px);opacity:.3;
  pointer-events:none}
@media(max-width:760px){.car{display:none}}

/* -------------------------------------------- explorateur course par course */
.filtres{display:flex;flex-wrap:wrap;gap:12px;align-items:center;
  justify-content:space-between;margin:0 0 15px}
.pills{display:flex;gap:6px;flex-wrap:wrap}
.pills button{background:var(--raised);color:var(--ink2);border:1px solid var(--line);
  border-radius:999px;padding:7px 16px;font:inherit;font-size:13px;font-weight:700;
  letter-spacing:.05em;cursor:pointer;
  transition:background .18s,color .18s,border-color .18s}
.pills button:hover{color:var(--ink);border-color:var(--ink2)}
.pills button.on{background:var(--red);border-color:var(--red);color:#fff}
.nav{display:flex;gap:6px;align-items:center}
.nav button{background:var(--raised);color:var(--ink);border:1px solid var(--line);
  border-radius:9px;width:36px;height:36px;font:inherit;font-size:17px;line-height:1;
  cursor:pointer;transition:border-color .18s}
.nav button:hover:not(:disabled){border-color:var(--ink2)}
.nav button:disabled{opacity:.3;cursor:default}
.nav select{background:var(--raised);color:var(--ink);border:1px solid var(--line);
  border-radius:9px;padding:9px 12px;font:inherit;font-size:13.5px;max-width:340px;
  cursor:pointer}
.pills button:focus-visible,.nav button:focus-visible,.nav select:focus-visible{
  outline:2px solid var(--s1);outline-offset:2px}
.verdict{background:var(--raised);border:1px solid var(--line);
  border-left:3px solid var(--red);border-radius:11px;padding:14px 18px;margin:0 0 16px;
  font-size:14.5px;display:flex;gap:18px;align-items:center;justify-content:space-between}
.verdict p{margin:0;max-width:none}
.verdict b{color:var(--ink);font-weight:700}
.verdict .score{font-weight:900;font-size:26px;font-style:italic;color:var(--red);
  white-space:nowrap;line-height:1}
.verdict .score small{display:block;font-size:10px;font-style:normal;font-weight:700;
  letter-spacing:.14em;color:var(--ink2);text-transform:uppercase}
@media(max-width:620px){
  .verdict{flex-direction:column;align-items:flex-start;gap:10px}
  /* Sur telephone, les deux fleches et le menu des courses totalisent 424 px au
     minimum et debordaient de l'ecran. La barre prend toute la ligne et le menu
     se retrecit : min-width:0 est ce qui autorise un element flex a passer sous
     la largeur de son contenu. Mesure le 18/12/2026 : 25 px de debordement. */
  .nav{width:100%}
  .nav select{flex:1;min-width:0;max-width:none}
}
.expl rect.b{transform-box:fill-box;transform-origin:left center;
  animation:pousse .5s cubic-bezier(.22,1,.36,1) both}
@keyframes pousse{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@media(prefers-reduced-motion:reduce){.expl rect.b{animation:none}}

/* ---------------------------------------------------------- tuiles */
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:13px;
  margin:34px 0 8px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:14px;
  padding:17px 19px;position:relative;overflow:hidden}
.tile::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--red)}
.tile .k{font-size:11px;color:var(--ink2);text-transform:uppercase;letter-spacing:.13em;
  font-weight:700}
.tile .v{font-size:33px;font-weight:900;letter-spacing:-.03em;margin:4px 0 2px;
  font-variant-numeric:tabular-nums;font-style:italic}
.tile .n{font-size:12.5px;color:var(--ink2);line-height:1.5}

/* ---------------------------------------------------------- sections */
section{padding:56px 0 10px}
.num{display:inline-block;font-size:12px;font-weight:900;color:var(--red);
  letter-spacing:.2em;margin-bottom:6px}
h2{font-size:clamp(23px,3.4vw,32px);margin:0 0 12px;font-weight:900;letter-spacing:-.02em;
  text-transform:uppercase;font-style:italic}
h3{font-size:17.5px;margin:0 0 10px;font-weight:700;line-height:1.35}
p{margin:0 0 14px;max-width:74ch}
.chart{background:var(--surface);border:1px solid var(--line);border-radius:16px;
  padding:26px 28px 24px;margin:20px 0 30px}
.what{color:var(--ink2);font-size:14.5px;margin-bottom:20px;max-width:80ch}
.note{background:var(--raised);border-radius:11px;padding:15px 18px;margin:20px 0 0;
  font-size:14.5px;border-left:3px solid var(--red)}
.note+.note{margin-top:11px}
.note .lab{display:block;font-size:11px;font-weight:700;letter-spacing:.15em;
  text-transform:uppercase;color:var(--red);margin-bottom:6px}
.note p{margin:0;max-width:none}
.note b{font-weight:700;color:var(--ink)}
.note code{font-size:12.5px}
.legend{display:flex;gap:18px;flex-wrap:wrap;align-items:center;margin:0 0 18px;
  font-size:13px;color:var(--ink2)}
.legend i{width:11px;height:11px;border-radius:3px;display:inline-block;margin-right:6px;
  vertical-align:-1px}
svg{display:block;width:100%;height:auto;overflow:visible}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
/* Sur telephone, les cinq tableaux sont plus larges que l'ecran et entrainaient
   TOUTE la page en defilement lateral : 481 px de contenu pour 375 px de vue,
   mesure le 18/12/2026 dans une iframe de 390 px. Chaque tableau defile
   desormais pour lui seul, et la page reste droite. */
@media(max-width:760px){
  table{display:block;overflow-x:auto;-webkit-overflow-scrolling:touch}
  th,td{white-space:nowrap}
}
th{text-align:left;font-weight:700;color:var(--ink2);font-size:11px;
  text-transform:uppercase;letter-spacing:.1em;padding:0 10px 10px 0}
td{padding:10px 10px 10px 0;border-top:1px solid var(--grid)}
td.r,th.r{text-align:right}
td.ok{color:#4fd466}
td.pire{color:#ff8f90}
@media(prefers-color-scheme:light){
  :root:where(:not([data-theme="dark"])) td.ok{color:#077a19}
  :root:where(:not([data-theme="dark"])) td.pire{color:#b32324}
}
tr.here{background:color-mix(in srgb,var(--red) 11%,transparent)}
tr.here td{font-weight:700}
.tag{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.07em;
  text-transform:uppercase;padding:2px 8px;border-radius:20px;white-space:nowrap}
.tag.pire{background:rgba(220,60,61,.17);color:#ff8f90}
.tag.bruit{background:rgba(255,255,255,.07);color:var(--ink2)}
.tag.ok{background:rgba(10,172,35,.17);color:#4fd466}
@media (prefers-color-scheme:light){
  :root:where(:not([data-theme="dark"])) .tag.pire{color:#b32324}
  :root:where(:not([data-theme="dark"])) .tag.ok{color:#077a19}
}
ul{max-width:74ch;padding-left:20px}
li{margin-bottom:11px}
/* ---------------------------------------------------- sommaire flottant */
.sob{position:fixed;right:18px;bottom:18px;z-index:42;width:48px;height:48px;
  border-radius:50%;border:1px solid var(--line);background:var(--raised);
  color:var(--ink);cursor:pointer;display:grid;place-items:center;padding:0;
  box-shadow:0 10px 30px rgba(0,0,0,.5);transition:background .15s,transform .15s}
.sob:hover{background:var(--surface);transform:translateY(-2px)}
.lgb{position:fixed;right:76px;bottom:18px;z-index:42;height:48px;min-width:48px;
  padding:0 15px;border-radius:24px;border:1px solid var(--line);background:var(--raised);
  color:var(--ink);cursor:pointer;font:900 13px/1 inherit;letter-spacing:.08em;
  box-shadow:0 10px 30px rgba(0,0,0,.5);transition:background .15s,transform .15s}
.lgb:hover{background:var(--surface);transform:translateY(-2px)}
.sob span{display:block;width:18px;height:2px;background:currentColor;border-radius:2px;
  position:relative;transition:transform .18s,background .18s}
.sob span::before,.sob span::after{content:"";position:absolute;left:0;width:18px;height:2px;
  background:currentColor;border-radius:2px;transition:transform .18s}
.sob span::before{top:-6px}
.sob span::after{top:6px}
.sob[aria-expanded="true"] span{background:transparent}
.sob[aria-expanded="true"] span::before{transform:translateY(6px) rotate(45deg)}
.sob[aria-expanded="true"] span::after{transform:translateY(-6px) rotate(-45deg)}
.som{position:fixed;right:18px;bottom:76px;z-index:41;width:306px;
  max-height:min(62vh,520px);overflow-y:auto;background:var(--raised);
  border:1px solid var(--line);border-radius:14px;padding:8px;
  box-shadow:0 18px 50px rgba(0,0,0,.55);
  opacity:0;visibility:hidden;transform:translateY(8px);
  transition:opacity .16s,transform .16s,visibility .16s}
.som.on{opacity:1;visibility:visible;transform:none}
.som h3{margin:4px 10px 8px;font-size:11px;letter-spacing:.2em;color:var(--ink2);
  text-transform:uppercase;font-weight:900}
.som a{display:flex;gap:10px;align-items:baseline;padding:8px 10px;border-radius:9px;
  color:var(--ink);text-decoration:none;font-size:13.5px;line-height:1.35}
.som a:hover,.som a:focus-visible{background:var(--surface);outline:none}
.som a b{color:var(--red);font-size:11px;font-weight:900;min-width:17px;flex:none}
.som a.ici{background:var(--surface);box-shadow:inset 2px 0 0 var(--red)}
@media(max-width:420px){.som{left:18px;right:18px;width:auto}}

.tip{position:fixed;pointer-events:none;background:var(--raised);color:var(--ink);
  border:1px solid var(--line);border-radius:10px;padding:9px 12px;font-size:13px;
  box-shadow:0 10px 34px rgba(0,0,0,.45);opacity:0;transition:opacity .11s;z-index:30;
  max-width:280px;font-variant-numeric:tabular-nums;line-height:1.5}
.cell{cursor:default}
code{background:var(--raised);border:1px solid var(--line);border-radius:5px;
  padding:1px 6px;font-size:12.5px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}

/* ---------------------------------------------------------- animation */
.rv{opacity:0;transform:translateY(16px);transition:opacity .62s ease,transform .62s ease}
.rv.on{opacity:1;transform:none}
.draw{stroke-dasharray:var(--len);stroke-dashoffset:var(--len);
  transition:stroke-dashoffset 1.25s cubic-bezier(.3,.7,.3,1)}
.draw.on{stroke-dashoffset:0}
.pop{opacity:0;transform:scale(.4);transform-origin:center;transform-box:fill-box;
  transition:opacity .4s ease,transform .45s cubic-bezier(.2,1.5,.4,1)}
.pop.on{opacity:1;transform:none}
.grow{transform:scaleX(0);transform-origin:left center;transform-box:fill-box;
  transition:transform .9s cubic-bezier(.25,.8,.3,1)}
.grow.on{transform:none}
@media (prefers-reduced-motion:reduce){
  html{scroll-behavior:auto}
  .rv,.draw,.pop,.grow{transition:none;opacity:1;transform:none;stroke-dashoffset:0}
  .speed span{animation:none;opacity:0}
}
</style>
</head>
<body>

<div class="hero">
  <div class="speed" id="speed"></div>
  <svg class="car" viewBox="0 0 742 184" aria-hidden="true">
    <!-- Monoplace a effet de sol, de profil, a l'echelle 125 px = 1 m :
         empattement 3,44 m, pneus 0,72 m, aileron arriere a 0,95 m du sol,
         longueur hors tout 5,5 m. Sol a y=170. -->
    <g fill="var(--red)">
      <!-- aileron avant : plan principal, deux volets, derive, pylone -->
      <path d="M84 158 L176 152 L178 170 L86 172 Z"/>
      <path d="M92 146 L173 140 L175 155 L94 161 Z" opacity=".92"/>
      <path d="M100 134 L170 129 L172 143 L102 149 Z" opacity=".84"/>
      <path d="M166 127 L186 126 L188 170 L168 170 Z"/>
      <!-- nez : fin, et de l'air en dessous -->
      <path d="M138 124 C184 120 232 113 272 106 L298 102 L302 122 L278 126
               C232 134 184 139 140 140 Z"/>
      <!-- pontons et plancher -->
      <path d="M272 134 L336 121 C430 116 520 126 592 146 L668 154 L664 164
               L300 164 L266 150 Z" opacity=".72"/>
      <!-- monocoque, arceau, boite a air, capot moteur -->
      <path d="M270 132 L300 110 L320 106 L334 111 L376 109 C382 88 396 74 418 67
               L450 65 C480 80 520 95 560 102 C600 108 642 112 672 114 L684 116
               L686 130 L600 131 L400 132 L300 134 Z"/>
      <!-- diffuseur -->
      <path d="M614 160 L676 140 L688 154 L636 170 L616 168 Z" opacity=".6"/>
      <!-- aileron arriere : volet mobile, plan principal, support, derive -->
      <path d="M578 42 L716 38 L718 52 L580 56 Z"/>
      <path d="M582 60 L714 56 L716 72 L584 76 Z"/>
      <path d="M614 74 C618 88 612 98 602 108 L618 112 C630 100 636 88 632 72 Z" opacity=".85"/>
      <path d="M702 36 L722 36 L719 100 L701 100 Z"/>
      <!-- triangles de suspension -->
      <g stroke="var(--red)" stroke-width="5" stroke-linecap="round" fill="none">
        <path d="M276 136 L206 126 M288 152 L206 132 M586 124 L636 124 M598 150 L636 130"/>
      </g>
    </g>
    <!-- creux du cockpit et entree d'air du ponton -->
    <g fill="var(--plane)">
      <path d="M330 113 L372 111 L370 120 L332 122 Z" opacity=".38"/>
      <path d="M326 124 L360 118 L362 132 L328 138 Z" opacity=".4"/>
    </g>
    <!-- halo et casque du pilote -->
    <path d="M324 110 C322 89 341 74 362 74 C382 74 393 86 395 99" fill="none"
      stroke="var(--ink)" stroke-width="8" stroke-linecap="round" opacity=".5"/>
    <circle cx="359" cy="96" r="13" fill="var(--ink)" opacity=".45"/>
    <!-- pneus, flancs et jantes -->
    <g fill="var(--ink)">
      <circle cx="206" cy="126" r="44" opacity=".5"/><circle cx="636" cy="124" r="46" opacity=".5"/>
      <circle cx="206" cy="126" r="36" opacity=".18"/><circle cx="636" cy="124" r="38" opacity=".18"/>
    </g>
    <g fill="var(--plane)">
      <circle cx="206" cy="126" r="23"/><circle cx="636" cy="124" r="24"/>
    </g>
    <g fill="var(--ink)" opacity=".4">
      <circle cx="206" cy="126" r="7"/><circle cx="636" cy="124" r="7"/>
    </g>
  </svg>
  <div class="wrap" style="position:relative">
    <div class="kicker" id="kicker"></div>
    <h1 id="h1"></h1>
    <p class="lede" id="lede"></p>
    <div class="tiles" id="tiles"></div>
  </div>
</div>
<div class="flag"></div>

<div class="wrap"><div id="app"></div></div>

<nav class="som" id="som" aria-labelledby="somT" hidden>
  <h3 id="somT"></h3>
  <div id="somL"></div>
</nav>
<button class="lgb" id="lgb"></button>
<button class="sob" id="sob" aria-expanded="false" aria-controls="som"><span></span></button>
<div class="tip" id="tip"></div>

<script type="application/json" id="donnees">__DONNEES__</script>
<script>
const D = JSON.parse(document.getElementById("donnees").textContent);
const tip = document.getElementById("tip");
const SVG = "http://www.w3.org/2000/svg";

/* ------------------------------------------------------------------ langue
   La page existe en francais et en anglais. La langue d'ouverture est celle du
   navigateur du visiteur, et son choix explicite la remplace ensuite. Le
   separateur decimal suit la langue : 0,9521 en francais, 0.9521 en anglais.
   localStorage leve une exception dans certains contextes locaux : on ne laisse
   jamais ca casser la page. */
/* Les libelles courts des graphiques, de l'explorateur et de l'en-tete. Les
   textes longs des sections vivent dans sectionsFR() et sectionsEN(). */
const DICT = {
  fr: {
    sommaire: "Sommaire", sommaire_ouvrir: "Ouvrir le sommaire",
    langue_bouton: "EN", langue_titre: "Read this page in English",
    kicker: "Saisons 2018 à 2025 &middot; XGBoost",
    titre: "Prédiction du<br><em>champion</em> de Formule 1",
    lede: "Ce que le modèle fait, ce qu'il ne fait pas, et jusqu'où il serait possible " +
          "d'aller. Chaque chiffre de cette page sort d'une exécution du code.",
    g_auc: "AUC du modèle, de la grille de départ et de l'oracle, par saison",
    g_vars: "Part de chaque variable dans la décision du modèle",
    g_appr: "AUC sur l'entraînement et sur le test, par saison",
    g_courbe: "AUC sur 2025 selon le nombre de saisons apprises",
    g_traj: "Probabilité donnée au vrai champion, par saison et par moment",
    g_cplx: "AUC et précision moyenne de chaque référence, saisons 2021 à 2024",
    g_fonte: "Écart de précision moyenne entre la régression logistique et XGBoost",
    l_grille: "grille", l_grille_seule: "grille de départ seule",
    l_oracle: "oracle qui connaît la hiérarchie réelle de la saison",
    l_modele: "le modèle",
    l_test: "sur la saison testée, ce qui compte",
    l_train: "sur les saisons apprises par cœur",
    ax_saisons: "nombre de saisons données au modèle pour apprendre",
    ax_cplx_g: "AUC (classer tout le monde)",
    ax_cplx_d: "Précision moyenne (le haut du classement)",
    ax_fonte: "saison testée, et nombre de saisons disponibles pour apprendre",
    m0: "avant la saison", m6: "après 6 courses", m12: "après 12 courses",
    m18: "après 18 courses",
    m0c: "avant la saison", m6c: "après 6", m12c: "après 12", m18c: "après 18",
    log_devant: "la régression logistique est devant de ",
    xgb_devant: "XGBoost est devant de ",
    de_precision: " de précision moyenne",
    ex_choisir: "Choisir le Grand Prix", ex_manche: "Manche ",
    ex_designait: "Le modèle désignait <b>", ex_podium: "Le podium a été <b>",
    ex_introuvable: "Podium introuvable dans les données. ",
    ex_trouves: "trouvés", ex_parti: "Parti ", ex_stands: "depuis les stands",
    tb_ecart_graines: "écart-type entre graines ", tb_precision: "précision moyenne ",
    tb_podiums: " podiums trouvés sur ", tb_surprises: " des podiums sont partis au-delà de P5",
    tb_casse: " du top 3 de la grille a abandonné",
    tb_oracle: "Il ne bat même pas la grille du samedi.",
    tb_annonce: "Le modèle annonce <b>", tb_a: "</b> à ",
    tb_champion: "Champion réel : <b>", tb_bonsens: "Réponse de bon sens : ",
    tb_proba_vrai: "Probabilité donnée au vrai champion : ",
    tb_graines: "Même favori sur ", tb_graines2: " graines sur 5",
    ex_aria: "Probabilité de podium prédite pour chacun des ",
    ex_aria2: " pilotes engagés", ex_axe: "CHANCE DE PODIUM VUE PAR LE MODÈLE",
    ex_abandon: "a abandonné", ex_arrive: "arrivé ", ex_pour: " pour ",
    ex_point: " point", ex_apres: "Après les qualifications : <b>",
    ex_avant: "Avant le week-end : ", ex_change: "Ce que le samedi a changé : ",
    ex_saison: "Choisir la saison", ex_couru: "Couru à ", ex_arrivee: "ARRIVÉE",
    ax_contre: "contre la grille", ax_grille_2025: "grille de départ seule",
    ax_egalite: "égalité", tb_part: " de la décision du modèle",
    tb_connue: "Connue : ", tb_shap: "Valeur SHAP moyenne ",
    tb_shap2: " selon la graine)", tb_ecart_et: "Écart entraînement moins test : ",
    tb_apprises: " saisons apprises (", tb_lignes: " lignes)",
    tb_arbres: " arbres retenus sur 300 possibles", lb_ecart: "écart ",
    lb_apprises: " saisons apprises",
    doc_titre: "Prédiction du champion de Formule 1 : résultats",
    tb_depuis: " (depuis ", tb_lignes_tr: " lignes d'entraînement",
    tb_auc2025: "AUC sur 2025 : ", tb_graine: " selon la graine)",
    tb_saison: "saison ", tb_apprises2: " saisons apprises"
  },
  en: {
    sommaire: "Contents", sommaire_ouvrir: "Open the contents",
    langue_bouton: "FR", langue_titre: "Lire cette page en français",
    kicker: "Seasons 2018 to 2025 &middot; XGBoost",
    titre: "Formula 1<br><em>championship</em> prediction",
    lede: "What the model does, what it does not do, and how far it could go. Every number " +
          "on this page comes out of a run of the code.",
    g_auc: "AUC of the model, the starting grid and the oracle, by season",
    g_vars: "Share of each feature in the model's decision",
    g_appr: "AUC on training and on test, by season",
    g_courbe: "AUC on 2025 by number of seasons learned",
    g_traj: "Probability given to the true champion, by season and by moment",
    g_cplx: "AUC and average precision of each benchmark, seasons 2021 to 2024",
    g_fonte: "Average-precision margin between the logistic regression and XGBoost",
    l_grille: "grid", l_grille_seule: "starting grid alone",
    l_oracle: "oracle that knows the real hierarchy of the season",
    l_modele: "the model",
    l_test: "on the test season, which is what counts",
    l_train: "on the seasons learned by heart",
    ax_saisons: "seasons given to the model to learn from",
    ax_cplx_g: "AUC (ranking the whole field)",
    ax_cplx_d: "Average precision (the sharp end)",
    ax_fonte: "test season, and seasons available to learn from",
    m0: "before the season", m6: "after 6 races", m12: "after 12 races",
    m18: "after 18 races",
    m0c: "before", m6c: "after 6", m12c: "after 12", m18c: "after 18",
    log_devant: "the logistic regression leads by ",
    xgb_devant: "XGBoost leads by ",
    de_precision: " of average precision",
    ex_choisir: "Pick the Grand Prix", ex_manche: "Round ",
    ex_designait: "The model picked <b>", ex_podium: "The podium was <b>",
    ex_introuvable: "Podium missing from the data. ",
    ex_trouves: "found", ex_parti: "Started ", ex_stands: "from the pit lane",
    tb_ecart_graines: "standard deviation across seeds ", tb_precision: "average precision ",
    tb_podiums: " podiums found out of ", tb_surprises: " of podiums came from outside the top 5",
    tb_casse: " of the grid's top 3 retired",
    tb_oracle: "It fails to beat even the Saturday grid.",
    tb_annonce: "The model calls <b>", tb_a: "</b> at ",
    tb_champion: "Actual champion: <b>", tb_bonsens: "Common-sense answer: ",
    tb_proba_vrai: "Probability given to the true champion: ",
    tb_graines: "Same favourite on ", tb_graines2: " seeds out of 5",
    ex_aria: "Predicted podium probability for each of the ",
    ex_aria2: " drivers entered", ex_axe: "PODIUM CHANCE AS THE MODEL SEES IT",
    ex_abandon: "retired", ex_arrive: "finished P", ex_pour: " for ",
    ex_point: " point", ex_apres: "After qualifying: <b>",
    ex_avant: "Before the weekend: ", ex_change: "What Saturday changed: ",
    ex_saison: "Pick the season", ex_couru: "Held at ", ex_arrivee: "FINISH",
    ax_contre: "vs the grid", ax_grille_2025: "starting grid alone",
    ax_egalite: "level", tb_part: " of the model's decision",
    tb_connue: "Known: ", tb_shap: "Mean SHAP value ",
    tb_shap2: " across seeds)", tb_ecart_et: "Train minus test gap: ",
    tb_apprises: " seasons learned (", tb_lignes: " rows)",
    tb_arbres: " trees kept out of 300 allowed", lb_ecart: "gap ",
    lb_apprises: " seasons learned",
    doc_titre: "Formula 1 championship prediction: results",
    tb_depuis: " (from ", tb_lignes_tr: " training rows",
    tb_auc2025: "AUC on 2025: ", tb_graine: " across seeds)",
    tb_saison: "season ", tb_apprises2: " seasons learned"
  }
};

function langueMemorisee() {
  try { return localStorage.getItem("f1lang"); } catch (e) { return null; }
}
function memoriseLangue(v) {
  try { localStorage.setItem("f1lang", v); } catch (e) { /* sans effet */ }
}
let LANG = (langueMemorisee()
            || (navigator.language || "en")).slice(0, 2).toLowerCase() === "fr" ? "fr" : "en";
const T = c => (DICT[LANG] && DICT[LANG][c] !== undefined) ? DICT[LANG][c] : c;
const dec = s => LANG === "fr" ? s : s.replace(",", ".");

const pct = (v, d = 0) => dec((v * 100).toFixed(d).replace(".", ",")) + (LANG === "fr" ? " %" : "%");
const n3 = v => dec(v.toFixed(3).replace(".", ","));
const n4 = v => dec(v.toFixed(4).replace(".", ","));
const n1 = v => dec(v.toFixed(1).replace(".", ","));
// Francais : espace fine insecable. Anglais : virgule des milliers.
const milliers = v => String(v).replace(/\B(?=(\d{3})+(?!\d))/g,
                                       LANG === "fr" ? "\u202f" : ",");
// Le nombre de saisons etait ecrit a la main : "sept" pour 2018-2025, qui en fait
// huit, et le README disait "eight". Il se calcule desormais depuis les donnees.
const MOTS = {
  fr: ["zéro", "une", "deux", "trois", "quatre", "cinq", "six", "sept",
       "huit", "neuf", "dix", "onze", "douze"],
  en: ["zero", "one", "two", "three", "four", "five", "six", "seven",
       "eight", "nine", "ten", "eleven", "twelve"]
};
const motF = v => MOTS[LANG][v] || String(v);
const n2 = v => dec(v.toFixed(2).replace(".", ","));
const sgn = (v, d = 4) =>
  (v >= 0 ? "+" : "\u2212") + dec(Math.abs(v).toFixed(d).replace(".", ","));
// Afficher 100 % serait promettre une certitude que la simulation n'a pas.
const proba = v => v >= 0.9995
  ? (LANG === "fr" ? "> 99,9 %" : "> 99.9%")
  : dec((v * 100).toFixed(1).replace(".", ",")) + (LANG === "fr" ? " %" : "%");
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const mk = (p, t, a = {}) => {
  const e = document.createElementNS(SVG, t);
  for (const k in a) e.setAttribute(k, a[k]);
  p.appendChild(e); return e;
};
const doux = matchMedia("(prefers-reduced-motion: reduce)").matches;

function hover(el, html) {
  el.addEventListener("pointerenter", () => { tip.innerHTML = html; tip.style.opacity = 1; });
  el.addEventListener("pointermove", e => {
    tip.style.left = Math.min(e.clientX + 15, innerWidth - 292) + "px";
    tip.style.top = Math.min(e.clientY + 18, innerHeight - 150) + "px";
  });
  el.addEventListener("pointerleave", () => { tip.style.opacity = 0; });
}

/* reveler au defilement, avec un leger decalage entre les elements */
const obs = new IntersectionObserver(es => es.forEach(e => {
  if (!e.isIntersecting) return;
  const k = +(e.target.dataset.k || 0);
  setTimeout(() => e.target.classList.add("on"), doux ? 0 : k * 55);
  obs.unobserve(e.target);
}), { threshold: 0, rootMargin: "0px 0px -60px 0px" });
const anim = (el, k = 0) => { el.dataset.k = k; obs.observe(el); return el; };
function tracer(path) {           // prepare une ligne qui se dessine
  try { path.style.setProperty("--len", path.getTotalLength()); } catch (e) {}
  path.classList.add("draw"); return path;
}

/* traits de vitesse de l'en-tete */
if (!doux) {
  const s = document.getElementById("speed");
  for (let i = 0; i < 16; i++) {
    const e = document.createElement("span");
    e.style.top = (4 + Math.random() * 92) + "%";
    e.style.width = (70 + Math.random() * 230) + "px";
    e.style.animationDelay = (-Math.random() * 2.6) + "s";
    e.style.animationDuration = (1.7 + Math.random() * 1.9) + "s";
    s.appendChild(e);
  }
}

/* -------------------------------------------------- tuiles animees */
const t = D.titre, p = D.pooled;
function rendreTuiles() {
  const tuiles = LANG === "fr" ? [
    ["AUC podium 2025", n4(D.test_2025.modele),
      `la grille de départ seule fait ${n4(D.test_2025.grille)}`],
    ["Gain contre la grille", sgn(p.gap_mean),
      `sur ${p.races} courses, intervalle à 95 % de ${sgn(p.interval[0])} à ` +
      `${sgn(p.interval[1])}, ` +
      (p.excludes_zero ? "<b>il exclut zéro</b>" : "il contient zéro")],
    ["Champion trouvé", `${t.modele}/${t.cas}`,
      `le simple bon sens en trouve ${t.naif}, un oracle ${t.oracle}`],
    ["Brier sur le titre", n3(t.brier_modele),
      `bon sens ${n3(t.brier_naif)}, plafond ${n3(t.brier_oracle)} (bas = mieux)`],
  ] : [
    ["2025 podium AUC", n4(D.test_2025.modele),
      `the starting grid alone reaches ${n4(D.test_2025.grille)}`],
    ["Gain over the grid", sgn(p.gap_mean),
      `over ${p.races} races, 95% interval from ${sgn(p.interval[0])} to ` +
      `${sgn(p.interval[1])}, ` +
      (p.excludes_zero ? "<b>it excludes zero</b>" : "it contains zero")],
    ["Champion called", `${t.modele}/${t.cas}`,
      `plain common sense gets ${t.naif}, an oracle ${t.oracle}`],
    ["Brier on the title", n3(t.brier_modele),
      `common sense ${n3(t.brier_naif)}, ceiling ${n3(t.brier_oracle)} (lower is better)`],
  ];
  document.getElementById("tiles").innerHTML = tuiles.map(([k, v, n], i) =>
    `<div class="tile rv" data-k="${i}"><div class="k">${k}</div>
     <div class="v">${v}</div><div class="n">${n}</div></div>`).join("");
  document.querySelectorAll(".tile.rv").forEach((e, i) => anim(e, i));
}

/* ======================================================= 1. PODIUM */
function chartPodium(host) {
  const W = 980, rowH = 62, padL = 62, padR = 168, H = D.podium.length * rowH + 54;
  const svg = mk(host, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": T("g_auc") });
  // Bornes choisies pour la lisibilite, mais ELARGIES si une donnee sort du cadre :
  // une borne figee a deja coupe un point quand les chiffres ont bouge.
  const vs = D.podium.flatMap(s => [s.modele, s.grille, s.oracle]);
  const lo = Math.min(0.885, Math.min(...vs) - 0.005);
  const hi = Math.max(0.962, Math.max(...vs) + 0.005);
  const x = v => padL + (v - lo) / (hi - lo) * (W - padL - padR);
  for (let v = 0.89; v <= 0.961; v += 0.02) {
    mk(svg, "line", { x1: x(v), x2: x(v), y1: 26, y2: H - 24, stroke: css("--grid"), "stroke-width": 1 });
    mk(svg, "text", { x: x(v), y: 14, "text-anchor": "middle", fill: css("--ink2"),
      "font-size": 12 }).textContent = n3(v);
  }
  D.podium.forEach((r, i) => {
    const y = 44 + i * rowH;
    mk(svg, "text", { x: 0, y: y + 5, fill: css("--ink"), "font-size": 15,
      "font-weight": 700 }).textContent = r.saison;
    anim(tracer(mk(svg, "line", { x1: x(r.grille), x2: x(r.modele), y1: y, y2: y,
      stroke: css("--axis"), "stroke-width": 3, "stroke-linecap": "round" })), i);
    [["grille", r.grille, css("--s2"), T("l_grille_seule")],
     ["oracle", r.oracle, css("--ink2"), T("l_oracle")],
     ["modele", r.modele, css("--s1"), T("l_modele")]
    ].forEach(([k, v, col, nom], j) => {
      const c = mk(svg, "circle", { cx: x(v), cy: y, r: k === "oracle" ? 5 : 8,
        fill: k === "oracle" ? css("--surface") : col,
        stroke: k === "oracle" ? col : css("--surface"), "stroke-width": 2.5, class: "cell pop" });
      anim(c, i * 3 + j);
      hover(c, `<b>${r.saison}, ${nom}</b><br>AUC ${n4(v)}` +
        (k === "modele" ? `<br>${T("tb_ecart_graines")}${n4(r.ecart_type_graines)}` +
          `<br>${T("tb_precision")}${n3(r.precision_moyenne)}` +
          `<br>${r.podiums}${T("tb_podiums")}${r.podiums_total}` : "") +
        (k === "grille" ? `<br>${pct(r.surprises)}${T("tb_surprises")}` +
          `<br>${pct(r.casse)}${T("tb_casse")}` : "") +
        (k === "oracle" ? `<br>${T("tb_oracle")}` : ""));
    });
    const g = anim(mk(svg, "g", { class: "rv" }), i);
    mk(g, "text", { x: x(r.modele) + 16, y: y + 5, fill: css("--s1"), "font-size": 14,
      "font-weight": 700 }).textContent = sgn(r.modele - r.grille);
    mk(g, "text", { x: x(r.modele) + 74, y: y + 5, fill: css("--ink2"),
      "font-size": 12 }).textContent = T("ax_contre");
  });
}

/* ================================================ 2. VARIABLES (SHAP) */
function chartVars(host) {
  const vs = D.variables, W = 980, rowH = 42, padL = 232, padR = 112;
  const H = vs.length * rowH + 18;
  const svg = mk(host, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": T("g_vars") });
  const max = Math.max(...vs.map(v => v.part));
  const lg = W - padL - padR;
  vs.forEach((v, i) => {
    const y = 9 + i * rowH, sam = v.connue.includes("samedi");
    const col = sam ? css("--s2") : css("--s1");
    mk(svg, "text", { x: padL - 14, y: y + 21, "text-anchor": "end", fill: css("--ink"),
      "font-size": 14, "font-weight": sam ? 700 : 400 }).textContent = LIB(v.nom);
    mk(svg, "rect", { x: padL, y: y + 7, width: lg, height: 19, rx: 5,
      fill: css("--grid"), opacity: .55 });
    const b = mk(svg, "rect", { x: padL, y: y + 7, width: Math.max(v.part / max * lg, 2),
      height: 19, rx: 5, fill: col, class: "cell grow" });
    anim(b, i);
    const lab = anim(mk(svg, "text", { x: padL + v.part / max * lg + 12, y: y + 22,
      fill: col, "font-size": 14, "font-weight": 700, class: "rv" }), i);
    lab.textContent = pct(v.part, 1);
    hover(b, `<b>${LIB(v.nom)}</b><br>${pct(v.part, 1)}${T("tb_part")}` +
      `<br>${T("tb_connue")}${LIB(v.connue)}` +
      `<br>${T("tb_shap")}${v.shap.toFixed(4)} (&plusmn; ${v.ecart_type.toFixed(4)}${T("tb_shap2")}`);
  });
}

/* ========================================== 3. SURAPPRENTISSAGE */
function chartAppr(host) {
  const a = D.apprentissage, W = 980, rowH = 60, padL = 60, padR = 196;
  const H = a.length * rowH + 52;
  const svg = mk(host, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": T("g_appr") });
  // Bornes choisies pour la lisibilite, mais ELARGIES si une donnee sort du cadre :
  // une borne figee a deja coupe un point quand les chiffres ont bouge.
  const vs = a.flatMap(r => [r.test, r.entrainement]);
  const lo = Math.min(0.92, Math.min(...vs) - 0.005);
  const hi = Math.max(0.995, Math.max(...vs) + 0.005);
  const x = v => padL + (v - lo) / (hi - lo) * (W - padL - padR);
  for (let v = 0.92; v <= 0.991; v += 0.02) {
    mk(svg, "line", { x1: x(v), x2: x(v), y1: 26, y2: H - 26, stroke: css("--grid"), "stroke-width": 1 });
    mk(svg, "text", { x: x(v), y: 14, "text-anchor": "middle", fill: css("--ink2"),
      "font-size": 12 }).textContent = n3(v);
  }
  a.forEach((r, i) => {
    const y = 44 + i * rowH;
    mk(svg, "text", { x: 0, y: y + 5, fill: css("--ink"), "font-size": 15,
      "font-weight": 700 }).textContent = r.saison;
    anim(tracer(mk(svg, "line", { x1: x(r.test), x2: x(r.entrainement), y1: y, y2: y,
      stroke: css("--bad"), "stroke-width": 3, "stroke-linecap": "round", opacity: .55 })), i);
    [[r.test, css("--s1"), T("l_test")],
     [r.entrainement, css("--bad"), T("l_train")]
    ].forEach(([v, col, nom], j) => {
      const c = anim(mk(svg, "circle", { cx: x(v), cy: y, r: 8, fill: col,
        stroke: css("--surface"), "stroke-width": 2.5, class: "cell pop" }), i * 2 + j);
      hover(c, `<b>${r.saison}, ${nom}</b><br>AUC ${n4(v)}` +
        `<br>${T("tb_ecart_et")}${sgn(r.ecart)}` +
        `<br>${r.saisons_apprises}${T("tb_apprises")}${r.lignes_apprises}${T("tb_lignes")}` +
        `<br>${n1(r.arbres)}${T("tb_arbres")}`);
    });
    const g = anim(mk(svg, "g", { class: "rv" }), i);
    mk(g, "text", { x: x(r.entrainement) + 16, y: y + 1, fill: css("--bad"), "font-size": 13.5,
      "font-weight": 700 }).textContent = T("lb_ecart") + sgn(r.ecart);
    mk(g, "text", { x: x(r.entrainement) + 16, y: y + 17, fill: css("--ink2"),
      "font-size": 11.5 }).textContent = r.saisons_apprises + T("lb_apprises");
  });
}

function chartCourbe(host) {
  const c = [...D.courbe].sort((a, b) => a.saisons - b.saisons);
  const W = 980, H = 352, padL = 64, padB = 90, padT = 24, padR = 36;
  const svg = mk(host, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": T("g_courbe") });
  // Bornes choisies pour la lisibilite, mais ELARGIES si une donnee sort du cadre :
  // une borne figee a deja coupe un point quand les chiffres ont bouge.
  const vs = c.map(r => r.auc_2025).concat(D.grille_2025);
  const lo = Math.min(0.925, Math.min(...vs) - 0.004);
  const hi = Math.max(0.955, Math.max(...vs) + 0.004);
  const x = i => padL + i / (c.length - 1) * (W - padL - padR);
  const y = v => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);
  for (let v = 0.93; v <= 0.9551; v += 0.01) {
    mk(svg, "line", { x1: padL, x2: W - padR, y1: y(v), y2: y(v),
      stroke: css("--grid"), "stroke-width": 1 });
    mk(svg, "text", { x: padL - 12, y: y(v) + 4, "text-anchor": "end", fill: css("--ink2"),
      "font-size": 12 }).textContent = n3(v);
  }
  const gy = y(D.grille_2025);
  mk(svg, "line", { x1: padL, x2: W - padR, y1: gy, y2: gy, stroke: css("--s2"),
    "stroke-width": 2, "stroke-dasharray": "7 5" });
  mk(svg, "text", { x: W - padR, y: gy - 10, "text-anchor": "end", fill: css("--s2"),
    "font-size": 12.5, "font-weight": 700 })
    .textContent = `${T("ax_grille_2025")} (${n4(D.grille_2025)})`;
  anim(tracer(mk(svg, "polyline", { points: c.map((r, i) => `${x(i)},${y(r.auc_2025)}`).join(" "),
    fill: "none", stroke: css("--s1"), "stroke-width": 3, "stroke-linejoin": "round" })), 0);
  const base = H - padB;
  c.forEach((r, i) => {
    mk(svg, "line", { x1: x(i), x2: x(i), y1: y(r.auc_2025) + 12, y2: base + 8,
      stroke: css("--grid"), "stroke-width": 1 });
    const o = anim(mk(svg, "circle", { cx: x(i), cy: y(r.auc_2025), r: 7, fill: css("--s1"),
      stroke: css("--surface"), "stroke-width": 2.5, class: "cell pop" }), i + 1);
    hover(o, `<b>${r.saisons}${T("tb_apprises2")}</b>` +
      `${T("tb_depuis")}${r.depuis})<br>${r.lignes}${T("tb_lignes_tr")}` +
      `<br>${T("tb_auc2025")}${n4(r.auc_2025)} (&plusmn; ${n4(r.ecart_type)}${T("tb_graine")}`);
    mk(svg, "text", { x: x(i), y: base + 30, "text-anchor": "middle", fill: css("--ink"),
      "font-size": 14, "font-weight": 700 }).textContent = r.saisons;
    mk(svg, "text", { x: x(i), y: base + 48, "text-anchor": "middle", fill: css("--ink2"),
      "font-size": 11.5 }).textContent = r.lignes + " lignes";
  });
  mk(svg, "text", { x: (padL + W - padR) / 2, y: H - 6, "text-anchor": "middle",
    fill: css("--ink2"), "font-size": 12.5 })
    .textContent = T("ax_saisons");
}

/* ============================================ 4. LES 20 CAS DU TITRE */
function chartCas(host) {
  const moments = [0, 6, 12, 18];
  const noms = [T("m0"), T("m6"), T("m12"), T("m18")];
  const saisons = [...new Set(D.cas.map(c => c.saison))].sort((a, b) => b - a);
  const W = 980, cw = 212, ch = 68, padL = 54, H = saisons.length * ch + 40;
  const svg = mk(host, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Les ${D.titre.cas} prévisions de champion, justes ou fausses` });
  noms.forEach((n, j) => mk(svg, "text", { x: padL + j * cw + (cw - 10) / 2, y: 13,
    "text-anchor": "middle", fill: css("--ink2"), "font-size": 12.5 }).textContent = n);
  saisons.forEach((s, i) => {
    const y = 26 + i * ch;
    mk(svg, "text", { x: 0, y: y + ch / 2, fill: css("--ink"), "font-size": 15, "font-weight": 700,
      "dominant-baseline": "middle" }).textContent = s;
    moments.forEach((m, j) => {
      const c = D.cas.find(k => k.saison === s && k.apres === m);
      const juste = c.predit === c.champion, X = padL + j * cw;
      const g = anim(mk(svg, "g", { class: "cell pop" }), i * 4 + j);
      mk(g, "rect", { x: X, y: y + 5, width: cw - 12, height: ch - 16, rx: 10,
        fill: juste ? css("--good") : css("--bad") });
      if (c.predit !== c.naif)
        mk(g, "rect", { x: X, y: y + 5, width: cw - 12, height: ch - 16, rx: 10,
          fill: "none", stroke: css("--ink"), "stroke-width": 3 });
      mk(g, "text", { x: X + (cw - 12) / 2, y: y + 30, "text-anchor": "middle", fill: "#fff",
        "font-size": 17, "font-weight": 900, "font-style": "italic" }).textContent = c.predit;
      mk(g, "text", { x: X + (cw - 12) / 2, y: y + 47, "text-anchor": "middle", fill: "#fff",
        "font-size": 12.5, opacity: .9 }).textContent = proba(c.proba);
      hover(g, `<b>${s}, ${noms[j]}</b><br>${T("tb_annonce")}${c.predit}${T("tb_a")}` +
        `${proba(c.proba)}<br>${T("tb_champion")}${c.champion}</b>` +
        `<br>${T("tb_bonsens")}${c.naif}` +
        `<br>${T("tb_proba_vrai")}${proba(c.proba_champion)}` +
        `<br>${T("tb_graines")}${c.accord_graines}${T("tb_graines2")}`);
    });
  });
}

/* ================================== 5. TRAJECTOIRES */
function chartTraj(host) {
  const saisons = [...new Set(D.cas.map(c => c.saison))].sort();
  const cols = ["--s1", "--s2", "--s3", "--s4", "--s5"];
  const W = 980, H = 348, padL = 60, padB = 54, padT = 20, padR = 132;
  const svg = mk(host, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": T("g_traj") });
  const x = m => padL + m / 18 * (W - padL - padR);
  const y = v => padT + (1 - v) * (H - padT - padB);
  [0, .25, .5, .75, 1].forEach(v => {
    mk(svg, "line", { x1: padL, x2: W - padR, y1: y(v), y2: y(v),
      stroke: css("--grid"), "stroke-width": 1 });
    mk(svg, "text", { x: padL - 12, y: y(v) + 4, "text-anchor": "end", fill: css("--ink2"),
      "font-size": 12 }).textContent = pct(v);
  });
  [T("m0c"), T("m6c"), T("m12c"), T("m18c")].forEach((n, i) =>
    mk(svg, "text", { x: x([0, 6, 12, 18][i]), y: H - padB + 28, "text-anchor": "middle",
      fill: css("--ink2"), "font-size": 12.5 }).textContent = n);
  const fins = [];
  saisons.forEach((s, i) => {
    const col = css(cols[i]);
    const pts = D.cas.filter(c => c.saison === s).sort((a, b) => a.apres - b.apres);
    anim(tracer(mk(svg, "polyline", {
      points: pts.map(c => `${x(c.apres)},${y(c.proba_champion)}`).join(" "),
      fill: "none", stroke: col, "stroke-width": 3, "stroke-linejoin": "round" })), i);
    pts.forEach((c, j) => {
      const o = anim(mk(svg, "circle", { cx: x(c.apres), cy: y(c.proba_champion), r: 7, fill: col,
        stroke: css("--surface"), "stroke-width": 2.5, class: "cell pop" }), i * 4 + j);
      hover(o, `<b>${s} : ${c.champion} a été champion</b><br>Le modèle lui donnait ` +
        `${proba(c.proba_champion)}<br>Son favori était ${c.predit} à ${proba(c.proba)}`);
    });
    fins.push({ s, col, cy: y(pts[pts.length - 1].proba_champion), ch: pts[pts.length - 1].champion });
  });
  // deux saisons peuvent finir a la meme hauteur : on ecarte les etiquettes
  fins.sort((a, b) => a.cy - b.cy);
  for (let i = 1; i < fins.length; i++)
    if (fins[i].cy - fins[i - 1].cy < 18) fins[i].cy = fins[i - 1].cy + 18;
  fins.forEach((f, i) => {
    const g = anim(mk(svg, "g", { class: "rv" }), i);
    mk(g, "line", { x1: W - padR + 3, x2: W - padR + 11, y1: f.cy, y2: f.cy,
      stroke: f.col, "stroke-width": 3 });
    mk(g, "text", { x: W - padR + 17, y: f.cy + 5, fill: f.col, "font-size": 13.5,
      "font-weight": 700 }).textContent = `${f.s} (${f.ch})`;
  });
}

/* ============================= 6. XGBOOST MERITE-T-IL SA COMPLEXITE ? */
function chartComplexite(host) {
  const r = D.references.resume;
  const W = 980, rowH = 46, padT = 44, H = r.length * rowH + padT + 18;
  const svg = mk(host, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": T("g_cplx") });
  const lab = 268;
  // Deux panneaux cote a cote : jamais deux echelles sur le meme graphique.
  // Memes bornes qu'avant, mais elargies si une reference sort du cadre.
  const bornes = (k, a, b) => {
    const vs = r.map(v => v[k]);
    return [Math.min(a, Math.min(...vs) - 0.004), Math.max(b, Math.max(...vs) + 0.004)];
  };
  const [loA, hiA] = bornes("auc", 0.9075, 0.9375);
  const [loP, hiP] = bornes("precision_moyenne", 0.635, 0.715);
  const pans = [
    { t: T("ax_cplx_g"), k: "auc", x0: lab, x1: lab + 300,
      lo: loA, hi: hiA },
    { t: T("ax_cplx_d"), k: "precision_moyenne",
      x0: lab + 380, x1: W - 44, lo: loP, hi: hiP },
  ];
  const teinte = n => n.startsWith("logistique") ? css("--s3")
    : (n === "grille seule" ? css("--s2") : css("--s1"));
  const ref = r.find(v => v.variante === "XGBoost");
  pans.forEach(pa => {
    const x = v => pa.x0 + (v - pa.lo) / (pa.hi - pa.lo) * (pa.x1 - pa.x0);
    mk(svg, "text", { x: pa.x0, y: 14, fill: css("--ink2"), "font-size": 12,
      "font-weight": 700, "letter-spacing": ".06em" }).textContent = pa.t.toUpperCase();
    mk(svg, "line", { x1: x(ref[pa.k]), x2: x(ref[pa.k]), y1: 26, y2: H - 14,
      stroke: css("--s1"), "stroke-width": 1.5, "stroke-dasharray": "5 4", opacity: .55 });
    r.forEach((v, i) => {
      const y = padT + i * rowH, col = teinte(v.variante);
      mk(svg, "line", { x1: pa.x0, x2: pa.x1, y1: y, y2: y, stroke: css("--grid"),
        "stroke-width": 1 });
      const c = anim(mk(svg, "circle", { cx: x(v[pa.k]), cy: y, r: 7, fill: col,
        stroke: css("--surface"), "stroke-width": 2.5, class: "cell pop" }), i);
      const e = D.references.ecarts[v.variante];
      hover(c, `<b>${LIB(v.variante)}</b><br>AUC ${n4(v.auc)}` +
        `<br>précision moyenne ${n4(v.precision_moyenne)}` +
        `<br>${v.podiums} podiums trouvés sur 258` +
        (e ? `<br><br>écart contre XGBoost, 86 courses rééchantillonnées :` +
             `<br>AUC ${sgn(e.auc[0])} [${sgn(e.auc[1])} ; ${sgn(e.auc[2])}]` +
             `<br>précision moyenne ${sgn(e.precision_moyenne[0])} ` +
             `[${sgn(e.precision_moyenne[1])} ; ${sgn(e.precision_moyenne[2])}]` : ""));
      mk(svg, "text", { x: x(v[pa.k]) + 13, y: y + 4, fill: col, "font-size": 12.5,
        "font-weight": 700 }).textContent = n4(v[pa.k]);
    });
  });
  r.forEach((v, i) => {
    const y = padT + i * rowH, gras = v.variante === "XGBoost";
    const t2 = mk(svg, "text", { x: lab - 18, y: y + 4, "text-anchor": "end",
      fill: gras ? css("--ink") : css("--ink2"), "font-size": 13.5,
      "font-weight": gras ? 700 : 400 });
    const nomRef = LIB(v.variante);
    t2.textContent = nomRef.length > 34 ? nomRef.slice(0, 32) + "\u2026" : nomRef;
    if (nomRef.length > 34) hover(t2, nomRef);
  });
}

function chartFonte(host) {
  // Ecart de precision moyenne, logistique a 3 variables moins XGBoost, par saison.
  const par = D.references.par_saison;
  const prend = (nom, an) => par.find(v => v.variante === nom && v.saison === an);
  const ans = [...new Set(par.map(v => v.saison))].sort();
  const pts = ans.map((an, i) => ({
    an, apprises: i + 2,
    d: prend("logistique 3 variables", an).average_precision - prend("XGBoost", an).average_precision,
  }));
  const W = 980, H = 320, padL = 76, padB = 74, padT = 22, padR = 44;
  const svg = mk(host, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": T("g_fonte") });
  // Bornes calculees sur les donnees : une borne figee finit par couper un point
  // des que les chiffres bougent, ce qui est arrive une fois.
  const lo = Math.floor((Math.min(...pts.map(q => q.d)) - 0.012) * 100) / 100;
  const hi = Math.ceil((Math.max(...pts.map(q => q.d)) + 0.012) * 100) / 100;
  const x = i => padL + i / (pts.length - 1) * (W - padL - padR);
  const y = v => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);
  for (let v = Math.ceil(lo / 0.02) * 0.02; v <= hi + 1e-9; v += 0.02) {
    mk(svg, "line", { x1: padL, x2: W - padR, y1: y(v), y2: y(v),
      stroke: css("--grid"), "stroke-width": 1 });
    mk(svg, "text", { x: padL - 12, y: y(v) + 4, "text-anchor": "end", fill: css("--ink2"),
      "font-size": 12 }).textContent = sgn(v, 2);
  }
  mk(svg, "line", { x1: padL, x2: W - padR, y1: y(0), y2: y(0), stroke: css("--ink2"),
    "stroke-width": 2 });
  mk(svg, "text", { x: W - padR, y: y(0) - 10, "text-anchor": "end", fill: css("--ink2"),
    "font-size": 12.5, "font-weight": 700 }).textContent = T("ax_egalite");
  anim(tracer(mk(svg, "polyline", { points: pts.map((r, i) => `${x(i)},${y(r.d)}`).join(" "),
    fill: "none", stroke: css("--s3"), "stroke-width": 3, "stroke-linejoin": "round" })), 0);
  const base = H - padB;
  pts.forEach((r, i) => {
    const c = anim(mk(svg, "circle", { cx: x(i), cy: y(r.d), r: 7,
      fill: r.d > 0 ? css("--s3") : css("--s1"), stroke: css("--surface"),
      "stroke-width": 2.5, class: "cell pop" }), i + 1);
    hover(c, `<b>${T("tb_saison")}${r.an}, ${r.apprises}${T("tb_apprises2")}</b><br>` +
      (r.d > 0 ? T("log_devant") : T("xgb_devant")) +
      n4(Math.abs(r.d)) + T("de_precision"));
    mk(svg, "text", { x: x(i), y: base + 30, "text-anchor": "middle", fill: css("--ink"),
      "font-size": 14, "font-weight": 700 }).textContent = r.an;
    mk(svg, "text", { x: x(i), y: base + 48, "text-anchor": "middle", fill: css("--ink2"),
      "font-size": 11.5 }).textContent = r.apprises + T("tb_apprises2");
  });
  mk(svg, "text", { x: (padL + W - padR) / 2, y: H - 6, "text-anchor": "middle",
    fill: css("--ink2"), "font-size": 12.5 })
    .textContent = T("ax_fonte");
}

/* ================================ 7. TITRE CONSTRUCTEURS */
function chartCons(host) {
  const moments = [0, 6, 12, 18];
  const noms = [T("m0"), T("m6"), T("m12"), T("m18")];
  const cas = D.constructeurs.cas;
  const saisons = [...new Set(cas.map(c => c.saison))].sort((a, b) => b - a);
  const W = 980, cw = 212, ch = 68, padL = 54, H = saisons.length * ch + 40;
  const svg = mk(host, "svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Les ${D.constructeurs.resume.cas} prévisions de titre constructeurs` });
  noms.forEach((n, j) => mk(svg, "text", { x: padL + j * cw + (cw - 10) / 2, y: 13,
    "text-anchor": "middle", fill: css("--ink2"), "font-size": 12.5 }).textContent = n);
  saisons.forEach((s, i) => {
    const y = 26 + i * ch;
    mk(svg, "text", { x: 0, y: y + ch / 2, fill: css("--ink"), "font-size": 15,
      "font-weight": 700, "dominant-baseline": "middle" }).textContent = s;
    moments.forEach((m, j) => {
      const c = cas.find(k => k.saison === s && k.apres === m);
      const juste = c.predit === c.champion, X = padL + j * cw;
      const g = anim(mk(svg, "g", { class: "cell pop" }), i * 4 + j);
      mk(g, "rect", { x: X, y: y + 5, width: cw - 12, height: ch - 16, rx: 10,
        fill: juste ? css("--good") : css("--bad") });
      if (c.predit !== c.naif)
        mk(g, "rect", { x: X, y: y + 5, width: cw - 12, height: ch - 16, rx: 10,
          fill: "none", stroke: css("--ink"), "stroke-width": 3 });
      mk(g, "text", { x: X + (cw - 12) / 2, y: y + 30, "text-anchor": "middle", fill: "#fff",
        "font-size": 15, "font-weight": 900, "font-style": "italic" }).textContent = c.predit;
      mk(g, "text", { x: X + (cw - 12) / 2, y: y + 47, "text-anchor": "middle", fill: "#fff",
        "font-size": 12.5, opacity: .9 }).textContent = proba(c.proba);
      hover(g, `<b>${s}, ${noms[j]}</b><br>${T("tb_annonce")}${c.predit}${T("tb_a")}` +
        `${proba(c.proba)}<br>${T("tb_champion")}${c.champion}</b>` +
        `<br>${T("tb_bonsens")}${c.naif}` +
        `<br>${T("tb_proba_vrai")}${proba(c.proba_champion)}` +
        `<br>${T("tb_graines")}${c.accord_graines}${T("tb_graines2")}`);
    });
  });
}

/* ============================= EXPLORATEUR : une course a la fois ========= */
/* Le reste de la page ne montre que des agregats. Ici on peut verifier le
   modele course par course, echecs compris. Deux lectures par pilote :
   la barre = la probabilite une fois les qualifications connues ;
   le trait  = la meme probabilite avant le week-end, sans la grille ni l'ecart
   a la pole. L'ecart entre les deux est ce que le samedi apprend au modele. */
function explorateur() {
  const host = document.getElementById("expl");
  if (!host || !D.courses) return;
  const annees = Object.keys(D.courses).sort();
  if (!annees.length) return;
  let an = annees[annees.length - 1], idx = 0;

  const filtres = document.createElement("div");
  filtres.className = "filtres";
  const pills = document.createElement("div");
  pills.className = "pills";
  annees.forEach(a => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = a; b.dataset.an = a;
    b.addEventListener("click", () => { an = a; idx = 0; maj(); });
    pills.appendChild(b);
  });
  const nav = document.createElement("div");
  nav.className = "nav";
  const prec = document.createElement("button");
  prec.type = "button"; prec.textContent = "\u2039";
  prec.setAttribute("aria-label", "Course précédente");
  const sel = document.createElement("select");
  sel.setAttribute("aria-label", T("ex_choisir"));
  const suiv = document.createElement("button");
  suiv.type = "button"; suiv.textContent = "\u203a";
  suiv.setAttribute("aria-label", "Course suivante");
  prec.addEventListener("click", () => { idx = Math.max(0, idx - 1); maj(); });
  suiv.addEventListener("click", () => {
    idx = Math.min(D.courses[an].length - 1, idx + 1); maj(); });
  sel.addEventListener("change", () => { idx = +sel.value; maj(); });
  nav.append(prec, sel, suiv);
  filtres.append(pills, nav);

  const verdict = document.createElement("div");
  verdict.className = "verdict";
  const toile = document.createElement("div");
  host.append(filtres, verdict, toile);

  function maj() {
    [...pills.children].forEach(b => b.classList.toggle("on", b.dataset.an === an));
    const cs = D.courses[an];
    if (idx > cs.length - 1) idx = cs.length - 1;
    sel.innerHTML = cs.map((c, i) =>
      '<option value="' + i + '"' + (i === idx ? " selected" : "") +
      ">" + T("ex_manche") + c.r + " : " + c.nom + "</option>").join("");
    prec.disabled = idx === 0;
    suiv.disabled = idx === cs.length - 1;
    dessine(cs[idx]);
  }

  function dessine(c) {
    const pil = c.p, n = pil.length;
    const top3 = pil.slice(0, 3).map(d => d[0]);
    const reel = pil.filter(d => d[5] !== null && d[5] <= 3)
                    .sort((a, b) => a[5] - b[5]).map(d => d[0]);
    const bons = top3.filter(x => reel.includes(x)).length;
    verdict.innerHTML =
      "<p>" + T("ex_designait") + top3.join(", ") + "</b>. " +
      (reel.length ? T("ex_podium") + reel.join(", ") + "</b>. "
                   : T("ex_introuvable")) +
      T("ex_couru") + c.circuit + ".</p>" +
      '<div class="score">' + bons + "/3<small>" + T("ex_trouves") + "</small></div>";

    toile.innerHTML = "";
    const W = 980, rowH = 29, padL = 236, padR = 90;
    const H = n * rowH + 34, lg = W - padL - padR;
    const svg = mk(toile, "svg", { viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": T("ex_aria") + n +
                    " pilotes, " + c.nom + " " + an });
    const max = Math.max(...pil.flatMap(d => [d[3], d[4]]), 0.15);

    mk(svg, "text", { x: 14, y: 14, fill: css("--ink2"), "font-size": 10.5,
      "font-weight": 700, "letter-spacing": "0.12em" }).textContent = T("ex_arrivee");
    mk(svg, "text", { x: 74, y: 14, fill: css("--ink2"), "font-size": 10.5,
      "font-weight": 700, "letter-spacing": "0.12em" }).textContent = "PILOTE";
    mk(svg, "text", { x: padL, y: 14, fill: css("--ink2"), "font-size": 10.5,
      "font-weight": 700, "letter-spacing": "0.12em" })
      .textContent = T("ex_axe");

    pil.forEach((d, i) => {
      const [code, ecurie, grille, pa, pv, pos, pts] = d;
      const y = 22 + i * rowH, pod = pos !== null && pos <= 3;

      if (pod) mk(svg, "rect", { x: 0, y: y + 3, width: 3, height: rowH - 9,
        rx: 2, fill: css("--red") });

      mk(svg, "rect", { x: 14, y: y + 4, width: 36, height: 19, rx: 5,
        fill: pod ? css("--red") : "none",
        stroke: pod ? "none" : css("--line"), "stroke-width": 1 });
      mk(svg, "text", { x: 32, y: y + 18, "text-anchor": "middle",
        fill: pod ? "#fff" : css("--ink2"), "font-size": 11.5,
        "font-weight": pod ? 800 : 600 })
        .textContent = pos === null ? "ABD" : "P" + pos;

      mk(svg, "text", { x: 74, y: y + 18, fill: css("--ink"), "font-size": 14,
        "font-weight": pod ? 800 : 600 }).textContent = code;
      mk(svg, "text", { x: 122, y: y + 18, fill: css("--ink2"), "font-size": 11,
        "letter-spacing": "0.04em" }).textContent = ecurie.toUpperCase().slice(0, 17);

      mk(svg, "rect", { x: padL, y: y + 7, width: lg, height: 13, rx: 4,
        fill: css("--grid"), opacity: .5 });
      const b = mk(svg, "rect", { x: padL, y: y + 7,
        width: Math.max(pa / max * lg, 2), height: 13, rx: 4,
        fill: css("--s1"), class: "b" });
      mk(svg, "rect", { x: padL + pv / max * lg - 1.25, y: y + 2, width: 2.5,
        height: 23, rx: 1.25, fill: css("--ink2") });
      mk(svg, "text", { x: padL + lg + 10, y: y + 18, fill: css("--ink"),
        "font-size": 12.5, "font-weight": 700 }).textContent = pct(pa, 1);

      hover(b,
        "<b>" + code + "</b>, " + ecurie +
        "<br>" + T("ex_parti") +
        (grille === null ? T("ex_stands") : (LANG === "fr" ? grille + "e" : "P" + grille)) +
        ", " + (pos === null ? T("ex_abandon")
                : T("ex_arrive") + pos + (LANG === "fr" ? "e" : "")) +
        T("ex_pour") + n1(pts).replace(LANG === "fr" ? ",0" : ".0", "") +
        T("ex_point") + (pts > 1 ? "s" : "") +
        "<br>" + T("ex_apres") + pct(pa, 1) + "</b>" +
        "<br>" + T("ex_avant") + pct(pv, 1) +
        "<br>" + T("ex_change") + sgn(pa - pv, 3));
    });

    if (n > 3) mk(svg, "line", { x1: 8, x2: W - 8, y1: 22 + 3 * rowH - 3,
      y2: 22 + 3 * rowH - 3, stroke: css("--ink2"), "stroke-width": 1,
      "stroke-dasharray": "3 4", opacity: .45 });
  }

  maj();
}

/* ==================================================== RENDU DU TEXTE */
const bloc = (titre, txt) =>
  `<div class="note"><b class="lab">${titre}</b><p>${txt}</p></div>`;
const pm0 = t.par_moment["0"];
const cb = [...D.courbe].sort((a, b) => a.saisons - b.saisons);
const ap = D.apprentissage, apN = ap[ap.length - 1];
const testees = D.experiences.filter(r => r.variante !== "reference");
const k = D.constructeurs.resume;
const ecL3 = D.references.ecarts["logistique 3 variables"];
const ecGrille = D.references.ecarts["grille seule"];
const exclutZero = a => a[1] > 0 || a[2] < 0;
const surpMin = Math.min(...D.podium.map(s => s.surprises));
const surpMax = Math.max(...D.podium.map(s => s.surprises));
const mt = D.meilleur_tour;
const fonte = (() => {
  const par = D.references.par_saison;
  const pr = (nom, an) => par.find(v => v.variante === nom && v.saison === an);
  return [...new Set(par.map(v => v.saison))].sort().map(an => ({ an,
    d: pr("logistique 3 variables", an).average_precision - pr("XGBoost", an).average_precision }));
})();
const pires = testees.filter(r => r.verdict === "pire").length;
const vpart = c => (D.variables.find(v => v.cle === c) || { part: 0 }).part;
const bruitMax = Math.max(...D.podium.map(s => s.ecart_type_graines));
const foisLeBruit = Math.round(D.pooled.gap_mean / bruitMax);
const coeq = D.experiences.find(r => r.variante === "+ elo_teammate");
const ecartOracle = D.titre.oracle - D.titre.naif;
const oracleMax = Math.max(...D.podium.map(s => s.oracle));
const refLev = D.leviers.reglage.find(r => r.verdict_auc === "reference") || {};
const rangs = D.leviers.reglage.find(r => r.nom.startsWith("rangs dans la course (en rempl")) || {};
const monoR = (D.leviers.sur_publie_reglage || []).find(r => r.verdict_auc !== "reference") || {};
const monoC = (D.leviers.sur_publie_confirmation || []).find(r => r.verdict_auc !== "reference") || {};
const n0 = v => String(Math.round(v));

function sectionsFR() { return `
<section>
  <div class="num">CE QUE CES CHIFFRES DISENT</div>
  <h2>La Formule 1 se joue le samedi</h2>
  <p>${motF(D.data.seasons).replace(/^./, c => c.toUpperCase())} saisons, ${milliers(D.data.rows)} départs, un modèle entraîné sur le passé qu'on
  interroge chaque samedi soir : qui finira sur le podium demain&nbsp;?</p>
  <p>Il répond mieux que la grille de départ. Sur ${p.races} courses, son avance atteint
  ${sgn(p.gap_mean)} d'AUC, avec un intervalle de confiance de ${sgn(p.interval[0])} à
  ${sgn(p.interval[1])} qui exclut zéro. Elle vaut environ ${foisLeBruit} fois le bruit entre
  graines. Sur la précision moyenne, qui ne regarde que le haut du classement, l'écart est du
  même ordre : ${n4(D.test_2025.precision)} contre ${n4(D.test_2025.precision_grille)} en
  2025.</p>
  <p>Et en répondant, le modèle dit trois choses sur le sport lui-même.</p>
  <p><b>La course se décide aux qualifications.</b> ${pct(D.part_samedi, 1)} de sa décision vient
  des deux variables du samedi, la place sur la grille et l'écart à la pole. En 2025, la grille
  seule prédit déjà le podium à ${n4(D.test_2025.grille)}.</p>
  <p><b>La voiture pèse ${n1(vpart("elo_team_rk") / vpart("elo_driver_rk"))} fois le pilote.</b>
  Le rang d'ELO de l'écurie compte pour ${pct(vpart("elo_team_rk"), 1)} de la décision, celui du
  pilote pour ${pct(vpart("elo_driver_rk"), 1)}. La variable qui isole le talent pur, le duel entre
  coéquipiers à voiture identique, a coûté ${sgn(coeq.ap_ecart)} de précision moyenne le jour
  où elle a été testée.</p>
  <p><b>Le championnat se décide avant d'être couru.</b> Un oracle à qui l'on donne la
  hiérarchie réellement obtenue sur la saison trouve le champion ${t.oracle} fois sur ${t.cas}.
  Regarder qui mène au classement en trouve ${t.naif}. ${ecartOracle === 1 ? "Un seul cas sépare"
  : ecartOracle + " cas séparent"} le bon sens de la connaissance de l'avenir. C'est pourquoi la
  prévision du titre donne le même nom que ce bon sens dans ${t.meme_nom} cas sur ${t.cas}, et
  ${k.meme_nom_que_le_naif} sur ${k.cas} chez les constructeurs.</p>
  <p>Et un dernier chiffre, qui tient les trois autres ensemble. Le même oracle, celui qui
  connaît la hiérarchie réellement obtenue sur la saison, plafonne à ${n4(oracleMax)} d'AUC sur
  le podium. Le modèle du samedi soir atteint ${n4(D.test_2025.modele)}. <b>Savoir qui est fort
  vaut moins que savoir où il s'élance</b> : c'est, en une ligne, ce que ces ${motF(D.data.seasons)} saisons
  disent de la Formule 1.</p>
  <p>Le reste de la page détaille ces constats, les idées testées pour aller plus loin, et les
  limites qui restent.</p>
</section>

<section>
  <div class="num">À EXPLORER</div>
  <h2>Chaque course, une par une</h2>
  <p>Tout le reste de cette page donne des moyennes. Une moyenne ne se vérifie pas et ne se
  ressent pas. Alors voici l'inverse : choisissez une saison et un Grand Prix, et regardez ce
  que le modèle a dit avant que la course ne soit courue. Les
  ${Object.values(D.courses).flat().length} courses des cinq saisons de test sont là, les ratés
  compris.</p>
  <p>Le modèle qui parle ici n'a jamais vu la saison affichée : pour noter 2023, il n'a appris
  que sur 2018 à 2021 et s'est arrêté sur 2022. C'est la règle du projet, et elle vaut aussi
  pour cet écran.</p>
  <div class="chart rv" id="w0">
    <h3>Ce que le modèle annonçait, et ce qui est arrivé</h3>
    <p class="what"><b>Ce que montre cet écran.</b> Une ligne par pilote, triée par la chance de
    podium que le modèle lui donnait. À gauche, sa place réelle à l'arrivée. La barre bleue est
    la probabilité une fois les qualifications connues, le samedi soir. Le trait gris est la
    même probabilité calculée <i>avant le week-end</i>, par un modèle privé de la grille de
    départ et de l'écart à la pole. L'écart entre la barre et le trait est donc exactement ce
    que les qualifications ont appris au modèle sur ce pilote, ce week-end-là.</p>
    <div class="legend">
      <span><i style="background:var(--s1)"></i>Après les qualifications, le modèle publié</span>
      <span><i style="background:var(--ink2);width:4px;border-radius:2px"></i>Avant le week-end, sans les qualifications</span>
      <span><i style="background:var(--red)"></i>Vraiment monté sur le podium</span>
    </div>
    <div class="expl" id="expl"></div>
    ${bloc("Où regarder",
      "La ligne en pointillés sépare les trois pilotes que le modèle désigne du reste de la " +
      "grille. Comptez combien de pastilles rouges se trouvent au-dessus : c'est le score " +
      "affiché à droite. Puis regardez les traits gris. Quand un trait est loin à gauche de " +
      "sa barre, le modèle ne croyait pas à ce pilote avant les qualifications et a changé " +
      "d'avis le samedi. Quand le trait est à droite de la barre, c'est l'inverse : les " +
      "qualifications l'ont fait reculer.")}
    ${bloc("Ce qu'on en conclut",
      "Cet écran est là pour être pris en défaut. Essayez le Grand Prix de Hongrie 2021, " +
      "gagné par Esteban Ocon parti huitième, ou São Paulo 2024, gagné par Max Verstappen " +
      "parti dix-septième : le modèle n'avait aucune chance, et il ne prétend pas le " +
      "contraire. Ces courses-là sont la raison pour laquelle, selon la saison, de " +
      pct(surpMin) + " à " + pct(surpMax) + " des podiums reviennent à un pilote parti " +
      "au-delà de la cinquième place, et pourquoi même un oracle " +
      "qui connaîtrait le classement final de la saison ne ferait pas beaucoup mieux.")}
  </div>
</section>

<section>
  <div class="num">01</div>
  <h2>Le podium contre la grille de départ</h2>
  <div class="chart rv" id="w1">
    <h3>AUC par saison : le modèle, la grille de départ, et un oracle qui triche</h3>
    <p class="what"><b>Ce que montre ce graphique.</b> Une ligne par saison. L'AUC mesure la
    capacité à <i>classer</i> : 0,5 c'est pile ou face, 1,0 c'est parfait. Trois repères sont
    posés sur chaque ligne : la grille de départ seule, le modèle, et un oracle à qui on a donné
    la place moyenne que chaque pilote obtiendra sur toute la saison. Cet oracle est impossible
    dans la vraie vie, il sert uniquement à montrer où se trouve le plafond.</p>
    <div class="legend">
      <span><i style="background:var(--s2)"></i>Grille de départ seule, la référence à battre</span>
      <span><i style="background:var(--s1)"></i>Le modèle</span>
      <span><i style="background:transparent;border:2px solid var(--ink2)"></i>Oracle qui triche</span>
    </div>
    <div id="c1"></div>
    ${bloc("Où regarder",
      "Suivez le petit cercle creux, celui de l'oracle. Sur chaque ligne il se trouve à gauche " +
      "du point orange, ou juste au même niveau. Autrement dit, un modèle à qui on offrirait " +
      "la hiérarchie réelle de toute la saison ne ferait quand même pas mieux que la simple " +
      "grille du samedi. Le point bleu du modèle, lui, est franchement à droite des deux autres.")}
    ${bloc("Ce qu'on en conclut",
      `Le gain du modèle, ${sgn(p.gap_mean)} en moyenne, n'est donc pas un gain facile : il ne ` +
      "s'obtient pas en connaissant le classement final. Reste à savoir s'il est réel. Sur la " +
      `seule saison 2025, l'intervalle de confiance va de ${sgn(D.test_2025.ic[0])} à ` +
      `${sgn(D.test_2025.ic[1])} et contient encore zéro : vingt-quatre courses ne suffisent ` +
      `pas à mesurer un écart de cette taille. En regroupant les ${p.races} courses des cinq ` +
      "saisons, il l'exclut. Une réserve tout de même : 2021 à 2024 ont servi à choisir les " +
      "variables, ce regroupement n'est donc pas entièrement hors échantillon. " +
      (exclutZero(ecGrille.precision_moyenne)
        ? "À noter : la grille est aussi battue sur la précision moyenne, de " +
          sgn(-ecGrille.precision_moyenne[0]) + " sur 2021-2024, intervalle de " +
          sgn(-ecGrille.precision_moyenne[2]) + " à " + sgn(-ecGrille.precision_moyenne[1]) +
          ", qui exclut zéro lui aussi."
        : "Sur la précision moyenne en revanche, l'écart contre la grille contient encore " +
          "zéro : l'affirmation de cette page porte sur l'AUC et ne doit pas être étendue."))}
  </div>
</section>

<section>
  <div class="num">02</div>
  <h2>Sur quoi le modèle s'appuie</h2>
  <p>Chaque barre est la part de la décision portée par une variable, mesurée par SHAP, en
  moyenne sur cinq graines, sur la saison 2025. C'est la réponse à la question
  «&#8239;qu'est-ce qu'il regarde, au juste&#8239;?&#8239;».</p>
  <div class="chart rv" id="w2">
    <h3>Part de chaque variable dans la décision</h3>
    <p class="what"><b>Ce que montre ce graphique.</b> Plus la barre est longue, plus le modèle
    s'appuie sur cette variable. La couleur dit à quel moment l'information devient connue :
    orange pour ce qui n'arrive que le samedi, après les qualifications, bleu pour ce qui est
    déjà disponible le dimanche soir de la course précédente.</p>
    <div class="legend">
      <span><i style="background:var(--s2)"></i>Connue le samedi, après les qualifications</span>
      <span><i style="background:var(--s1)"></i>Connue avant le week-end</span>
    </div>
    <div id="c2"></div>
    ${bloc("Où regarder",
      "Les deux barres orange. À elles deux elles pèsent " +
      `<b>${pct(D.part_samedi, 1)}</b> de la décision, et la place sur la grille en représente ` +
      `<b>${pct(D.variables[0].part, 1)}</b> à elle seule. Tout le reste, les ELO, ` +
      `l'expérience, les abandons, se partage les ${pct(1 - D.part_samedi, 1)} restants.`)}
    ${bloc("Ce qu'on en conclut",
      "Ce modèle est avant tout une grille de départ améliorée, et cela explique tout le reste " +
      "de la page. La prévision du champion est obligée de retirer ces deux variables, puisque " +
      "personne ne connaît la grille d'une course qui aura lieu dans six mois. Elle se prive " +
      "donc de la moitié de ce qui fait marcher le modèle. La limite tient à la nature " +
      "du problème : personne ne peut connaître une grille de départ six mois à l'avance.")}
  </div>
</section>

<section>
  <div class="num">03</div>
  <h2>Apprend-il trop, ou pas assez ?</h2>
  <p>Un modèle peut échouer de deux façons opposées. Il peut <b>surapprendre</b>, c'est-à-dire
  retenir par cœur les saisons d'entraînement puis s'effondrer devant une saison nouvelle. Il
  peut aussi <b>sous-apprendre</b>, être trop simple et rater ce qu'il y avait à voir. Deux
  mesures permettent de trancher.</p>

  <div class="chart rv" id="w3">
    <h3>Écart entre ce qu'il sait par cœur et ce qu'il réussit vraiment</h3>
    <p class="what"><b>Ce que montre ce graphique.</b> Pour chaque saison testée, deux points :
    à droite en rouge son score sur les saisons qu'il a apprises, à gauche en bleu son score sur
    la saison nouvelle. La barre rouge entre les deux, c'est l'écart. Un écart énorme signifie
    qu'il récite sa leçon.</p>
    <div class="legend">
      <span><i style="background:var(--bad)"></i>Sur les saisons apprises</span>
      <span><i style="background:var(--s1)"></i>Sur la saison nouvelle, ce qui compte</span>
    </div>
    <div id="c3"></div>
    ${bloc("Où regarder",
      "La longueur des barres rouges, en descendant du haut vers le bas. Elle rétrécit " +
      `régulièrement : ${sgn(ap[0].ecart)} en ${ap[0].saison}, quand le modèle n'avait que ` +
      `${ap[0].saisons_apprises} saisons à apprendre, contre ${sgn(apN.ecart)} en ` +
      `${apN.saison} avec ${apN.saisons_apprises} saisons.`)}
    ${bloc("Ce qu'on en conclut",
      "Il surapprend modérément, et de moins en moins à mesure qu'on lui donne de la matière. " +
      "L'arrêt précoce fait son travail : sur les 300 arbres autorisés il n'en garde que " +
      `${n1(apN.arbres)}, donc il s'interrompt bien avant d'avoir le temps de retenir le bruit ` +
      "par cœur. Rien ici ne justifie de simplifier le modèle.")}
  </div>

  <div class="chart rv" id="w4">
    <h3>Est-ce qu'il lui manque des données ?</h3>
    <p class="what"><b>Ce que montre ce graphique.</b> On teste toujours sur 2025, mais en lui
    donnant de plus en plus de saisons à apprendre, d'une seule à six. Si la courbe monte encore
    sur la droite, c'est qu'il faudrait aller collecter des années supplémentaires. Si elle est
    plate, le modèle a déjà tiré tout ce que ces variables pouvaient lui donner.</p>
    <div id="c4"></div>
    ${bloc("Où regarder",
      "Regardez la hauteur de la courbe bleue quand on va vers la droite. Elle reste la même : " +
      `avec une seule saison apprise le modèle obtient ${n4(cb[0].auc_2025)}, et avec ` +
      `${cb[cb.length - 1].saisons} saisons il obtient ${n4(cb[cb.length - 1].auc_2025)}. ` +
      `Entre son point le plus bas et son point le plus haut, toute la courbe tient dans ` +
      `${n4(Math.max(...cb.map(c => c.auc_2025)) - Math.min(...cb.map(c => c.auc_2025)))} ` +
      "d'AUC. La ligne orange en pointillés, plus bas, rappelle ce que donne la grille de " +
      "départ toute seule.")}
    ${bloc("Ce qu'on en conclut",
      "Ajouter des saisons ne sert presque à rien. Le modèle est déjà au plafond de ce que ces " +
      "variables permettent, et aller chercher 2014 à 2017 serait du travail pour rien. Ce qui " +
      "lui manque, ce sont de meilleures variables. La section suivante montre tout ce qui a " +
      "été tenté de ce côté-là.")}
  </div>
</section>

<section>
  <div class="num">04</div>
  <h2>Ce qu'on a essayé, et ce qui a survécu</h2>
  <p>Chaque idée de variable est testée sur les saisons 2021 à 2024, comparée à la référence
  graine par graine. Sans cette précaution, un écart de 0,001 d'AUC est indistinguable du
  hasard. La règle était fixée d'avance : on ne garde que ce qui améliore.</p>
  <p>Sur ${testees.length} idées, <b>une seule a passé l'épreuve</b> : la difficulté à doubler du circuit,
  c'est-à-dire l'écart moyen entre la grille et l'arrivée aux éditions précédentes de ce Grand
  Prix. Elle fait désormais partie de la référence, et la première ligne du tableau montre ce
  que coûte son retrait. Les ${testees.length - 1} autres lignes sont les idées rejetées,
  dont ${pires} mesurablement nuisibles.</p>
  <div class="chart rv">
    <table><thead><tr><th>Variante testée</th><th class="r">AUC podium</th>
      <th class="r">écart ± marge</th><th class="r">erreur points (titre)</th>
      <th>verdict</th></tr></thead><tbody>
    ${D.experiences.map(r => {
      const cls = r.verdict === "pire" ? "pire" : (r.verdict === "mieux" ? "ok" : "bruit");
      if (r.variante === "reference")
        return `<tr><td><b>référence (le modèle actuel)</b></td><td class="r"><b>${n4(r.auc)}</b></td>
          <td class="r">·</td><td class="r"><b>${n2(r.mae)}</b></td><td>·</td></tr>`;
      return `<tr><td>${LIB(r.variante)}</td><td class="r">${n4(r.auc)}</td>
        <td class="r">${sgn(r.auc_ecart)} ± ${n4(r.auc_marge)}</td>
        <td class="r">${sgn(r.mae_ecart, 2)}</td>
        <td><span class="tag ${cls}">${r.verdict}</span></td></tr>`;
    }).join("")}
    </tbody></table>
    ${bloc("Où regarder",
      "La colonne verdict. « Pire » signifie que l'effet négatif dépasse la marge d'erreur, " +
      "donc que la variante abîme réellement le modèle. C'est le cas de " +
      `${pires} d'entre elles. « Dans le bruit » signifie que l'écart est plus petit que la ` +
      "marge, donc qu'on ne peut rien conclure, ni dans un sens ni dans l'autre.")}
    ${bloc("Ce qu'on en conclut",
      "L'idée qui semblait la plus prometteuse était le rythme de la voiture en qualifications, " +
      "<code>team_pace_quali</code>, censée mesurer la vitesse pure de chaque monoplace sur les " +
      "cinq dernières courses. Elle est mesurablement mauvaise, y compris sur la prévision de " +
      "titre où elle devait justement servir : l'ELO d'écurie et les points déjà marqués disent " +
      "probablement déjà la même chose, et elle n'ajoute que du bruit par-dessus. Celle qui a " +
      "marché est beaucoup plus humble : savoir qu'à Monaco on ne double pas et qu'à Spa on " +
      "double. " +
      ((() => {
        const r = testees.find(x => x.variante.startsWith("circuit : SANS"));
        return r && r.verdict !== "pire"
          ? "Une réserve s'impose depuis, et elle est écrite ici plutôt qu'effacée : son " +
            "retrait coûtait mesurablement quelque chose avant que les forces ELO ne passent " +
            `en rangs, et il ne coûte plus que ${sgn(r.ap_ecart)} ± ${n4(r.ap_marge)} de ` +
            "précision moyenne, soit un écart rentré dans la marge d'erreur. Les rangs ont " +
            "probablement absorbé une partie de ce qu'elle apportait. Elle reste dans le " +
            "modèle, sans qu'on aille chercher sur 2025 de quoi la sauver. "
          : "Son effet se concentre sur le haut du classement, là où le tri est difficile. ";
      })()) +
      "Un résultat négatif mesuré proprement vaut mieux qu'une intuition qu'on n'a jamais " +
      `testée, et ${testees.length - 1} résultats négatifs valent une sélection honnête.`)}
  </div>
</section>

<section>
  <div class="num">05</div>
  <h2>XGBoost mérite-t-il sa complexité ?</h2>
  <p>Question d'entretien classique, et il vaut mieux avoir le chiffre que l'opinion. On compare
  XGBoost, ses 300 arbres et ses ${D.variables.length} variables, à une régression logistique, c'est-à-dire une
  simple droite, entraînée exactement de la même façon. Puis à une régression logistique
  réduite à <b>trois variables</b> : la place sur la grille, l'écart à la pole, et les points
  déjà marqués.</p>
  <div class="chart rv" id="w7">
    <h3>Deux mesures, deux verdicts opposés</h3>
    <p class="what"><b>Ce que montre ce graphique.</b> Les mêmes six modèles, mesurés sur les
    saisons 2021 à 2024. À gauche l'AUC, qui note la capacité à classer tout le plateau. À
    droite la précision moyenne, qui ne regarde que le haut du classement, là où se jouent les
    podiums. La ligne bleue en pointillés marque XGBoost dans chaque panneau.</p>
    <div class="legend">
      <span><i style="background:var(--s1)"></i>XGBoost</span>
      <span><i style="background:var(--s3)"></i>Régression logistique</span>
      <span><i style="background:var(--s2)"></i>Grille de départ seule</span>
    </div>
    <div id="c7"></div>
    ${bloc("Où regarder",
      "Comparez la position des points verts d'un panneau à l'autre. À gauche, sur l'AUC, ils " +
      "sont à gauche de la ligne bleue : XGBoost est devant. À droite, sur la précision " +
      "moyenne, ils passent tous de l'autre côté. Le modèle le plus simple des six, celui à " +
      "trois variables, est celui qui va le plus loin à droite.")}
    ${bloc("Ce qu'on en conclut", (() => {
      const aucNet = exclutZero(ecL3.auc), apNet = exclutZero(ecL3.precision_moyenne);
      let txt = `Sur ces quatre saisons, XGBoost devance la droite à trois variables sur l'AUC `
        + `de ${sgn(-ecL3.auc[0])}, et cet écart va de ${sgn(-ecL3.auc[2])} à `
        + `${sgn(-ecL3.auc[1])} : `
        + (aucNet ? "il <b>sort de la marge d'erreur</b>. " : "il contient zéro. ");
      txt += `Sur la précision moyenne, qui ne regarde que le haut du classement, l'écart est `
        + `de ${sgn(ecL3.precision_moyenne[0], 3)} en faveur de la droite, et il va de `
        + `${sgn(ecL3.precision_moyenne[1], 3)} à ${sgn(ecL3.precision_moyenne[2], 3)} : `
        + (apNet ? "il sort aussi de la marge. " : "il contient zéro, donc les deux modèles "
          + "sont à égalité sur cette mesure. ");
      txt += aucNet && !apNet
        ? "Ce verdict a changé en cours de projet, et c'est la raison qui compte. Tant que les "
          + "forces ELO et les points marqués étaient des valeurs absolues, rien ne départageait "
          + "trois cents arbres d'une droite à trois variables : l'avantage d'AUC restait dans "
          + "la marge et la droite gagnait franchement sur la précision moyenne. Depuis que ces "
          + "trois variables sont devenues des rangs dans la course, l'avantage d'AUC sort de "
          + "la marge et le retard sur la précision moyenne a disparu. Le graphique suivant "
          + "montre d'où venait ce retard."
        : "Sur les saisons de réglage, rien ne départage vraiment une droite à trois variables "
          + "de trois cents arbres. Pour un modèle de cette taille, c'est un résultat "
          + "inconfortable, et le graphique suivant explique pourquoi il faut aller plus loin.";
      return txt;
    })())}
  </div>

  <div class="chart rv" id="w8">
    <h3>L'avantage du modèle simple fond quand on lui donne à manger</h3>
    <p class="what"><b>Ce que montre ce graphique.</b> Le même écart de précision moyenne, mais
    saison par saison, rangé par quantité d'entraînement disponible. Au-dessus de la ligne, la
    régression logistique est devant. En dessous, c'est XGBoost.</p>
    <div id="c8"></div>
    ${bloc("Où regarder",
      "La pente. La courbe part nettement au-dessus de la ligne et la traverse. En 2021, avec " +
      "deux saisons apprises, la régression logistique devance XGBoost de " +
      n1(fonte[0].d * 100) + " centièmes. En 2025, avec six saisons, c'est XGBoost qui passe " +
      "devant, de " + n1(-fonte[fonte.length - 1].d * 100) + " centièmes.")}
    ${bloc("Ce qu'on en conclut",
      "XGBoost ne mérite sa complexité qu'une fois nourri, et les saisons qui servent à régler " +
      "le modèle sont justement celles où il l'était le moins. Sur les deux premières, la " +
      "régression logistique passe devant ; à partir de la quatrième, l'ordre s'inverse et " +
      "l'écart se creuse. C'est le même mécanisme que la section suivante retrouve quatre " +
      "fois de suite : ce qui simplifie le modèle aide quand les données manquent. Réserve : " +
      "cinq saisons font cinq points, la pente est nette et elle ne se teste pas.")}
  </div>
</section>

<section>
  <div class="num">06</div>
  <h2>Jusqu'où peut-on pousser le score ?</h2>
  <p>Les ${testees.length} idées de la section 04 portaient toutes sur le <i>choix</i> des variables.
  Restaient deux familles jamais touchées : la <i>forme</i> du modèle, et la
  <i>représentation</i> du problème. Le tableau ci-dessous donne la seconde,
  ${D.leviers.reglage.length - 1} idées mesurées graine par graine ; la première est racontée
  juste après. Même règle dans les deux cas : améliorer sur 2021-2024, puis se confirmer sur
  2025, qui n'a servi à aucun choix.</p>
  <div class="chart rv">
    <table><thead><tr><th>Levier</th>
      <th class="r">AUC 2021-2024</th><th class="r">précision 2021-2024</th>
      <th class="r">AUC 2025</th><th class="r">précision 2025</th>
      <th>verdict</th></tr></thead><tbody>
    ${D.leviers.reglage.map(r => {
      const c = D.leviers.confirmation.find(x => x.nom === r.nom) || {};
      if (r.verdict_auc === "reference")
        return `<tr><td><b>${r.nom}</b></td><td class="r"><b>${n4(r.auc)}</b></td>
          <td class="r"><b>${n4(r.ap)}</b></td><td class="r"><b>${n4(c.auc)}</b></td>
          <td class="r"><b>${n4(c.ap)}</b></td><td>·</td></tr>`;
      // "retenu" vient du script, qui sait ce qu'est le modèle publié. Le déduire
      // des quatre colonnes donnerait « gardé » à la combinaison avec la monotonie,
      // dont tout le gain vient en réalité des rangs.
      const garde = r.retenu === true;
      const cel = (d, m, v) => {
        const net = v === "MIEUX" || v === "PIRE";
        return `<td class="r ${v === "MIEUX" ? "ok" : (v === "PIRE" ? "pire" : "")}">`
          + (net ? "<b>" : "") + `${sgn(d)} ± ${n4(m)}` + (net ? "</b>" : "") + "</td>";
      };
      return `<tr><td>${r.nom}</td>`
        + cel(r.d_auc, r.marge_auc, r.verdict_auc) + cel(r.d_ap, r.marge_ap, r.verdict_ap)
        + cel(c.d_auc, c.marge_auc, c.verdict_auc) + cel(c.d_ap, c.marge_ap, c.verdict_ap)
        + `<td><span class="tag ${garde ? "ok" : "pire"}">${garde ? "gardé" : "rejeté"}</span></td></tr>`;
    }).join("")}
    </tbody></table>
    ${bloc("Où regarder",
      "Les deux dernières colonnes. Un levier qui gagne sur 2021-2024 et redevient neutre sur " +
      "2025 a été réglé sur les saisons où le modèle manquait de données, et il ne sert plus " +
      "une fois le modèle nourri. " +
      "<b>Attention à la dernière ligne</b>, qui est verte quatre fois et pourtant rejetée. " +
      "Ce tableau mesure tout contre l'<i>ancien</i> modèle : la combinaison y gagne parce que " +
      "les rangs y gagnent. La seule question qui compte est de savoir si la monotonie ajoute " +
      "quelque chose <i>par-dessus les rangs</i>, et elle se mesure contre le modèle retenu. " +
      `Réponse : ${sgn(monoR.d_ap)} ± ${n4(monoR.marge_ap)} de précision sur 2021-2024, puis ` +
      `${sgn(monoC.d_ap)} ± ${n4(monoC.marge_ap)} sur 2025. L'écart change de signe et ressort ` +
      "de la marge, dans le mauvais sens.")}
    ${bloc("Ce qu'on en conclut",
      "Une seule idée a tenu : donner à chaque pilote son rang parmi les engagés de <i>sa</i> " +
      "course. La variable la plus forte du modèle, la place sur la grille, est déjà un rang " +
      "dans la course. Les forces ELO et les points marqués étaient restés des valeurs " +
      "absolues, dont l'échelle dérive d'une saison à l'autre : un ELO de 1700 ne veut pas " +
      "dire la même chose en 2018 et en 2025, et le nombre de points distribués change avec le " +
      "calendrier. Les mettre tous à la même échelle a fait gagner le modèle sur les deux " +
      "mesures et aux deux étapes. " +
      `Contrepartie à dire : sur 2021-2024 le nombre de podiums trouvés baisse de ` +
      `${n1(Math.abs(rangs.d_podiums))} sur ${n0(refLev.podiums)}. L'ordre d'ensemble s'améliore ` +
      "pendant que le tout premier tri se dégrade un peu, et uniquement sur les saisons les " +
      "plus anciennes : sur 2025 ce comptage ne bouge pas.")}
    ${bloc("Les trois échecs valent la lecture",
      "<b>Le ranker.</b> Demander à XGBoost d'optimiser directement l'ordre à l'intérieur de " +
      "chaque course semblait la correction évidente : le modèle répond aujourd'hui à une " +
      "vingtaine de questions binaires indépendantes par Grand Prix. Il est pourtant " +
      "mesurablement pire " +
      "partout. Optimiser l'ordre dans la course dégrade la comparaison entre les courses, et " +
      "c'est elle que l'AUC mesure. " +
      "<b>La monotonie.</b> Imposer le sens physique évident, reculer sur la grille ne peut pas " +
      "augmenter les chances de podium, donne le plus gros gain de précision du projet sur " +
      "2021-2024, et ce gain s'inverse sur 2025 (le détail est juste au-dessus). " +
      `<b>Les hyperparamètres et le mélange avec la logistique.</b> Même histoire : ` +
      `${(D.variantes.battent || {}).average_precision || 30} configurations sur ` +
      `${(D.variantes.battent || {}).sur || 40} battent la référence en précision sur ` +
      "2021-2024, et rien ne survit à 2025.")}
    ${bloc("Et c'est le résultat le plus solide de la page",
      "Quatre attaques indépendantes, menées sur la forme du modèle, sur ses réglages et sur " +
      "sa représentation, aboutissent exactement au même endroit : tout ce qui simplifie ou " +
      "contraint le modèle aide quand il manque de données, et ne sert plus à rien quand il en " +
      "a. La complexité de XGBoost est une question de volume de données, et elle se résout " +
      "d'elle-même à mesure que les saisons s'accumulent. Pour 2026, entraîné sur sept " +
      "saisons, aucun de ces leviers ne servira.")}
  </div>
</section>

<section>
  <div class="num">07</div>
  <h2>Les ${t.cas} prévisions de champion</h2>
  <p>Cinq saisons, quatre moments de prévision pour chacune : avant le départ, puis après 6, 12
  et 18 courses.</p>
  <div class="chart rv" id="w5">
    <h3>Qui le modèle annonce champion, et s'il avait raison</h3>
    <p class="what"><b>Ce que montre ce graphique.</b> Une case par prévision, avec le nom
    annoncé et la probabilité qui va avec. Le vert signale que c'était le bon pilote, le rouge
    que non. Un cadre noir marque les cas où le modèle a osé annoncer quelqu'un d'autre que le
    leader du classement du moment.</p>
    <div id="c5"></div>
    ${bloc("Où regarder",
      "Deux choses. D'abord la ligne 2025, entièrement rouge : c'est la seule saison vraiment " +
      "disputée des cinq, et le modèle l'a ratée aux quatre moments. Ensuite le nombre de " +
      `cadres noirs, c'est-à-dire le nombre de fois où il s'est écarté du classement. Il y en ` +
      `a ${t.cas - t.meme_nom} sur ${t.cas}.`)}
    ${bloc("Ce qu'on en conclut",
      `${t.meme_nom} fois sur ${t.cas}, le modèle recopie le classement. Une simulation à cinq ` +
      "mille tirages, des ELO, du gradient boosting, tout cela pour finir par dire que celui " +
      "qui mène va gagner. C'est le constat central de ce projet, et il est publié tel quel.")}
  </div>

  <div class="chart rv" id="w6">
    <h3>Quelle chance donnait-il à celui qui allait vraiment gagner ?</h3>
    <p class="what"><b>Ce que montre ce graphique.</b> Une courbe par saison. À chaque moment de
    prévision, on relève la probabilité que le modèle accordait au pilote qui sera champion en
    décembre. Une courbe qui monte vers 100 %, c'est un modèle qui se convainc petit à petit du
    bon nom.</p>
    <div id="c6"></div>
    ${bloc("Où regarder",
      "La courbe 2025. C'est la seule qui descend : plus la saison avançait, moins le modèle " +
      "croyait à Norris. Ce dont il se convainquait, c'était Piastri.")}
    ${bloc("Ce qu'on en conclut",
      "Les quatre autres courbes montent bien vers 100 %, mais ce sont précisément les saisons " +
      "que Verstappen écrasait : il n'y avait rien à prédire. La seule saison serrée est celle " +
      "que le modèle rate.")}
  </div>
</section>

<section>
  <div class="num">08</div>
  <h2>Et le titre constructeurs ?</h2>
  <p>Le pari était raisonnable : une écurie aligne deux voitures, donc son total moyenne deux
  pilotes, le bruit se divise et les écarts devraient être plus nets. Même modèle, même
  simulation, mêmes réglages repris tels quels du titre pilote, sans rien régler sur les
  constructeurs.</p>
  <div class="chart rv" id="w9">
    <h3>Les ${k.cas} prévisions de titre constructeurs</h3>
    <p class="what"><b>Ce que montre ce graphique.</b> Exactement la même lecture que pour les
    pilotes. Une case par prévision, avec l'écurie annoncée et la probabilité. Vert pour juste,
    rouge pour faux, cadre noir quand le modèle s'écarte du classement du moment.</p>
    <div id="c9"></div>
    ${bloc("Où regarder",
      `Le nombre de cadres noirs : il n'y en a que ${k.cas - k.meme_nom_que_le_naif} sur ` +
      `${k.cas}, encore moins que chez les pilotes. Et la ligne 2024, rouge sur ses trois ` +
      "premières cases : le modèle a maintenu Red Bull champion pendant les deux tiers de la " +
      "saison alors que McLaren était en train de les dépasser.")}
    ${bloc("Ce qu'on en conclut",
      `Le pari n'a pas payé. Le modèle trouve ${k.modele_bon_nom} bonnes réponses sur ${k.cas} ` +
      `contre ${k.naif_bon_nom} au bon sens, et il recopie le classement ` +
      `${k.meme_nom_que_le_naif} fois sur ${k.cas}, soit encore plus souvent que sur le titre ` +
      `pilote. Il garde son seul avantage habituel, le Brier (${n3(k.brier_modele)} contre ` +
      `${n3(k.brier_naif)}), parce qu'il exprime une incertitude là où le bon sens répond ` +
      "100 % ou 0 %. C'est la même limite, démontrée une seconde fois sur une autre cible, " +
      "ce qui la rend plus solide.")}
  </div>
</section>

<section>
  <div class="num">09</div>
  <h2>Pourquoi le plafond est si bas</h2>
  <p>Un oracle qui connaît les forces réelles de la saison ne trouve le champion que
  <b>${t.oracle} fois sur ${t.cas}</b>. Entre regarder le classement, qui en trouve ${t.naif},
  et connaître l'avenir, qui en trouve ${t.oracle}, il n'y a qu'un seul cas d'écart.</p>
  <div class="chart rv">
    <table><thead><tr><th>Saison</th><th class="r">écart final champion / dauphin</th>
    <th class="r">podiums partis au-delà de P5</th>
    <th class="r">top 3 de la grille ayant abandonné</th></tr></thead><tbody>
    ${D.podium.map(r => {
      const e = D.ecarts_titre[String(r.saison)];
      return `<tr><td><b>${r.saison}</b> : ${e.champion} devant ${e.dauphin}</td>
        <td class="r">${e.ecart} pts</td><td class="r">${pct(r.surprises)}</td>
        <td class="r">${pct(r.casse)}</td></tr>`;
    }).join("")}
    </tbody></table>
    ${bloc("Où regarder",
      "La colonne des écarts finaux : 2 points en 2025, 8 en 2021, mais 290 en 2023. Trois " +
      "saisons sur cinq étaient pliées bien avant la fin. Il ne restait que deux vraies " +
      "bagarres à prédire.")}
    ${bloc("Ce qu'on en conclut",
      "Entre 8 et 21 % des podiums reviennent à un pilote parti au-delà de la cinquième place, " +
      "et jusqu'à 12 % du top 3 de la grille abandonne avant l'arrivée. Aucune variable connue " +
      "avant le départ ne peut attraper cela. Une bonne partie de ce qui reste tient au " +
      "sport lui-même, à ce qu'une course garde d'imprévisible.")}
  </div>
</section>

<section>
  <div class="num">10</div>
  <h2>Où se situe ce modèle</h2>
  <p>Un AUC ne veut rien dire tout seul. Voici les paliers, bornés d'un côté par le plancher,
  ne rien faire du tout, et de l'autre par le plafond mesuré avec l'oracle, avec la ligne où
  tombe ce modèle.</p>
  <div class="chart rv">
    <h3>Podium : écart d'AUC contre la grille seule</h3>
    <table><thead><tr><th>Niveau</th><th class="r">écart</th><th>lecture</th></tr></thead><tbody>
    <tr><td>Nul</td><td class="r">&le; 0</td><td>le modèle n'apporte rien</td></tr>
    <tr><td>Moyen</td><td class="r">+0,005 à +0,015</td><td>l'intervalle contient zéro</td></tr>
    <tr class="here"><td><b>Bon &larr; ici</b></td><td class="r"><b>+0,02 à +0,03</b></td>
      <td>${sgn(p.gap_mean)} mesuré, intervalle excluant zéro</td></tr>
    <tr><td>Excellent</td><td class="r">+0,04 et plus</td><td>jamais atteint ici</td></tr>
    </tbody></table>
    <h3 style="margin-top:30px">Titre : Brier sur le vrai champion, plus bas vaut mieux</h3>
    <table><thead><tr><th>Niveau</th><th class="r">Brier</th><th>lecture</th></tr></thead><tbody>
    <tr><td>Nul</td><td class="r">&ge; ${n3(t.brier_naif)}</td><td>pire que le bon sens</td></tr>
    <tr class="here"><td><b>Moyen &larr; ici</b></td><td class="r"><b>0,25 à 0,30</b></td>
      <td>${n3(t.brier_modele)} mesuré, à peine sous le bon sens</td></tr>
    <tr><td>Bon</td><td class="r">0,20 à 0,25</td><td></td></tr>
    <tr><td>Excellent</td><td class="r">&le; 0,18</td>
      <td>le plafond absolu est ${n3(t.brier_oracle)}</td></tr>
    </tbody></table>
  </div>
</section>

<section>
  <div class="num">11</div>
  <h2>Ce que ce modèle ne fait pas</h2>
  <ul>
  <li><b>Il ne bat pas le bon sens sur le titre.</b> ${t.modele} bonnes réponses sur ${t.cas}
    contre ${t.naif}, et ${n1(t.mae_modele)} points d'erreur moyenne sur les points finaux
    contre ${n1(t.mae_naif)} pour une simple extrapolation du rythme actuel.</li>
  <li><b>Il est le moins performant avant la saison</b>, c'est-à-dire au seul moment où il n'a rien
    à lire dans un classement : ${pm0.model_correct} sur ${pm0.cases}, contre
    ${pm0.current_leader_correct} au bon sens.</li>
  <li><b>Il ignore les essais libres et la météo.</b> Depuis octobre 2026, l'archive de
    chronométrage de la F1 exige un abonnement payant : les temps au tour des essais et la
    météo des séances sont devenus inaccessibles. C'est une limite subie.</li>
  <li><b>Il n'attribue pas le point du meilleur tour</b> dans la simulation du titre. Ce point
    a existé de 2019 à 2024, et il représente ${n1(mt.points_par_saison)} points par saison que
    le simulateur ne distribue jamais, faute de la moindre variable sur les pneus ou la
    stratégie de fin de course. Et ces points ne tombent pas au hasard :
    ${pct(mt.part_au_podium)} vont à un pilote du podium de la même course, et deux pilotes en
    ont pris ${pct(mt.part_des_deux_premiers)} à eux seuls. Les ignorer retire donc des points
    surtout à ceux qui jouent le titre.</li>
  <li><b>Cinq saisons ne suffisent pas</b> à départager le modèle et le bon sens sur le titre.
    Cela ne fait que ${t.cas} cas, et dans plusieurs d'entre eux le favori change selon la
    graine aléatoire.</li>
  <li><b>La saison 2025 n'est plus tout à fait un test propre.</b> Chaque idée gardée devait se
    confirmer sur elle, et chaque confirmation la consulte une fois de plus : la difficulté à
    doubler du circuit, le mélange avec la régression logistique, les hyperparamètres, les cinq
    leviers de représentation, la monotonie par-dessus les rangs. Le protocole impose ces
    lectures avant d'adopter quoi que ce soit, et elles ont un coût. La seule saison sur
    laquelle rien n'a jamais été réglé est 2026, gardée pour un test final unique.</li>
  </ul>
</section>
`; }

/* Les libelles des tableaux viennent des fichiers de sortie, ecrits en francais
   par les scripts Python. Les traduire ici garde une source unique cote donnees.
   Un libelle inconnu ressort tel quel, et verifie_dashboard.py le signale. */
const LIBELLES = {
  "référence (valeurs absolues)": "reference (absolute values)",
  "rangs dans la course (en remplacement)": "ranks within the race (replacing)",
  "rangs dans la course (en plus)": "ranks within the race (added on top)",
  "XGBRanker groupé par course": "XGBRanker grouped by race",
  "contraintes de monotonie": "monotonic constraints",
  "rangs + monotonie": "ranks + monotonicity",
  "era_flag vers annees_depuis_reset": "era_flag to years_since_reset",
  "ELO écurie débridé (K>=48)": "team Elo left unclamped (K>=48)",
  "débutants à 1420": "rookies start at 1420",
  "débutants à 1460": "rookies start at 1460",
  "abandons : mémoire 3 courses": "retirements: 3-race window",
  "abandons : mémoire 10 courses": "retirements: 10-race window",
  "abandons : oubli progressif (2)": "retirements: exponential decay (2)",
  "abandons : oubli progressif (5)": "retirements: exponential decay (5)",
  "abandons : oubli progressif (10)": "retirements: exponential decay (10)",
  "circuit : SANS difficulté à doubler": "circuit: WITHOUT overtaking difficulty",
  "circuit : + historique du pilote": "circuit: + driver history at that track",
  "Place sur la grille": "Grid position",
  "Rang aux points cette saison": "Points rank this season",
  "Rang d'ELO de l'écurie": "Team Elo rank",
  "Écart à la pole": "Gap to pole",
  "Rang d'ELO du pilote": "Driver Elo rank",
  "Places gagnées récemment": "Places gained recently",
  "Expérience du pilote": "Driver experience",
  "Difficulté à doubler du circuit": "Overtaking difficulty of the circuit",
  "Numéro de la course": "Race number",
  "Taux d'abandon récent": "Recent retirement rate",
  "Ère 2022+": "2022+ era",
  "dimanche soir de la course précédente": "Sunday evening of the previous race",
  "samedi, après les qualifications": "Saturday, after qualifying",
  "un an à l'avance (calendrier)": "a year ahead (the calendar)",
  "grille seule": "grid alone",
  "XGBoost normalisé par course": "XGBoost normalised per race",
  "logistique 11 variables": "logistic, 11 features",
  "logistique 11 variables (+ année de validation)": "logistic, 11 features (+ validation year)",
  "logistique 3 variables": "logistic, 3 features",
  "pire": "worse",
  "mieux": "better",
  "dans le bruit": "within noise"
};
const LIB = s => (LANG === "fr" || LIBELLES[s] === undefined) ? s : LIBELLES[s];

function sectionsEN() { return `
<section>
  <div class="num">WHAT THESE NUMBERS SAY</div>
  <h2>Formula 1 is decided on Saturday</h2>
  <p>${motF(D.data.seasons).replace(/^./, c => c.toUpperCase())} seasons, ${milliers(D.data.rows)} driver-race entries, and a model
  trained on the past that gets the same question every Saturday night: who finishes on the
  podium tomorrow?</p>
  <p>It answers better than the starting grid does. Across ${p.races} races it leads by
  ${sgn(p.gap_mean)} of AUC, with a confidence interval running from ${sgn(p.interval[0])} to
  ${sgn(p.interval[1])} that excludes zero. That is roughly ${foisLeBruit} times the
  seed-to-seed noise. On average precision, which only looks at the sharp end, the margin is
  much the same: ${n4(D.test_2025.precision)} against ${n4(D.test_2025.precision_grille)} in
  2025.</p>
  <p>In answering, the model also says three things about the sport itself.</p>
  <p><b>Races are won on Saturday.</b> ${pct(D.part_samedi, 1)} of the decision rides on the two
  qualifying features, grid position and gap to pole. In 2025 the grid on its own already calls
  the podium at ${n4(D.test_2025.grille)}.</p>
  <p><b>The car counts for ${n1(vpart("elo_team_rk") / vpart("elo_driver_rk"))} times what the
  driver does.</b> Team Elo rank carries ${pct(vpart("elo_team_rk"), 1)} of the decision, driver
  Elo rank ${pct(vpart("elo_driver_rk"), 1)}. The feature built to isolate raw talent, the
  team-mate duel in identical machinery, cost ${sgn(coeq.ap_ecart)} of average precision the day
  it was tested.</p>
  <p><b>The championship is settled before it is raced.</b> An oracle that already knows how the
  season turns out picks the champion ${t.oracle} times out of ${t.cas}. Simply reading who
  leads the standings picks ${t.naif}. ${ecartOracle === 1 ? "A single case separates"
  : ecartOracle + " cases separate"} common sense from knowing the future. That is why the title
  forecast lands on the same name as common sense in ${t.meme_nom} cases out of ${t.cas}, and
  ${k.meme_nom_que_le_naif} out of ${k.cas} among the constructors.</p>
  <p>One last number ties the other three together. That same oracle, the one that already knows
  how the season turns out, tops out at ${n4(oracleMax)} of AUC on the podium. The
  Saturday-night model reaches ${n4(D.test_2025.modele)}. <b>Knowing who is fast counts for less
  than knowing where they start</b>: in one line, that is what these ${motF(D.data.seasons)}
  seasons say about Formula 1.</p>
  <p>The rest of this page works through those findings, the ideas tried in search of more, and
  the limits that stay.</p>
</section>

<section>
  <div class="num">EXPLORE</div>
  <h2>Every race, one by one</h2>
  <p>Everything else on this page is an average. You cannot check an average, and you cannot
  feel one. So here is the opposite: pick a season and a Grand Prix, and see what the model said
  before the race was run. All ${Object.values(D.courses).flat().length} races of the five test
  seasons are here, misses and all.</p>
  <p>The model talking here has never seen the season on screen: to score 2023 it learned on
  2018 through 2021 and stopped on 2022. That is the rule of this project, and it holds for this
  screen too.</p>
  <div class="chart rv" id="w0">
    <h3>What the model called, and what actually happened</h3>
    <p class="what"><b>What this screen shows.</b> One row per driver, sorted by the podium
    chance the model gave them. On the left, where they really finished. The blue bar is the
    probability once qualifying is in, on Saturday night. The grey tick is that same probability
    worked out <i>before the weekend</i>, by a model with no grid position and no gap to pole.
    The distance between bar and tick is exactly what qualifying taught the model about that
    driver, that weekend.</p>
    <div class="legend">
      <span><i style="background:var(--s1)"></i>After qualifying, the published model</span>
      <span><i style="background:var(--ink2);width:4px;border-radius:2px"></i>Before the weekend, no qualifying</span>
      <span><i style="background:var(--red)"></i>Actually finished on the podium</span>
    </div>
    <div class="expl" id="expl"></div>
    ${bloc("Where to look",
      "The dotted line splits the three drivers the model picks from the rest of the field. " +
      "Count the red dots above it: that is the score shown on the right. Then look at the grey " +
      "ticks. A tick well to the left of its bar means the model doubted that driver before " +
      "qualifying and changed its mind on Saturday. A tick to the right of the bar means the " +
      "reverse: qualifying pushed that driver down.")}
    ${bloc("What to make of it",
      "This screen is here to be picked apart. Try the 2021 Hungarian Grand Prix, won by " +
      "Esteban Ocon from eighth on the grid, or Sao Paulo 2024, won by Max Verstappen from " +
      "seventeenth: the model stood no chance, and it claims otherwise nowhere. Races like " +
      "these are why, depending on the season, " + pct(surpMin) + " to " + pct(surpMax) +
      " of podiums go to a driver starting outside the top five, and why even an oracle that " +
      "knew the final standings would do little better.")}
  </div>
</section>

<section>
  <div class="num">01</div>
  <h2>The podium against the starting grid</h2>
  <div class="chart rv" id="w1">
    <h3>AUC by season: the model, the grid, and an oracle that cheats</h3>
    <p class="what"><b>What this chart shows.</b> One line per season. AUC measures the ability
    to <i>rank</i>: 0.5 is a coin toss, 1.0 is perfect. Three markers sit on each line: the grid
    on its own, the model, and an oracle handed the average finishing position each driver will
    end up with across the whole season. That oracle is impossible in real life; it is here only
    to show where the ceiling sits.</p>
    <div class="legend">
      <span><i style="background:var(--s2)"></i>Starting grid alone, the mark to beat</span>
      <span><i style="background:var(--s1)"></i>The model</span>
      <span><i style="background:transparent;border:2px solid var(--ink2)"></i>Oracle that cheats</span>
    </div>
    <div id="c1"></div>
    ${bloc("Where to look",
      "Follow the small hollow circle, the oracle. On every line it sits to the left of the " +
      "orange dot, or level with it. Put plainly, a model handed the real pecking order of the " +
      "entire season would still fall short of the plain Saturday grid. The blue dot of the " +
      "model sits clearly to the right of both.")}
    ${bloc("What to make of it",
      `The model's gain of ${sgn(p.gap_mean)} is a hard one to come by: knowing the final ` +
      "standings will not buy it. Whether it is real is the next question. On the 2025 season " +
      `alone the confidence interval runs from ${sgn(D.test_2025.ic[0])} to ` +
      `${sgn(D.test_2025.ic[1])} and still contains zero: twenty-four races are too few to ` +
      `measure a margin this size. Pool the ${p.races} races of the five seasons and it ` +
      "excludes zero. One caveat holds: 2021 to 2024 were used to choose the features, so the " +
      "pooled figure is partly in-sample. " +
      (exclutZero(ecGrille.precision_moyenne)
        ? "Worth noting: the grid also loses on average precision, by " +
          sgn(-ecGrille.precision_moyenne[0]) + " over 2021-2024, interval from " +
          sgn(-ecGrille.precision_moyenne[2]) + " to " + sgn(-ecGrille.precision_moyenne[1]) +
          ", which excludes zero as well."
        : "On average precision the margin against the grid still contains zero: the claim on " +
          "this page covers AUC alone and should be left there."))}
  </div>
</section>

<section>
  <div class="num">02</div>
  <h2>What the model leans on</h2>
  <p>Each bar is the share of the decision carried by one feature, measured with SHAP, averaged
  over five seeds, on the 2025 season. It answers the obvious question:
  &ldquo;what is it actually looking at?&rdquo;</p>
  <div class="chart rv" id="w2">
    <h3>Share of each feature in the decision</h3>
    <p class="what"><b>What this chart shows.</b> The longer the bar, the harder the model leans
    on that feature. Colour says when the information lands: orange for what only arrives on
    Saturday, after qualifying, blue for what is already on hand by the Sunday night of the
    previous race.</p>
    <div class="legend">
      <span><i style="background:var(--s2)"></i>Known on Saturday, after qualifying</span>
      <span><i style="background:var(--s1)"></i>Known before the weekend</span>
    </div>
    <div id="c2"></div>
    ${bloc("Where to look",
      "The two orange bars. Between them they carry " +
      `<b>${pct(D.part_samedi, 1)}</b> of the decision, and grid position alone accounts for ` +
      `<b>${pct(D.variables[0].part, 1)}</b>. Everything else, the Elo ranks, experience, ` +
      `retirements, shares out the remaining ${pct(1 - D.part_samedi, 1)}.`)}
    ${bloc("What to make of it",
      "This model is first of all a sharpened starting grid, and that explains the rest of the " +
      "page. The title forecast has to drop those two features, since the grid of a race six " +
      "months away is unknown to everyone. It gives up half of what makes the model work. The " +
      "limit follows from the nature of the problem: a starting grid six months ahead is " +
      "unknowable to anyone.")}
  </div>
</section>

<section>
  <div class="num">03</div>
  <h2>Does it learn too much, or too little?</h2>
  <p>A model can fail in two opposite ways. It can <b>overfit</b>, memorising the training
  seasons and then falling apart on a new one. It can also <b>underfit</b>, stay too simple and
  miss what was there to see. Two measurements settle it.</p>

  <div class="chart rv" id="w3">
    <h3>The gap between what it knows by heart and what it really achieves</h3>
    <p class="what"><b>What this chart shows.</b> For each test season, two dots: on the right
    in red its score on the seasons it learned, on the left in blue its score on the new season.
    The red bar between them is the gap. A huge gap means it is reciting from memory.</p>
    <div class="legend">
      <span><i style="background:var(--bad)"></i>On the seasons it learned</span>
      <span><i style="background:var(--s1)"></i>On the new season, which is what counts</span>
    </div>
    <div id="c3"></div>
    ${bloc("Where to look",
      "How long the red bars are, reading top to bottom. They shrink steadily: " +
      `${sgn(ap[0].ecart)} in ${ap[0].saison}, when the model had just ` +
      `${ap[0].saisons_apprises} seasons to learn from, against ${sgn(apN.ecart)} in ` +
      `${apN.saison} with ${apN.saisons_apprises} seasons.`)}
    ${bloc("What to make of it",
      "It overfits mildly, and less and less as it gets more to chew on. Early stopping does " +
      `its job: of the 300 trees it is allowed, it keeps ${n1(apN.arbres)}, so it halts well ` +
      "before it has time to memorise noise. Nothing here calls for a simpler model.")}
  </div>

  <div class="chart rv" id="w4">
    <h3>Is it short of data?</h3>
    <p class="what"><b>What this chart shows.</b> The test is always 2025, with more and more
    seasons to learn from, one through six. A curve still climbing on the right would mean more
    years are worth collecting. A flat one means the model has already drawn everything these
    features can give.</p>
    <div id="c4"></div>
    ${bloc("Where to look",
      "How high the blue curve sits as it travels right. It barely moves: with one season " +
      `learned the model reaches ${n4(cb[0].auc_2025)}, and with ` +
      `${cb[cb.length - 1].saisons} seasons it reaches ${n4(cb[cb.length - 1].auc_2025)}. ` +
      `From its lowest point to its highest, the whole curve fits inside ` +
      `${n4(Math.max(...cb.map(c => c.auc_2025)) - Math.min(...cb.map(c => c.auc_2025)))} ` +
      "of AUC. The dotted orange line further down marks what the starting grid gives on its " +
      "own.")}
    ${bloc("What to make of it",
      "Adding seasons buys almost nothing. The model already sits at the ceiling of what these " +
      "features allow, and collecting 2014 through 2017 would be wasted effort. What it lacks " +
      "is better features. The next section shows everything tried on that front.")}
  </div>
</section>

<section>
  <div class="num">04</div>
  <h2>What was tried, and what survived</h2>
  <p>Each feature idea is tested on the 2021 to 2024 seasons, matched against the reference seed
  by seed. Skip that precaution and a margin of 0.001 of AUC is indistinguishable from chance.
  The rule was fixed in advance: keep only what improves.</p>
  <p>Out of ${testees.length} ideas, <b>one came through</b>: the overtaking difficulty of the
  circuit, meaning the average distance between grid and finish at earlier editions of that
  Grand Prix. It now belongs to the reference, and the first row of the table shows what
  dropping it costs. The other ${testees.length - 1} rows are the ideas that were rejected,
  ${pires} of them measurably harmful.</p>
  <div class="chart rv">
    <table><thead><tr><th>Variant tested</th><th class="r">podium AUC</th>
      <th class="r">margin &plusmn; error</th><th class="r">points error (title)</th>
      <th>verdict</th></tr></thead><tbody>
    ${D.experiences.map(r => {
      const cls = r.verdict === "pire" ? "pire" : (r.verdict === "mieux" ? "ok" : "bruit");
      if (r.variante === "reference")
        return `<tr><td><b>reference (the current model)</b></td><td class="r"><b>${n4(r.auc)}</b></td>
          <td class="r">&middot;</td><td class="r"><b>${n2(r.mae)}</b></td><td>&middot;</td></tr>`;
      return `<tr><td>${LIB(r.variante)}</td><td class="r">${n4(r.auc)}</td>
        <td class="r">${sgn(r.auc_ecart)} &plusmn; ${n4(r.auc_marge)}</td>
        <td class="r">${sgn(r.mae_ecart, 2)}</td>
        <td><span class="tag ${cls}">${LIB(r.verdict)}</span></td></tr>`;
    }).join("")}
    </tbody></table>
    ${bloc("Where to look",
      "The verdict column. &ldquo;Worse&rdquo; means the negative effect clears the margin of " +
      "error, so the variant genuinely damages the model. That covers " +
      `${pires} of them. &ldquo;Within noise&rdquo; means the margin is smaller than the error, ` +
      "so nothing can be concluded either way.")}
    ${bloc("What to make of it",
      "The most promising idea was the car's qualifying pace, " +
      "<code>team_pace_quali</code>, meant to capture the raw speed of each car over the last " +
      "five races. It comes out measurably bad, title forecast included, which is the very " +
      "place it was built to help: team Elo and the points already scored most likely say the " +
      "same thing, and it piles noise on top. The one that worked is far humbler: knowing that " +
      "at Monaco you cannot pass and at Spa you can. " +
      ((() => {
        const r = testees.find(x => x.variante.startsWith("circuit : SANS"));
        return r && r.verdict !== "pire"
          ? "A caveat has appeared since, and it stands here in plain sight: dropping the " +
            "feature used to cost something measurable before the Elo strengths became ranks, " +
            `and it now costs ${sgn(r.ap_ecart)} &plusmn; ${n4(r.ap_marge)} of average ` +
            "precision, a margin that has fallen back inside the error bars. The ranks have " +
            "probably soaked up part of what it brought. It stays in the model, with no fresh " +
            "look at 2025 to rescue it. "
          : "Its effect concentrates at the sharp end, where ranking is hardest. ";
      })()) +
      "A negative result measured properly beats an untested hunch, and " +
      `${testees.length - 1} negative results make for an honest selection.`)}
  </div>
</section>

<section>
  <div class="num">05</div>
  <h2>Does XGBoost earn its complexity?</h2>
  <p>A stock interview question, and the number beats the opinion. XGBoost, its 300 trees and
  its ${D.variables.length} features, goes up against a logistic regression, a plain straight
  line, trained exactly the same way. Then against a logistic regression cut down to <b>three
  features</b>: grid position, gap to pole, and points already scored.</p>
  <div class="chart rv" id="w7">
    <h3>Two measures, two opposite verdicts</h3>
    <p class="what"><b>What this chart shows.</b> The same six models, measured on the 2021 to
    2024 seasons. On the left AUC, which scores the ability to rank the whole field. On the
    right average precision, which only looks at the sharp end, where podiums are decided. The
    dotted blue line marks XGBoost in each panel.</p>
    <div class="legend">
      <span><i style="background:var(--s1)"></i>XGBoost</span>
      <span><i style="background:var(--s3)"></i>Logistic regression</span>
      <span><i style="background:var(--s2)"></i>Starting grid alone</span>
    </div>
    <div id="c7"></div>
    ${bloc("Where to look",
      "Compare where the green dots sit from one panel to the other. On the left, on AUC, they " +
      "fall to the left of the blue line: XGBoost leads. On the right, on average precision, " +
      "they all cross over. The simplest of the six, the three-feature model, travels furthest " +
      "right.")}
    ${bloc("What to make of it", (() => {
      const aucNet = exclutZero(ecL3.auc), apNet = exclutZero(ecL3.precision_moyenne);
      let txt = `Across these four seasons XGBoost leads the three-feature line on AUC by `
        + `${sgn(-ecL3.auc[0])}, and that margin runs from ${sgn(-ecL3.auc[2])} to `
        + `${sgn(-ecL3.auc[1])}: `
        + (aucNet ? "it <b>clears the error bars</b>. " : "it contains zero. ");
      txt += `On average precision, which only looks at the sharp end, the margin is `
        + `${sgn(ecL3.precision_moyenne[0], 3)} in favour of the line, running from `
        + `${sgn(ecL3.precision_moyenne[1], 3)} to ${sgn(ecL3.precision_moyenne[2], 3)}: `
        + (apNet ? "it clears the error bars too. " : "it contains zero, so the two models are "
          + "level on that measure. ");
      txt += aucNet && !apNet
        ? "This verdict flipped partway through the project, and the reason is what matters. "
          + "While the Elo strengths and the points scored were still absolute values, three "
          + "hundred trees and a three-feature line were indistinguishable: the AUC lead stayed "
          + "inside the error bars and the line won clearly on average precision. Once those "
          + "three features became ranks within the race, the AUC lead cleared the error bars "
          + "and the deficit on average precision vanished. The next chart shows where that "
          + "deficit came from."
        : "Across the tuning seasons, little separates a three-feature line from three hundred "
          + "trees. For a model of this size that is an uncomfortable result, and the next "
          + "chart explains why it is worth digging further.";
      return txt;
    })())}
  </div>

  <div class="chart rv" id="w8">
    <h3>The simple model's edge fades once the data arrives</h3>
    <p class="what"><b>What this chart shows.</b> That same average-precision margin, season by
    season, ordered by how much training data was on hand. Above the line, the logistic
    regression leads. Below it, XGBoost does.</p>
    <div id="c8"></div>
    ${bloc("Where to look",
      "The slope. The curve starts well above the line and crosses it. In 2021, with two " +
      "seasons learned, the logistic regression leads XGBoost by " +
      n1(fonte[0].d * 100) + " hundredths. In 2025, with six seasons, XGBoost is ahead by " +
      n1(-fonte[fonte.length - 1].d * 100) + " hundredths.")}
    ${bloc("What to make of it",
      "XGBoost earns its complexity once it is fed, and the seasons used to tune the model are " +
      "exactly the ones where it was hungriest. On the first two the logistic regression " +
      "leads; from the fourth onwards the order flips and the gap widens. The next section " +
      "runs into the same mechanism four times over: whatever simplifies the model helps while " +
      "data is scarce. One caveat: five seasons make five points, the slope is clear and it " +
      "cannot be tested.")}
  </div>
</section>

<section>
  <div class="num">06</div>
  <h2>How far can the score be pushed?</h2>
  <p>The ${testees.length} ideas in section 04 all concerned the <i>choice</i> of features. Two
  families were left untouched: the <i>form</i> of the model, and the <i>representation</i> of
  the problem. The table below covers the second, ${D.leviers.reglage.length - 1} ideas measured
  seed by seed; the first comes just after. Same rule both times: improve on 2021-2024, then
  confirm on 2025, which fed into no choice.</p>
  <div class="chart rv">
    <table><thead><tr><th>Lever</th>
      <th class="r">AUC 2021-2024</th><th class="r">precision 2021-2024</th>
      <th class="r">AUC 2025</th><th class="r">precision 2025</th>
      <th>verdict</th></tr></thead><tbody>
    ${D.leviers.reglage.map(r => {
      const c = D.leviers.confirmation.find(x => x.nom === r.nom) || {};
      if (r.verdict_auc === "reference")
        return `<tr><td><b>${LIB(r.nom)}</b></td><td class="r"><b>${n4(r.auc)}</b></td>
          <td class="r"><b>${n4(r.ap)}</b></td><td class="r"><b>${n4(c.auc)}</b></td>
          <td class="r"><b>${n4(c.ap)}</b></td><td>&middot;</td></tr>`;
      const garde = r.retenu === true;
      const cel = (d, m, v) => {
        const net = v === "MIEUX" || v === "PIRE";
        return `<td class="r ${v === "MIEUX" ? "ok" : (v === "PIRE" ? "pire" : "")}">`
          + (net ? "<b>" : "") + `${sgn(d)} &plusmn; ${n4(m)}` + (net ? "</b>" : "") + "</td>";
      };
      return `<tr><td>${LIB(r.nom)}</td>`
        + cel(r.d_auc, r.marge_auc, r.verdict_auc) + cel(r.d_ap, r.marge_ap, r.verdict_ap)
        + cel(c.d_auc, c.marge_auc, c.verdict_auc) + cel(c.d_ap, c.marge_ap, c.verdict_ap)
        + `<td><span class="tag ${garde ? "ok" : "pire"}">${garde ? "kept" : "rejected"}</span></td></tr>`;
    }).join("")}
    </tbody></table>
    ${bloc("Where to look",
      "The last two columns. A lever that wins on 2021-2024 and turns neutral on 2025 was tuned " +
      "on the seasons where the model was short of data, and stops earning its place once the " +
      "model is fed. <b>Watch the last row</b>, green four times and rejected all the same. " +
      "This table measures everything against the <i>old</i> model: the combination wins there " +
      "because the ranks win. The only question that counts is whether monotonicity adds " +
      "anything <i>on top of the ranks</i>, and that gets measured against the model that was " +
      `kept. Answer: ${sgn(monoR.d_ap)} &plusmn; ${n4(monoR.marge_ap)} of precision on ` +
      `2021-2024, then ${sgn(monoC.d_ap)} &plusmn; ${n4(monoC.marge_ap)} on 2025. The margin ` +
      "flips sign and clears the error bars, the wrong way round.")}
    ${bloc("What to make of it",
      "One idea alone held up: give each driver their rank among the entrants of <i>their " +
      "own</i> race. The strongest feature in the model, grid position, is already a rank " +
      "within the race. The Elo strengths and the points scored had stayed absolute values, on " +
      "a scale that drifts from season to season: an Elo of 1700 means one thing in 2018 and " +
      "another in 2025, and the number of points handed out moves with the calendar. Putting " +
      "them all on one scale won on both measures and at both stages. " +
      `There is a cost, and here it is: across 2021-2024 the count of podiums found drops by ` +
      `${n1(Math.abs(rangs.d_podiums))} out of ${n0(refLev.podiums)}. The overall ordering ` +
      "improves while the very top of the sort slips a little, and only on the oldest seasons: " +
      "on 2025 that count holds still.")}
    ${bloc("The three failures are worth reading",
      "<b>The ranker.</b> Asking XGBoost to optimise the order inside each race looked like the " +
      "obvious fix: today the model answers some twenty independent yes-or-no questions per " +
      "Grand Prix. It comes out measurably worse everywhere. Optimising the order within a race " +
      "damages the comparison between races, and that is what AUC measures. " +
      "<b>Monotonicity.</b> Imposing the obvious physical direction, where starting further " +
      "back cannot raise podium chances, gives the largest precision gain in the project on " +
      "2021-2024, and that gain reverses on 2025 (the detail sits just above). " +
      `<b>Hyperparameters and the blend with the logistic regression.</b> Same story: ` +
      `${(D.variantes.battent || {}).average_precision || 30} configurations out of ` +
      `${(D.variantes.battent || {}).sur || 40} beat the reference on precision over ` +
      "2021-2024, and none survives 2025.")}
    ${bloc("And this is the firmest result on the page",
      "Four independent attacks, aimed at the form of the model, at its settings and at its " +
      "representation, land in exactly the same place: whatever simplifies or constrains the " +
      "model helps while data is scarce, and stops helping once there is enough. The complexity " +
      "of XGBoost is a question of data volume, and it sorts itself out as the seasons pile up. " +
      "For 2026, trained on seven seasons, none of these levers will serve.")}
  </div>
</section>

<section>
  <div class="num">07</div>
  <h2>The ${t.cas} championship calls</h2>
  <p>Five seasons, four forecast moments each: before the start, then after 6, 12 and 18
  races.</p>
  <div class="chart rv" id="w5">
    <h3>Who the model calls champion, and whether it was right</h3>
    <p class="what"><b>What this chart shows.</b> One cell per forecast, with the name called
    and the probability attached. Green means the right driver, red the wrong one. A black frame
    marks the cases where the model dared to name someone other than the leader of the standings
    at that moment.</p>
    <div id="c5"></div>
    ${bloc("Where to look",
      "Two things. First the 2025 row, red the whole way across: it is the one genuinely " +
      "contested season of the five, and the model missed it at all four moments. Then the " +
      `count of black frames, which is how often it strayed from the standings. There are ` +
      `${t.cas - t.meme_nom} out of ${t.cas}.`)}
    ${bloc("What to make of it",
      `${t.meme_nom} times out of ${t.cas}, the model copies the standings. A five-thousand-draw ` +
      "simulation, Elo ratings, gradient boosting, all of it to end up saying that whoever " +
      "leads will win. That is the central finding of this project, and it is published as it " +
      "stands.")}
  </div>

  <div class="chart rv" id="w6">
    <h3>What chance did it give the driver who actually won?</h3>
    <p class="what"><b>What this chart shows.</b> One curve per season. At each forecast moment,
    the probability the model gave the driver who ends up champion in December. A curve climbing
    towards 100% is a model talking itself into the right name.</p>
    <div id="c6"></div>
    ${bloc("Where to look",
      "The 2025 curve. It is the only one heading down: the further the season went, the less " +
      "the model believed in Norris. The name it was talking itself into was Piastri.")}
    ${bloc("What to make of it",
      "The other four curves do climb towards 100%, and those are exactly the seasons " +
      "Verstappen was crushing: there was nothing there to predict. The one close season is the " +
      "one the model gets wrong.")}
  </div>
</section>

<section>
  <div class="num">08</div>
  <h2>And the constructors' title?</h2>
  <p>The bet was a reasonable one: a team runs two cars, so its total averages two drivers, the
  noise halves and the margins should come out cleaner. Same model, same simulation, same
  settings carried straight over from the drivers' title, with nothing tuned on the
  constructors.</p>
  <div class="chart rv" id="w9">
    <h3>The ${k.cas} constructors' title calls</h3>
    <p class="what"><b>What this chart shows.</b> Exactly the same reading as for the drivers.
    One cell per forecast, with the team called and the probability. Green for right, red for
    wrong, a black frame when the model strays from the standings of the moment.</p>
    <div id="c9"></div>
    ${bloc("Where to look",
      `The count of black frames: just ${k.cas - k.meme_nom_que_le_naif} out of ${k.cas}, ` +
      "fewer still than among the drivers. And the 2024 row, red across its first three cells: " +
      "the model held Red Bull as champion through two thirds of the season while McLaren were " +
      "reeling them in.")}
    ${bloc("What to make of it",
      `The bet failed to pay off. The model gets ${k.modele_bon_nom} right out of ${k.cas} ` +
      `against ${k.naif_bon_nom} for common sense, and it copies the standings ` +
      `${k.meme_nom_que_le_naif} times out of ${k.cas}, more often still than on the drivers' ` +
      `title. It keeps its one usual advantage, the Brier score (${n3(k.brier_modele)} against ` +
      `${n3(k.brier_naif)}), because it expresses uncertainty where common sense answers 100% ` +
      "or 0%. It is the same limit, shown a second time on another target, which makes it " +
      "firmer.")}
  </div>
</section>

<section>
  <div class="num">09</div>
  <h2>Why the ceiling sits so low</h2>
  <p>An oracle that knows the real strengths of the season picks the champion only
  <b>${t.oracle} times out of ${t.cas}</b>. Between reading the standings, which picks ${t.naif},
  and knowing the future, which picks ${t.oracle}, there is a single case of daylight.</p>
  <div class="chart rv">
    <table><thead><tr><th>Season</th><th class="r">final gap champion / runner-up</th>
    <th class="r">podiums from outside the top 5</th>
    <th class="r">grid top 3 that retired</th></tr></thead><tbody>
    ${D.podium.map(r => {
      const e = D.ecarts_titre[String(r.saison)];
      return `<tr><td><b>${r.saison}</b>: ${e.champion} over ${e.dauphin}</td>
        <td class="r">${e.ecart} pts</td><td class="r">${pct(r.surprises)}</td>
        <td class="r">${pct(r.casse)}</td></tr>`;
    }).join("")}
    </tbody></table>
    ${bloc("Where to look",
      "The column of final gaps: 2 points in 2025, 8 in 2021, and 290 in 2023. Three seasons " +
      "out of five were settled long before the end. That leaves two real fights to predict.")}
    ${bloc("What to make of it",
      "Between 8 and 21% of podiums go to a driver starting outside the top five, and up to 12% " +
      "of the grid's top 3 retires before the finish. No feature known before the start can " +
      "catch that. A good share of what is left belongs to the sport itself, to what a race " +
      "keeps of the unpredictable.")}
  </div>
</section>

<section>
  <div class="num">10</div>
  <h2>Where this model stands</h2>
  <p>An AUC means nothing on its own. Here are the bands, floored at one end by doing nothing at
  all and capped at the other by the ceiling measured with the oracle, with the row where this
  model falls.</p>
  <div class="chart rv">
    <h3>Podium: AUC margin against the grid alone</h3>
    <table><thead><tr><th>Level</th><th class="r">margin</th><th>reading</th></tr></thead><tbody>
    <tr><td>None</td><td class="r">&le; 0</td><td>the model adds nothing</td></tr>
    <tr><td>Fair</td><td class="r">+0.005 to +0.015</td><td>the interval contains zero</td></tr>
    <tr class="here"><td><b>Good &larr; here</b></td><td class="r"><b>+0.02 to +0.03</b></td>
      <td>${sgn(p.gap_mean)} measured, interval excluding zero</td></tr>
    <tr><td>Excellent</td><td class="r">+0.04 and above</td><td>never reached here</td></tr>
    </tbody></table>
    <h3 style="margin-top:30px">Title: Brier on the true champion, lower is better</h3>
    <table><thead><tr><th>Level</th><th class="r">Brier</th><th>reading</th></tr></thead><tbody>
    <tr><td>None</td><td class="r">&ge; ${n3(t.brier_naif)}</td><td>worse than common sense</td></tr>
    <tr class="here"><td><b>Fair &larr; here</b></td><td class="r"><b>0.25 to 0.30</b></td>
      <td>${n3(t.brier_modele)} measured, barely under common sense</td></tr>
    <tr><td>Good</td><td class="r">0.20 to 0.25</td><td></td></tr>
    <tr><td>Excellent</td><td class="r">&le; 0.18</td>
      <td>the absolute ceiling is ${n3(t.brier_oracle)}</td></tr>
    </tbody></table>
  </div>
</section>

<section>
  <div class="num">11</div>
  <h2>What this model does not do</h2>
  <ul>
  <li><b>It fails to beat common sense on the title.</b> ${t.modele} right out of ${t.cas}
    against ${t.naif}, and ${n1(t.mae_modele)} points of average error on final points against
    ${n1(t.mae_naif)} for a plain extrapolation of current form.</li>
  <li><b>It performs least well before the season</b>, which is the one moment with no standings
    table to read: ${pm0.model_correct} out of ${pm0.cases}, against
    ${pm0.current_leader_correct} for common sense.</li>
  <li><b>It ignores free practice and the weather.</b> Since October 2026 the F1 timing archive
    has required a paid subscription: practice lap times and session weather are out of reach.
    That limit is out of our hands.</li>
  <li><b>It leaves out the fastest-lap point</b> in the title simulation. The point existed from
    2019 to 2024, and it is worth ${n1(mt.points_par_saison)} points a season the simulator
    never hands out, for want of any feature on tyres or late-race strategy. Those points fall
    in a pattern: ${pct(mt.part_au_podium)} go to a driver on the podium of the same race, and
    two drivers took ${pct(mt.part_des_deux_premiers)} of them between them. Leaving them out
    therefore docks points chiefly from the drivers fighting for the title.</li>
  <li><b>Five seasons are too few</b> to separate the model from common sense on the title. That
    makes ${t.cas} cases, and in several of them the favourite changes with the random
    seed.</li>
  <li><b>The 2025 season is no longer a fully clean test.</b> Every idea kept had to confirm on
    it, and every confirmation reads it once more: the overtaking difficulty of the circuit, the
    blend with the logistic regression, the hyperparameters, the five representation levers,
    monotonicity on top of the ranks. The protocol demands those readings before anything is
    adopted, and they come at a price. The one season nothing has ever been tuned on is 2026,
    held back for a single final test.</li>
  </ul>
</section>
`; }

/* Tout ce qui porte du texte se refait a chaque changement de langue : rien
   n'est traduit sur place, la page est reconstruite. Un seul chemin de rendu,
   donc aucune difference possible entre l'ouverture et la bascule. */
function rendreTout() {
  document.documentElement.lang = LANG;
  document.title = T("doc_titre");
  document.getElementById("kicker").innerHTML = T("kicker");
  document.getElementById("h1").innerHTML = T("titre");
  document.getElementById("lede").textContent = T("lede");
  const lgb = document.getElementById("lgb");
  lgb.textContent = T("langue_bouton");
  lgb.title = T("langue_titre");
  lgb.setAttribute("aria-label", T("langue_titre"));

  rendreTuiles();
  document.getElementById("app").innerHTML = LANG === "fr" ? sectionsFR() : sectionsEN();

  chartPodium(document.getElementById("c1"));
  chartVars(document.getElementById("c2"));
  chartAppr(document.getElementById("c3"));
  chartCourbe(document.getElementById("c4"));
  chartCas(document.getElementById("c5"));
  chartTraj(document.getElementById("c6"));
  chartComplexite(document.getElementById("c7"));
  chartFonte(document.getElementById("c8"));
  chartCons(document.getElementById("c9"));
  explorateur();
  document.querySelectorAll(".chart.rv").forEach(e => anim(e, 0));
  construitSommaire();
}

document.getElementById("lgb").addEventListener("click", () => {
  LANG = LANG === "fr" ? "en" : "fr";
  memoriseLangue(LANG);
  ferme();
  rendreTout();
  scrollTo({ top: 0, behavior: doux ? "auto" : "smooth" });
});

/* ------------------------------------------------------ sommaire flottant
   Les entrees sont lues dans les <h2> REELLEMENT rendus, jamais ecrites a la
   main : une section ajoutee, retiree ou renommee suit toute seule. C'est la
   meme regle que pour le nombre de saisons et la liste des scripts, tous deux
   faux le 18/12/2026 parce qu'ils etaient recopies de memoire. */
const som = document.getElementById("som");
const sob = document.getElementById("sob");

function construitSommaire() {
  const secs = [...document.querySelectorAll("#app section")];
  secs.forEach((s, i) => { if (!s.id) s.id = "sec" + (i + 1); });
  document.getElementById("somT").textContent = T("sommaire");
  sob.setAttribute("aria-label", T("sommaire_ouvrir"));
  document.getElementById("somL").innerHTML = secs.map((s, i) => {
    const h = s.querySelector("h2");
    const nom = h ? h.textContent.trim() : s.id;
    return `<a href="#${s.id}"><b>${i + 1}</b><span>${nom}</span></a>`;
  }).join("");

  document.querySelectorAll("#somL a").forEach(a => {
    a.addEventListener("click", e => {
      e.preventDefault();
      const cible = document.querySelector(a.getAttribute("href"));
      if (cible) cible.scrollIntoView({ behavior: doux ? "auto" : "smooth", block: "start" });
      ferme();
    });
  });

  // La section en cours de lecture se marque toute seule.
  const liens = [...document.querySelectorAll("#somL a")];
  const vue = new IntersectionObserver(es => {
    es.forEach(e => {
      if (!e.isIntersecting) return;
      const i = secs.indexOf(e.target);
      liens.forEach((l, k) => l.classList.toggle("ici", k === i));
    });
  }, { rootMargin: "-45% 0px -50% 0px" });
  secs.forEach(s => vue.observe(s));
}

function ouvre() {
  som.hidden = false;
  requestAnimationFrame(() => som.classList.add("on"));
  sob.setAttribute("aria-expanded", "true");
}
function ferme() {
  som.classList.remove("on");
  sob.setAttribute("aria-expanded", "false");
  setTimeout(() => { if (!som.classList.contains("on")) som.hidden = true; }, 200);
}
sob.addEventListener("click", () => som.classList.contains("on") ? ferme() : ouvre());
document.addEventListener("click", e => {
  if (som.classList.contains("on") && !som.contains(e.target) && !sob.contains(e.target))
    ferme();
});
document.addEventListener("keydown", e => { if (e.key === "Escape") ferme(); });

rendreTout();

// Marque de fin : invisible pour le lecteur, lisible par tests/verifie_dashboard.py.
// Le pied de page jouait ce role jusqu'au 18/12/2026 ; il a ete retire de l'affichage,
// et la preuve que le script est alle jusqu'au bout reste necessaire.
document.body.dataset.rendu = D.genere_le;
</script>
</body>
</html>
"""

def sans_nan(x):
    """Remplace NaN et l'infini par null.

    Python ecrit NaN sans broncher, mais JSON.parse de JavaScript le refuse : la
    page entiere reste alors blanche. json.loads de Python accepte NaN, donc une
    verification cote Python ne voit rien. allow_nan=False ci-dessous fait echouer
    la generation plutot que de produire une page cassee.
    """
    if isinstance(x, dict):
        return {k: sans_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sans_nan(v) for v in x]
    if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
        return None
    return x


charge = json.dumps(sans_nan(donnees), ensure_ascii=False, allow_nan=False)
CIBLE.write_text(GABARIT.replace("__DONNEES__", charge), encoding="utf-8")
print(f"Ecrit : {CIBLE.resolve()}  ({CIBLE.stat().st_size // 1024} Ko)")
