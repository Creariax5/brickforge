"""Copilote spatial : rapport d'une série de variantes (en local) → figures research/assets/NN-*.png et brouillon de note.

    python -m copilote.rapport --serie 3            # récupère depuis le Mac, calcule, dessine, écrit le brouillon
    python -m copilote.rapport --serie 3 --local    # sans récupérer
    python -m copilote.rapport --serie 2 --figures-seules   # note 27 : figures seulement (lectures écrites)

ATTENTION : lit data/copilote/jeu2/test_meta.json, produit hors dépôt (aucun script de projets/ ne le régénère).
Ne réécrit jamais une note existante sans --force (sinon : --figures-seules).

Comparaisons appariées : mêmes 3 000 questions du test pour toutes les variantes ; écart à la référence de la série avec un
intervalle à 95 % par bootstrap PAR SET (les questions d'un même set ne sont pas indépendantes).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from brickforge.racine import RACINE

import numpy as np

ROOT = RACINE
JEU = ROOT / "data" / "copilote" / "jeu2"
ASSETS = ROOT / "research" / "assets"


def _distant():
    """Machine de calcul (utilisateur@hôte) : BRICKFORGE_REMOTE, sinon le fichier .brickforge.local (non versionné)."""
    import os
    if os.environ.get("BRICKFORGE_REMOTE"):
        return os.environ["BRICKFORGE_REMOTE"]
    f = ROOT / ".brickforge.local"
    for ligne in (f.read_text().splitlines() if f.is_file() else []):
        if ligne.startswith("BRICKFORGE_REMOTE="):
            return ligne.split("=", 1)[1].strip()
    raise SystemExit("définir BRICKFORGE_REMOTE (utilisateur@hôte) dans .brickforge.local, ou utiliser --local")


CHAMPS = ["piece", "couleur", "porteuse", "son_point", "mon_point", "sens", "rotation", "glissement"]
NOMS_CHAMPS = ["pièce", "couleur", "porteuse", "point\nporteuse", "point\npièce", "sens", "rotation", "glisse."]
ORDRE2 = ["v0_reference", "v1_gros", "v2_96", "v3_ou_dabord", "v4_distances", "v5_liens", "v6_pointeur", "v7_points_geo",
         "v8_voxels", "v9_graphe_pur", "v10_profond_etroit", "v11_aux_masque", "v12_bruit", "v13_combo", "v14_combo_long"]
HYPO2 = {
    "v0_reference": ("Référence : le modèle du deuxième entraînement, réentraîné 40 min dans les mêmes conditions.", ""),
    "v1_gros": ("Manque-t-il simplement de taille ?", "largeur 512, 12 couches (au lieu de 384 et 8)"),
    "v2_96": ("Voir plus loin aide-t-il ?", "96 voisines au lieu de 48"),
    "v3_ou_dabord": ("Choisir l'endroit avant la pièce aide-t-il ?", "la réponse commence par la porteuse et son point"),
    "v4_distances": ("Lui donner les distances 3D directement aide-t-il ?", "biais de distance dans l'attention"),
    "v5_liens": ("Lui montrer le graphe (qui tient sur qui) aide-t-il ?", "biais de lien dans l'attention"),
    "v6_pointeur": ("Désigner la porteuse plutôt que donner son numéro aide-t-il ?", "pointeur sur le contexte"),
    "v7_points_geo": ("Décrire un point par sa géométrie plutôt que par son nom aide-t-il ?",
                      "points décrits par position, axe, type ; seuls les points existants sont permis"),
    "v8_voxels": ("Voir l'espace en voxels aide-t-il ?", "grille 3D 16³ (plein / dessus libre) lue par une convolution 3D"),
    "v9_graphe_pur": ("La géométrie lui sert-elle vraiment ?", "aucune position, seulement les pièces et les liens"),
    "v10_profond_etroit": ("Profondeur plutôt que largeur ?", "largeur 256, 16 couches"),
    "v11_aux_masque": ("Deviner des pièces cachées l'aide-t-il à comprendre la scène ?", "15 % des voisines cachées, à deviner"),
    "v12_bruit": ("Est-il plus robuste s'il apprend avec des voisines manquantes ?", "20 % des voisines retirées (jamais la porteuse)"),
    "v13_combo": ("Les améliorations structurelles s'additionnent-elles ?", "v4 + v5 + v6 + v7 + v8"),
    "v14_combo_long": ("La combinaison progresse-t-elle avec plus de temps ?", "v13 avec 90 min au lieu de 40"),
}
ORDRE3 = ["r0_pointeur", "r0b_graine", "r1_pointeur_bruit", "r2_plus_distances", "r3_32", "r4_96", "r5_ou_dabord"]
HYPO3 = {
    "r0_pointeur": ("Référence : v6 (pointeur sur la porteuse), places vides du pointeur désormais interdites.", ""),
    "r0b_graine": ("Quel est le bruit d'un entraînement à l'autre ?", "r0 avec une autre graine"),
    "r1_pointeur_bruit": ("Les deux gagnants de la série 2 s'additionnent-ils ?", "pointeur + 20 % des voisines retirées"),
    "r2_plus_distances": ("Les distances 3D aident-elles en plus ?", "r1 + biais de distance dans l'attention"),
    "r3_32": ("Le pointeur préfère-t-il moins de voisines ?", "32 voisines au lieu de 48"),
    "r4_96": ("Le pointeur sait-il profiter de plus de voisines ?", "96 voisines au lieu de 48"),
    "r5_ou_dabord": ("Avec le pointeur, vaut-il mieux choisir l'endroit avant la pièce ?", "r1, la réponse commence par la porteuse"),
}
SERIES = {
    "2": {"dossier": "variantes", "distant": "data/copilote/variantes", "resultats": "variantes_resultats.txt",
          "ref": "v0_reference", "ordre": ORDRE2, "hypo": HYPO2, "note": "27-variantes-architecture.md", "pre": "27",
          "titre": "Copilote spatial : 15 architectures comparées à temps égal",
          "objectif": "Le copilote (note 26) trouve la bonne accroche dans ses 5 premières propositions pour 23,7 % des questions du test. On cherche quelle architecture fait le mieux, à **données, temps et mesure identiques**."},
    "3": {"dossier": "serie3", "distant": "data/copilote/serie3", "resultats": "serie3_resultats.txt",
          "ref": "r0_pointeur", "ordre": ORDRE3, "hypo": HYPO3, "note": "28-serie3-pointeur.md", "pre": "28",
          "titre": "Copilote spatial : série 3, le pointeur comme référence",
          "objectif": "La note 27 a gardé deux gagnants : le pointeur sur la porteuse (v6) et les voisines retirées à l'entraînement (v12). On part du pointeur, places vides interdites, et on teste ce qui s'y ajoute, avec une deuxième graine pour mesurer le bruit."},
}
S = SERIES["2"]
VAR = ROOT / "data" / "copilote" / S["dossier"]
NOTE = ROOT / "research" / "notes" / S["note"]
ORDRE, HYPO, REF, PRE = S["ordre"], S["hypo"], S["ref"], S["pre"]


def choisir(serie: str):
    global S, VAR, NOTE, ORDRE, HYPO, REF, PRE
    S = SERIES[serie]
    VAR = ROOT / "data" / "copilote" / S["dossier"]
    NOTE = ROOT / "research" / "notes" / S["note"]
    ORDRE, HYPO, REF, PRE = S["ordre"], S["hypo"], S["ref"], S["pre"]


def recuperer():
    VAR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--include=*/", "--include=journal.jsonl", "--include=resultats.json",
                    "--include=rangs.npz", "--exclude=*", f"{_distant()}:brickforge-copilote/{S['distant']}/", f"{VAR}/"],
                   check=False)
    subprocess.run(["rsync", "-a", f"{_distant()}:brickforge-copilote/{S['resultats']}", f"{VAR}/"], check=False)


def famille(theme: str) -> str:
    t = theme.split(">")[0].strip()
    return {"Brickheadz": "BrickHeadz", "Town": "City/Town", "City": "City/Town"}.get(t, t)


def charger():
    meta = json.loads((JEU / "test_meta.json").read_text())
    V = {}
    for v in ORDRE:
        d = VAR / v
        if not d.exists():
            continue
        e = {"nom": v}
        if (d / "journal.jsonl").exists():
            e["journal"] = [json.loads(l) for l in (d / "journal.jsonl").read_text().splitlines() if l.strip()]
        if (d / "resultats.json").exists():
            e["res"] = json.loads((d / "resultats.json").read_text())
        if (d / "rangs.npz").exists():
            e["rangs"] = dict(np.load(d / "rangs.npz"))
        V[v] = e
    return V, meta


def bootstrap(a, b, groupes, n=2000, seed=0):
    """Écart moyen a − b et intervalle à 95 %, en tirant des SETS avec remise."""
    rng = np.random.default_rng(seed)
    g = np.unique(groupes, return_inverse=True)[1]
    G = g.max() + 1
    sa, sb, cnt = np.bincount(g, a, G), np.bincount(g, b, G), np.bincount(g, None, G)
    ds = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        ds.append(((w * sa).sum() - (w * sb).sum()) / max(1, (w * cnt).sum()))
    return float(a.mean() - b.mean()), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def analyser(V, meta):
    ref = V.get(REF, {}).get("rangs")
    A = {}
    for v, e in V.items():
        if "rangs" not in e:
            continue
        r = e["rangs"]
        idx = r["idx"]
        sets = np.array([meta[i]["set"] for i in idx])
        fam = np.array([famille(meta[i]["theme"]) for i in idx])
        top5 = (r["rang_accroche"] < 5).astype(float)
        a = {"top1": float((r["rang_accroche"] < 1).mean()), "top5": float(top5.mean()),
             "top10": float((r["rang_accroche"] < 10).mean()), "tout_top5": float((r["rang_tout"] < 5).mean()),
             "champs": r["champs"].mean(0).tolist(), "fam": {}, "sets": sets}
        for f in np.unique(fam):
            m = fam == f
            a["fam"][f] = (float(top5[m].mean()), int(m.sum()))
        if ref is not None and v != REF:
            if not np.array_equal(r["idx"], ref["idx"]):
                raise ValueError(f"indices de test désalignés entre {v} et {REF}")
            t0 = (ref["rang_accroche"] < 5).astype(float)
            a["delta"] = bootstrap(top5, t0, sets)
            commun = r["dans"] & ref["dans"]          # mêmes questions : porteuse visible pour les deux variantes
            a["delta_champs"] = (r["champs"][commun].mean(0) - ref["champs"][commun].mean(0)).tolist()
            a["delta_fam"] = {f: a["fam"][f][0] - float(t0[fam == f].mean()) for f in a["fam"]}
            gagne = (top5 == 1) & (t0 == 0)
            perd = (top5 == 0) & (t0 == 1)
            a["gagne_perd"] = (int(gagne.sum()), int(perd.sum()))
        A[v] = a
    return A


def figures(V, A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    ASSETS.mkdir(parents=True, exist_ok=True)
    noms = [v for v in ORDRE if v in A]
    # 1. classement
    if noms:
        fig, ax = plt.subplots(figsize=(10, 0.45 * len(noms) + 1.5), dpi=130)
        vals = [100 * A[v]["top5"] for v in noms]
        cols = []
        for v in noms:
            d = A[v].get("delta")
            cols.append("#333" if d is None else "#16a085" if d[1] > 0 else "#c0392b" if d[2] < 0 else "#b8b8b8")
        y = np.arange(len(noms))[::-1]
        ax.barh(y, vals, color=cols)
        for yi, v in zip(y, noms):
            d = A[v].get("delta")
            txt = f"{100 * A[v]['top5']:.1f} %" + ("" if d is None else f"   ({100 * d[0]:+.1f} [{100 * d[1]:+.1f} ; {100 * d[2]:+.1f}])")
            ax.text(100 * A[v]["top5"] + 0.3, yi, txt, va="center", fontsize=9)
        ax.set_yticks(y, noms)
        ax.set_xlabel("bonne accroche dans les 5 premières (%, 3 000 questions du test)")
        ax.set_title(f"Vert : mieux que {REF} (sûr à 95 %) ; rouge : moins bien ; gris : pas de différence sûre", fontsize=10)
        ax.set_xlim(0, max(vals) * 1.35)
        fig.tight_layout()
        fig.savefig(ASSETS / f"{PRE}-classement.png")
        plt.close(fig)
    # 2. courbes
    fig, ax = plt.subplots(figsize=(10, 5), dpi=130)
    for v in ORDRE:
        j = V.get(v, {}).get("journal")
        if not j:
            continue
        ax.plot([e["minutes"] for e in j], [100 * e["accroche"] for e in j], lw=3 if v == REF else 1.3,
                color="black" if v == REF else None, label=v)
    ax.set_xlabel("minutes d'entraînement")
    ax.set_ylabel("accroche complète juste (%, validation)")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3)
    ax.set_title("Apprentissage de chaque variante")
    fig.tight_layout()
    fig.savefig(ASSETS / f"{PRE}-courbes.png")
    plt.close(fig)
    # 3. champs et familles (écarts à la référence)
    dn = [v for v in noms if "delta_champs" in A[v]]
    if dn:
        fams = sorted({f for v in dn for f in A[v]["fam"] if A[v]["fam"][f][1] >= 60},
                      key=lambda f: -A[REF]["fam"].get(f, (0, 0))[1])[:10]
        if fams:
            fig, axs = plt.subplots(1, 2, figsize=(15, 0.42 * len(dn) + 2), dpi=130, gridspec_kw={"width_ratios": [8, len(fams)]})
            for ax, M, xl, titre in ((axs[0], [[100 * x for x in A[v]["delta_champs"]] for v in dn], NOMS_CHAMPS, "Écart par champ (points)"),
                                     (axs[1], [[100 * A[v]["delta_fam"].get(f, 0) for f in fams] for v in dn], fams, "Écart top 5 par thème (points)")):
                M = np.array(M)
                lim = max(1.0, np.abs(M).max())
                ax.imshow(M, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
                ax.set_yticks(range(len(dn)), dn)
                ax.set_xticks(range(len(xl)), xl, rotation=40 if ax is axs[1] else 0, ha="right" if ax is axs[1] else "center", fontsize=9)
                for i in range(M.shape[0]):
                    for k in range(M.shape[1]):
                        ax.text(k, i, f"{M[i, k]:+.1f}", ha="center", va="center", fontsize=7)
                ax.set_title(titre)
            fig.tight_layout()
            fig.savefig(ASSETS / f"{PRE}-champs-themes.png")
            plt.close(fig)
    # 4. une figure par variante
    j0 = V.get(REF, {}).get("journal")
    for v in dn:
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.6), dpi=120)
        j = V[v].get("journal") or []
        if j0:
            axs[0].plot([e["minutes"] for e in j0], [100 * e["accroche"] for e in j0], color="black", lw=2, label="référence")
        axs[0].plot([e["minutes"] for e in j], [100 * e["accroche"] for e in j], color="#2a6fdb", lw=2, label=v)
        axs[0].set_title("Accroche complète (validation)")
        axs[0].set_xlabel("minutes")
        axs[0].legend(fontsize=8)
        dc = [100 * x for x in A[v]["delta_champs"]]
        axs[1].bar(range(8), dc, color=["#16a085" if x > 0 else "#c0392b" for x in dc])
        axs[1].axhline(0, color="#555", lw=0.8)
        axs[1].set_xticks(range(8), NOMS_CHAMPS, fontsize=8)
        axs[1].set_title("Écart par champ vs référence (points, test)")
        fams = sorted(A[v]["delta_fam"], key=lambda f: -A[v]["fam"][f][1])[:8]
        df = [100 * A[v]["delta_fam"][f] for f in fams]
        axs[2].barh(range(len(fams))[::-1], df, color=["#16a085" if x > 0 else "#c0392b" for x in df])
        axs[2].axvline(0, color="#555", lw=0.8)
        axs[2].set_yticks(range(len(fams))[::-1], fams, fontsize=8)
        axs[2].set_title("Écart top 5 par thème (points)")
        d = A[v]["delta"]
        fig.suptitle(f"{v} : top 5 = {100 * A[v]['top5']:.1f} % ; écart {100 * d[0]:+.1f} points [{100 * d[1]:+.1f} ; {100 * d[2]:+.1f}]")
        fig.tight_layout()
        fig.savefig(ASSETS / f"{PRE}-{v.split('_')[0]}.png")
        plt.close(fig)


def brouillon(V, A) -> tuple[str, str]:
    def p(x):
        return f"{100 * x:.1f} %"
    L = []
    L.append("| Variante | Param. | Pas | Top 1 | **Top 5** | Top 10 | Complète top 5 | Écart top 5 vs référence [IC 95 %] | Gagnées / perdues |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for v in ORDRE:
        if v not in A:
            r = V.get(v, {}).get("res")
            L.append(f"| {v} | {'' if not r else r['parametres_M']} | {'' if not r else r['pas']} | | | | | pas d'analyse | |")
            continue
        a, r = A[v], V[v].get("res", {})
        d = a.get("delta")
        gp = a.get("gagne_perd")
        L.append(f"| {v} | {r.get('parametres_M', '')} M | {r.get('pas', '')} | {p(a['top1'])} | **{p(a['top5'])}** | {p(a['top10'])} | "
                 f"{p(a['tout_top5'])} | {'—' if d is None else f'{100 * d[0]:+.1f} [{100 * d[1]:+.1f} ; {100 * d[2]:+.1f}]'} | "
                 f"{'' if not gp else f'{gp[0]} / {gp[1]}'} |")
    tableau = "\n".join(L)
    sections = []
    for i, v in enumerate(ORDRE):
        h, ch = HYPO[v]
        s = [f"### {v}", f"- **Question** : {h}"]
        if ch:
            s.append(f"- **Changement** : {ch}")
        if v in A and "delta" in A[v]:
            d = A[v]["delta"]
            s.append(f"- **Résultat** : top 5 = {p(A[v]['top5'])}, écart {100 * d[0]:+.1f} points [{100 * d[1]:+.1f} ; {100 * d[2]:+.1f}]")
            s.append(f"\n![{v}](/research/assets/{PRE}-{v.split('_')[0]}.png)\n")
        elif v in A:
            s.append(f"- **Résultat** : top 5 = {p(A[v]['top5'])}")
        else:
            s.append("- **Résultat** : pas encore là")
        s.append("- **Lecture** : _à écrire_")
        sections.append("\n".join(s))
    return tableau, "\n\n".join(sections)


def ecrire_note(V, A):
    tableau, sections = brouillon(V, A)
    best = max((v for v in A if v != REF), key=lambda v: A[v]["top5"], default=None)
    met = "à compléter" if not best or REF not in A else (f"référence top 5 = {100 * A[REF]['top5']:.1f} % ; meilleure = {best} "
                                          f"({100 * A[best]['top5']:.1f} %)")
    txt = f"""---
title: "{S['titre']}"
date: 2026-12-04
authors: Florian DEMARTINI, Claude (Anthropic)
status: en cours
summary: "À FAIRE"
cover: /research/assets/{PRE}-classement.png
tags: copilote spatial, architecture, comparaison, transformeur, voxels, graphe
metrics: variantes = {len(ORDRE)} ; temps = 40 min chacune ; questions du test = 3 000 ; {met}
---

## Objectif
{S['objectif']}

## Protocole
- **Données** : le jeu de la note 26 refait avec 96 voisines, la porteuse de chaque voisine et la géométrie des points (562 474 questions d'entraînement).
- **Temps** : 40 min d'entraînement chacune sur le Mac Studio (le nombre de pas dépend de la vitesse de la variante).
- **Mesure** : 3 000 questions du test, les mêmes pour toutes. Pièce imposée : la bonne accroche est-elle dans les 5 premières ? Une question dont la porteuse est hors des voisines de la variante compte comme ratée.
- **Modèle mesuré** : celui qui a la plus petite perte de validation pendant l'entraînement (`modele.pt`).
- **Écart à la référence ({REF})** : apparié, avec un intervalle à 95 % par bootstrap sur les sets.

## Classement
![Classement](/research/assets/{PRE}-classement.png)

{tableau}

![Courbes](/research/assets/{PRE}-courbes.png)

![Champs et thèmes](/research/assets/{PRE}-champs-themes.png)

## Variante par variante
{sections}

## Ce qu'on retient
_à écrire_

## Prochaine étape
_à écrire_
"""
    NOTE.write_text(txt)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--serie", default="3", choices=list(SERIES))
    a.add_argument("--local", action="store_true")
    a.add_argument("--figures-seules", action="store_true", help="ne réécrit pas la note (lectures déjà écrites)")
    a.add_argument("--force", action="store_true", help="réécrit la note même si elle existe déjà")
    x = a.parse_args()
    choisir(x.serie)
    if NOTE.exists() and not (x.figures_seules or x.force):     # les lectures écrites à la main ne s'écrasent pas
        raise SystemExit(f"{NOTE.relative_to(ROOT)} existe déjà : --figures-seules, ou --force pour la réécrire")
    if not x.local:
        recuperer()
    V, meta = charger()
    A = analyser(V, meta)
    figures(V, A)
    if not x.figures_seules:
        ecrire_note(V, A)
    print(json.dumps({v: {k: (round(a[k], 4) if isinstance(a[k], float) else a[k]) for k in ("top5", "tout_top5")}
                      | ({"delta": [round(z, 4) for z in a["delta"]]} if "delta" in a else {}) for v, a in A.items()},
                     ensure_ascii=False, indent=1))
    print("variantes trouvées :", list(V))
