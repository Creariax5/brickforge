"""Serveur MCP de l'Atelier Brick Forge (stdio). Couche fine au-dessus de apps/atelier/tools.py.

    .venv/bin/python -m atelier.server        # lancé par Claude Code (déclaré dans .mcp.json)
"""

from __future__ import annotations

import functools
import json
import threading
import traceback

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from atelier import tools as T

INSTRUCTIONS = """Atelier Brick Forge : concevoir un modèle LEGO pièce par pièce, avec de vraies pièces LDraw, vérifié à chaque pose.

REPÈRES (tout est en grille, jamais en LDU) :
- x, z en tenons ; k en plates depuis la table (une brique = 3 plates). Demi-tenons permis (x = 2.5).
- On regarde la FACE du modèle : avant = vers le spectateur (−z), arrière = +z, droite = +x (à droite pour le spectateur),
  gauche = −x, haut = +k, bas.
- Orientation d'une pièce = où pointe son propre « haut » (côté tenons) et son propre « avant » (pour une pente : le côté bas).
- Points d'accroche : chaque pièce a ses tenons/barres M1, M2… et ses creux/clips F1, F2… ; dans un modèle : « p17.M3 ».

FAÇON DE TRAVAILLER :
1. model_new (socle 6 × 6 par défaut) ou model_open (officielle BrickHeadz, bac à sable, .ldr).
2. part_search / part_info pour trouver la pièce et voir ses points ; color_find pour la couleur.
3. Pour poser : attach (accrocher sur un point libre, le plus sûr) ou place (coordonnées de grille). free_snaps montre où
   l'on peut accrocher. dry_run=true pour essayer sans enregistrer.
4. Chaque modification renvoie le contrôle (rien ne vole ? collisions ?) : corriger tout de suite ce qui est signalé.
5. render souvent (labels=true pour lire les numéros des pièces) ; image_load puis compare_image / side_by_side pour
   comparer à l'image ; compare_volume contre une vraie LEGO (mesure principale).
   A priori BrickHeadz : prior_nearest, prior_skeleton, prior_modules, prior_insert. mirror pour la symétrie,
   cover pour finir une surface en tuiles, fill pour un intérieur caché.
6. check (contrôle complet) avant de présenter un modèle comme réussi. model_mark pour nommer une version.
Le modèle est visible en direct dans Brick Forge Lab (Bac à sable, même nom). Tout est versionné : model_undo, model_goto.

SÉLECTION (paramètre select) : {"ids": "p3,p7,p10-p14"}, {"group": "cheveux"}, {"part": "3070b"}, {"color": "bleu marine"},
{"box": {"x": [0, 2], "z": [-1, 1], "k": [30, 40]}}, {"all": true} ; les critères se cumulent."""

mcp = MCPServer("brickforge-atelier", instructions=INSTRUCTIONS)


def _compact(d):
    """Réponses courtes : le contrôle tient en une ligne quand tout est vert, les accroches sont résumées par pièce."""
    if not isinstance(d, dict):
        return d
    d = dict(d)
    c = d.get("contrôle")
    if isinstance(c, dict):
        c = {k: v for k, v in c.items() if k != "durée_s"}
        if not c.get("volent") and not c.get("collisions") and not c.get("sans_point_d_accroche"):
            d.pop("contrôle")
        else:
            nv = c.get("nouveaux_problèmes", {})
            if not nv.get("volent") and not nv.get("collisions"):
                c.pop("nouveaux_problèmes", None)
            d["contrôle"] = c
    acc = d.get("accroches")
    if isinstance(acc, dict):
        d["accroches"] = {pid: len(v) for pid, v in acc.items()}
    pc = d.get("pièce")
    if isinstance(pc, dict):
        d["pièce"] = {k: v for k, v in pc.items() if k not in ("nom",)}
    for k in ("au_sol", "choisie"):
        if d.get(k) in (False, 0):
            d.pop(k, None)
    return d


def _out(d: dict) -> list:
    """Réponse : JSON compact, plus l'image si l'outil en a produit une."""
    d = _compact(d)
    img = d.get("image")
    text = json.dumps(d, ensure_ascii=False, separators=(",", ":"), default=str)
    if img:
        return [text, Image(path=img)]
    return [text]


_TOOL_LOCK = threading.Lock()


def tool(fn):
    """Déclare un outil ; toute erreur remonte à Claude avec son message (serveur local : rien à cacher)."""
    @functools.wraps(fn)
    def wrapped(*a, **kw):
        with _TOOL_LOCK:
            try:
                return fn(*a, **kw)
            except KeyError as e:
                raise ToolError(f"paramètre ou clé manquante : {e}") from e
            except (ValueError, FileNotFoundError, T.Conflict) as e:
                raise ToolError(str(e)) from e
            except Exception as e:
                raise ToolError(f"erreur interne {type(e).__name__} : {e}\n" + traceback.format_exc(limit=3)) from e
    return mcp.tool(structured_output=False)(wrapped)


# ------------------------------------------------------------------ modèles

@tool
def model_list() -> list:
    """Liste des modèles de l'Atelier et le modèle courant."""
    return _out(T.model_list())


@tool
def model_new(name: str, base_part: str | None = "3958", base_color: str = "noir", overwrite: bool = False) -> list:
    """Crée un modèle et en fait le modèle courant. name : minuscules, chiffres, - et _.
    Par défaut, un socle plaque 6 × 6 (3958) noir, centré en x = z = 0, occupant k = 0 à 1. base_part=null : modèle vide
    (les pièces posées sur la table, k = 0, sont « au sol »)."""
    return _out(T.model_new(name, base_part, base_color, overwrite))


@tool
def model_open(source: str, name: str | None = None, overwrite: bool = False) -> list:
    """Ouvre un modèle de l'Atelier (« atelier:<nom> » ou juste le nom) ou en importe un nouveau :
    « official:<set>:<fig> » (BrickHeadz officielle, voir official_search), « sandbox:<nom> » (création du bac à sable),
    « ldr:<chemin> » (.ldr / .mpd). Le modèle importé est posé sur la table et ses pièces numérotées p1, p2…"""
    return _out(T.model_open(source, name, overwrite))


@tool
def official_search(query: str = "", limit: int = 20) -> list:
    """Cherche parmi les 101 BrickHeadz officielles (nom du set ou numéro). Renvoie l'id à donner à model_open."""
    return _out(T.official_search(query, limit))


@tool
def model_summary(model: str | None = None, detail: bool = False) -> list:
    """Résumé du modèle courant : version, pièces, emprise (en tenons / plates), groupes, couleurs, problèmes connus.
    detail=true : la liste de toutes les pièces."""
    return _out(T.model_summary(model, detail))


@tool
def model_parts(select: dict | str | None = None, limit: int = 80, model: str | None = None) -> list:
    """Pièces du modèle (toutes, ou une sélection) : id, référence, nom, couleur, emprise, orientation, groupe."""
    return _out(T.model_parts(select, model, limit))


@tool
def model_history(limit: int = 20, model: str | None = None) -> list:
    """Journal des actions (une par version) et repères nommés."""
    return _out(T.model_history(model, limit))


@tool
def model_undo(steps: int = 1, model: str | None = None) -> list:
    """Annule les dernières actions (crée une nouvelle version identique à l'ancienne : rien n'est perdu)."""
    return _out(T.model_undo(steps, model))


@tool
def model_goto(version: int, model: str | None = None) -> list:
    """Revient à une version donnée (crée une nouvelle version : rien n'est perdu)."""
    return _out(T.model_goto(version, model))


@tool
def model_mark(label: str, model: str | None = None) -> list:
    """Nomme la version courante (ex. « v3 — frange »), pour la retrouver et la citer dans une note."""
    return _out(T.model_mark(label, model))


@tool
def model_diff(a: int, b: int | None = None, model: str | None = None) -> list:
    """Différences entre deux versions (b = la version courante par défaut) : pièces ajoutées, enlevées, déplacées…"""
    return _out(T.model_diff(a, b, model))


@tool
def model_export(fmt: str = "ldr", model: str | None = None) -> list:
    """Exporte le modèle courant : « ldr » (s'ouvre dans Studio / LDCad) ou « json ». Renvoie le chemin du fichier."""
    return _out(T.model_export(fmt, model))


@tool
def bom(model: str | None = None) -> list:
    """Liste des pièces : référence, nom, couleur, nombre."""
    return _out(T.bom(model))


# ------------------------------------------------------------------ catalogue

@tool
def part_search(query: str = "", w: int | None = None, d: int | None = None, rare: bool = False,
                brickheadz: bool = False, limit: int = 15) -> list:
    """Cherche des pièces LDraw par mots, en français ou en anglais (« pente courbe 2x2 », « brique tenon de face 1x1 »,
    « tuile ronde », « équerre 1x2 »). Les plus utilisées dans les sets officiels d'abord ; seulement les pièces courantes
    (≥ 20 sets) sauf rare=true. brickheadz=true : fait remonter les pièces utilisées dans les BrickHeadz."""
    return _out(T.part_search(query, w, d, rare, brickheadz, limit))


@tool
def part_info(part: str, image: bool = True) -> list:
    """Fiche d'une pièce : nom, taille (x, z en tenons, k en plates), couleurs dans lesquelles elle existe, points
    d'accroche nommés (type, direction, position depuis le coin bas du corps), et une vignette sous 4 angles
    (orientation de base : haut = haut, avant = avant)."""
    return _out(T.part_info(part, image))


@tool
def color_find(query: str, part: str | None = None) -> list:
    """Code couleur LDraw depuis un nom (« bleu marine », « Reddish Brown ») ou « #RRGGBB » (couleur lue sur une image).
    Avec part : vérifie que la couleur existe pour cette pièce, sinon propose la plus proche qui existe."""
    return _out(T.color_find(query, part))


# ------------------------------------------------------------------ poser

@tool
def place(part: str, color: str | int, x: float, z: float, k: float, haut: str = "haut", avant: str = "avant",
          group: str | None = None, note: str | None = None, dry_run: bool = False, snap: bool = True,
          model: str | None = None) -> list:
    """Pose une pièce par coordonnées : le coin (x min, z min) de son corps en (x, z), son dessous à la hauteur k
    (tenons non compris). haut / avant : orientation (haut, bas, avant, arrière, gauche, droite). Renvoie la pièce, à quoi
    elle s'accroche, et le contrôle. snap=true (défaut) : si la pose ne tient à rien ou traverse une pièce, elle est
    calée sur la liaison valide la plus proche (orientation gardée, décalage indiqué) ; plus besoin de viser au LDU."""
    return _out(T.place(part, color, x, z, k, haut, avant, group, note, dry_run, model, snap))


@tool
def attach(part: str, color: str | int, to: str, my_snap: str | None = None, option: int | None = None,
           spin: float | None = None, slide: float = 0.0, haut: str | None = None, avant: str | None = None,
           group: str | None = None, note: str | None = None, dry_run: bool = False, model: str | None = None) -> list:
    """Accroche une pièce sur un point libre d'une pièce posée (to = « p17.M3 », voir free_snaps). L'Atelier calcule
    position et orientation. my_snap : le point de la nouvelle pièce à utiliser (« F1 », voir part_info) ; sinon, la
    meilleure pose : reliée au plus de pièces, sans collision, debout de préférence. option : choisir une pose de
    attach_options. spin : rotation autour de l'axe du point, en degrés, quelconque (0, 90… ou 30 pour une charnière ou un
    clip sur une barre : angle libre). slide : glissement le long de l'axe, en tenons (barre dans un clip).
    haut / avant : orientation voulue de la pièce (ex. une tuile sur un tenon de face : haut=avant, avant=droite)."""
    return _out(T.attach(part, color, to, my_snap, option, spin, group, note, dry_run, model, slide, haut, avant))


@tool
def attach_options(part: str, to: str, color: str | int = 71, my_snap: str | None = None, limit: int = 10,
                   model: str | None = None) -> list:
    """Les poses possibles de `part` accrochée sur `to`, numérotées (pour attach(option=n)) : emprise, orientation,
    nombre d'accroches, pièces reliées, ok (reliée et sans collision)."""
    return _out(T.attach_options(part, to, color, my_snap, limit, model))


@tool
def free_snaps(select: dict | str | None = None, kind: str | None = None, direction: str | None = None,
               accessible: bool = True, outside: bool | None = None, at: dict | None = None, radius: float = 0.6,
               limit: int = 60, model: str | None = None) -> list:
    """Points d'accroche libres des pièces sélectionnées (toutes par défaut) : nom (« p17.M3 »), type (tenon, creux,
    clip, barre), direction vers laquelle il s'ouvre, position (x, z, k). accessible=true : seulement ceux devant
    lesquels il n'y a ni matière ni table. « dehors » : le point est visible de l'extérieur (sinon il est dans un creux du
    modèle) ; outside=true pour ne garder que ceux-là. Filtre par kind et direction (ex. les tenons tournés vers l'avant).
    at = {x, z, k} : les points près de cette position (rayon en tenons), du plus proche au plus loin."""
    return _out(T.free_snaps(select, kind, direction, accessible, outside, limit, model, at, radius))


# ------------------------------------------------------------------ modifier

@tool
def move(select: dict | str, dx: float = 0, dz: float = 0, dk: float = 0, dry_run: bool = False,
         model: str | None = None) -> list:
    """Déplace des pièces de (dx, dz) tenons et dk plates."""
    return _out(T.move(select, dx, dz, dk, dry_run, model))


@tool
def copy(select: dict | str, dx: float = 0, dz: float = 0, dk: float = 0, count: int = 1, group: str | None = None,
         dry_run: bool = False, model: str | None = None) -> list:
    """Copie des pièces count fois, chaque copie décalée de (dx, dz) tenons et dk plates de la précédente (rangée de
    briques, jambes, rangs de tuiles). Un seul contrôle à la fin."""
    return _out(T.copy(select, dx, dz, dk, count, group, dry_run, model))


@tool
def rotate(select: dict | str, deg: float = 90, axis: str = "haut", pivot: dict | None = None, about: str | None = None,
           dry_run: bool = False, model: str | None = None) -> list:
    """Tourne des pièces de `deg` degrés autour d'un axe (haut = vertical, droite = axe x, avant = axe z), anti-horaire vu
    depuis le bout de l'axe, autour de pivot {x, z, k} (centre de la sélection par défaut). about = « p12.M3 » : tourne
    autour de l'axe de ce point d'accroche (charnière, clip sur barre) ; l'angle est libre."""
    return _out(T.rotate(select, deg, axis, pivot, dry_run, model, about))


@tool
def delete(select: dict | str, force: bool = False, model: str | None = None) -> list:
    """Enlève des pièces. Refuse si d'autres pièces se mettraient à voler (et dit lesquelles), sauf force=true."""
    return _out(T.delete(select, force, model))


@tool
def recolor(select: dict | str, color: str | int, model: str | None = None) -> list:
    """Change la couleur de pièces (prévient si une pièce n'existe pas dans cette couleur)."""
    return _out(T.recolor(select, color, model))


@tool
def replace(select: dict | str, part: str, model: str | None = None) -> list:
    """Remplace des pièces par une autre référence, même position, même orientation, même couleur."""
    return _out(T.replace(select, part, model))


@tool
def set_group(select: dict | str, group: str | None = None, note: str | None = None, model: str | None = None) -> list:
    """Range des pièces dans un groupe nommé (tête, cheveux, corps, socle…) et/ou leur met une note."""
    return _out(T.set_group(select, group, note, model))


# ------------------------------------------------------------------ contrôle et vues

@tool
def check(model: str | None = None) -> list:
    """Contrôle complet par le moteur réel (points d'accroche de la Shadow Library, matière au voxel) : pièces qui
    volent, collisions. Obligatoire avant de présenter un modèle comme réussi."""
    return _out(T.check(model))


@tool
def render(views: list[str] | str = "face,droite,dessus,3/4", highlight: dict | str | None = None,
           labels: bool | dict | str | None = None, only: dict | str | None = None, cut_k: float | None = None,
           size: int = 420, model: str | None = None) -> list:
    """Rendu rapide du modèle (mosaïque). Vues : face, dos, droite, gauche, dessus (avant en bas), dessous, 3/4, 3/4_dos.
    Règles graduées en tenons (x, z) et plates (k) sur les vues de face, de côté et de dessus. labels=true : numéro de
    chaque pièce visible (ou une sélection) ; highlight : sélection mise en valeur, le reste pâli ; only : ne montrer que
    la sélection ; cut_k : cacher tout ce qui est au-dessus de la hauteur k (voir l'intérieur)."""
    return _out(T.render(views, highlight, labels, only, cut_k, size, model))


# ------------------------------------------------------------------ images et comparaisons

@tool
def image_load(path: str, name: str | None = None, kind: str = "inspiration", model: str | None = None) -> list:
    """Ajoute une image de référence au modèle courant. kind : photo (vraie photo), reference (vraie LEGO : peut servir de
    cible de mesure) ou inspiration (concept Gemini : guide la conception, jamais cible d'une mesure publiée)."""
    return _out(T.image_load(path, name, kind, model))


@tool
def image_zoom(name: str, box: list[float] | None = None, model: str | None = None) -> list:
    """Agrandit une zone d'une image de référence. box = [x0, y0, x1, y1] en fractions de l'image (0 à 1) ou en pixels.
    Quadrillage tous les 10 % avec les positions, pour lire les pièces, compter les tenons et viser le zoom suivant."""
    return _out(T.image_zoom(name, box, model))


@tool
def image_regions(name: str, n: int = 8, box: list[float] | None = None, model: str | None = None) -> list:
    """Découpe le sujet de l'image en zones de couleur : couleur de l'image, couleur LDraw la plus proche, part du sujet,
    boîte. Image numérotée en retour."""
    return _out(T.image_regions(name, n, box, model))


@tool
def compare_image(name: str, refit: bool = False, camera: dict | None = None, model: str | None = None) -> list:
    """Compare le modèle à une image : cale la caméra (gardée pour les fois suivantes ; refit=true pour recaler), puis
    silhouette (IoU), écart de contour, pièces dont la couleur diffère de l'image (avec leurs ids), zones en trop ou
    manquantes (avec leur emprise approchée sur la grille). Image : image | rendu même caméra | écarts.
    camera = {az, el} : angle approximatif de la prise de vue (az 0 = de face, 90 = côté droit ; el > 0 = d'en haut),
    si le calage automatique se trompe (formes ambiguës comme une boîte) ; il est gardé pour les fois suivantes."""
    return _out(T.compare_image(name, refit, model, camera))


@tool
def side_by_side(name: str, model: str | None = None) -> list:
    """L'image et le rendu du modèle sous la même caméra, côte à côte, numéros des pièces compris : pour juger soi-même."""
    return _out(T.side_by_side(name, model))


@tool
def compare_volume(ref: str, model: str | None = None) -> list:
    """Volume commun (mesure principale du cahier) entre le modèle et une vraie LEGO (« official:<set>:<fig> ») ou un
    autre modèle (« atelier:<nom> »), au meilleur décalage d'un demi-tenon ; et les plus grosses zones d'écart (grille)."""
    return _out(T.compare_volume(ref, model))


@tool
def concept_generate(source: str, out_name: str | None = None, view: str | None = None, variation: str | None = None,
                     model: str | None = None) -> list:
    """Concept Gemini, protocole de la note 00 : prompt de référence de Florian ; view (face, dos, droite, gauche, dessus,
    3/4) = même modèle sous un autre angle, le concept joint ; variation = UNE chose ajoutée au prompt. source : nom d'une
    image du modèle ou chemin. Le résultat est rangé comme inspiration. Demande GEMINI_API_KEY."""
    return _out(T.concept_generate(source, out_name, view, variation, model))


# ------------------------------------------------------------------ construction

@tool
def mirror(select: dict | str, plane_x: float = 0.0, copy: bool = True, dry_run: bool = False, model: str | None = None) -> list:
    """Symétrie gauche ↔ droite par le plan x = plane_x (en tenons ; 0 = axe du modèle). copy=true : ajoute les copies
    reflétées (construire un côté, puis l'autre) ; false : déplace. Les pièces asymétriques sont remplacées par leur
    version miroir (Left ↔ Right), sinon signalées."""
    return _out(T.mirror(select, plane_x, copy, dry_run, model))


@tool
def cover(select: dict | str | None = None, direction: str = "haut", kind: str = "tuiles", color: str | int = "gris clair",
          max_size: list[int] | None = None, group: str | None = None, model: str | None = None) -> list:
    """Couvre les tenons libres et visibles tournés vers `direction` (haut, avant, gauche…) des pièces sélectionnées, avec
    des tuiles (surface lisse) ou des plaques, les plus grandes d'abord ; chaque pièce est accrochée et vérifiée."""
    return _out(T.cover(select, direction, kind, color, tuple(max_size or (2, 4)), group, model))


@tool
def fill(box: dict, color: str | int = "gris clair", bricks: bool = True, group: str | None = None, model: str | None = None) -> list:
    """Remplit les cases libres d'une boîte {x: [a, b], z: [a, b], k: [a, b]} (tenons, plates) de briques et de plaques,
    couche par couche (intérieur caché d'un volume)."""
    return _out(T.fill(box, color, bricks, group, model))


# ------------------------------------------------------------------ a priori BrickHeadz

@tool
def prior_nearest(image: str | None = None, source: str | None = None, k: int = 5, exclude_set: str | None = None,
                  model: str | None = None) -> list:
    """BrickHeadz officielles les plus proches : d'une image du modèle (silhouette de face + couleurs) ou d'une forme
    (source = « model », « official:<id> », « atelier:<nom> » : volume commun)."""
    return _out(T.prior_nearest(image, source, k, exclude_set, model))


@tool
def prior_skeleton(official: str, name: str, overwrite: bool = False) -> list:
    """Nouveau modèle à partir de la structure cachée d'une BrickHeadz officielle (noyau de tête 22885, cadre du corps) et
    de son socle. Tout ce qui se voit est à refaire d'après l'image."""
    return _out(T.prior_skeleton(official, name, overwrite))


@tool
def prior_modules(query: str = "", zone: str | None = None, color: str | int | None = None, limit: int = 8) -> list:
    """Cherche des modules dans les 101 BrickHeadz (les pièces visibles d'une zone d'une figurine). zone : dessus
    (cheveux, chapeau, oreilles), face, tete, corps, bras, jambes, socle, hors. query : mots (personnage, pièces, couleurs).
    Vignettes en retour ; l'id sert à prior_insert."""
    return _out(T.prior_modules(query, zone, color, limit))


@tool
def prior_insert(module: str, recolor: dict | None = None, dx: float = 0, dz: float = 0, dk: float = 0,
                 replace: bool = False, group: str | None = None, dry_run: bool = False, model: str | None = None) -> list:
    """Greffe un module BrickHeadz sur le modèle courant : les zones de tête sont recalées sur le bas de tête du modèle.
    recolor = {"ancienne": "nouvelle"} ; replace=true enlève d'abord les pièces visibles qui occupent la place du module ;
    dx, dz (tenons), dk (plates) : décalage. Contrôle en retour."""
    return _out(T.prior_insert(module, recolor, dx, dz, dk, replace, group, dry_run, model))


def main():
    mcp.run("stdio")


if __name__ == "__main__":
    main()
