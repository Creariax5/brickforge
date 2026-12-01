"""Serveur MCP de l'Atelier Brick Forge (stdio). Couche fine au-dessus de brickforge/atelier/tools.py.

    .venv/bin/python -m brickforge.atelier.server        # lancé par Claude Code (déclaré dans .mcp.json)
"""

from __future__ import annotations

import functools
import json
import traceback

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from brickforge.atelier import tools as T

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
5. render souvent (labels=true pour lire les numéros des pièces) et comparer à l'image de référence.
6. check (contrôle complet) avant de présenter un modèle comme réussi. model_mark pour nommer une version.
Le modèle est visible en direct dans Brick Forge Lab (Bac à sable, même nom). Tout est versionné : model_undo, model_goto.

SÉLECTION (paramètre select) : {"ids": "p3,p7,p10-p14"}, {"group": "cheveux"}, {"part": "3070b"}, {"color": "bleu marine"},
{"box": {"x": [0, 2], "z": [-1, 1], "k": [30, 40]}}, {"all": true} ; les critères se cumulent."""

mcp = MCPServer("brickforge-atelier", instructions=INSTRUCTIONS)


def _out(d: dict) -> list:
    """Réponse : JSON compact, plus l'image si l'outil en a produit une."""
    img = d.get("image")
    text = json.dumps(d, ensure_ascii=False, separators=(",", ":"), default=str)
    if img:
        return [text, Image(path=img)]
    return [text]


def tool(fn):
    """Déclare un outil ; toute erreur remonte à Claude avec son message (serveur local : rien à cacher)."""
    @functools.wraps(fn)
    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except (ValueError, KeyError, FileNotFoundError, T.Conflict) as e:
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
          group: str | None = None, note: str | None = None, dry_run: bool = False, model: str | None = None) -> list:
    """Pose une pièce par coordonnées : le coin (x min, z min) de son corps en (x, z), son dessous à la hauteur k
    (tenons non compris). haut / avant : orientation (haut, bas, avant, arrière, gauche, droite). Renvoie la pièce, à quoi
    elle s'accroche, et le contrôle. Pour une pièce qui doit tenir sur une autre, attach est plus sûr."""
    return _out(T.place(part, color, x, z, k, haut, avant, group, note, dry_run, model))


@tool
def attach(part: str, color: str | int, to: str, my_snap: str | None = None, option: int | None = None,
           spin: float | None = None, group: str | None = None, note: str | None = None, dry_run: bool = False,
           model: str | None = None) -> list:
    """Accroche une pièce sur un point libre d'une pièce posée (to = « p17.M3 », voir free_snaps). L'Atelier calcule
    position et orientation. my_snap : le point de la nouvelle pièce à utiliser (« F1 », voir part_info) ; sinon, la
    meilleure pose : reliée au plus de pièces, sans collision, debout de préférence. option : choisir une pose de
    attach_options. spin : rotation (0, 90, 180, 270) autour de l'axe du point."""
    return _out(T.attach(part, color, to, my_snap, option, spin, group, note, dry_run, model))


@tool
def attach_options(part: str, to: str, color: str | int = 71, my_snap: str | None = None, limit: int = 10,
                   model: str | None = None) -> list:
    """Les poses possibles de `part` accrochée sur `to`, numérotées (pour attach(option=n)) : emprise, orientation,
    nombre d'accroches, pièces reliées, ok (reliée et sans collision)."""
    return _out(T.attach_options(part, to, color, my_snap, limit, model))


@tool
def free_snaps(select: dict | str | None = None, kind: str | None = None, direction: str | None = None,
               accessible: bool = True, outside: bool | None = None, limit: int = 60, model: str | None = None) -> list:
    """Points d'accroche libres des pièces sélectionnées (toutes par défaut) : nom (« p17.M3 »), type (tenon, creux,
    clip, barre), direction vers laquelle il s'ouvre, position (x, z, k). accessible=true : seulement ceux devant
    lesquels il n'y a ni matière ni table. « dehors » : le point est visible de l'extérieur (sinon il est dans un creux du
    modèle) ; outside=true pour ne garder que ceux-là. Filtre par kind et direction (ex. les tenons tournés vers l'avant)."""
    return _out(T.free_snaps(select, kind, direction, accessible, outside, limit, model))


# ------------------------------------------------------------------ modifier

@tool
def move(select: dict | str, dx: float = 0, dz: float = 0, dk: float = 0, dry_run: bool = False,
         model: str | None = None) -> list:
    """Déplace des pièces de (dx, dz) tenons et dk plates."""
    return _out(T.move(select, dx, dz, dk, dry_run, model))


@tool
def rotate(select: dict | str, deg: float = 90, axis: str = "haut", pivot: dict | None = None, dry_run: bool = False,
           model: str | None = None) -> list:
    """Tourne des pièces de `deg` degrés autour d'un axe (haut = vertical, droite = axe x, avant = axe z), anti-horaire vu
    depuis le bout de l'axe, autour de pivot {x, z, k} (centre de la sélection par défaut)."""
    return _out(T.rotate(select, deg, axis, pivot, dry_run, model))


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


def main():
    mcp.run("stdio")


if __name__ == "__main__":
    main()
