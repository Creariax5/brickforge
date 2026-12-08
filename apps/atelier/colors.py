"""Couleurs LDraw (data/ldraw/LDConfig.ldr) avec des noms français pour les plus courantes.

Bibliothèque, sans commande : importée par les autres modules de l'Atelier (tools, catalog, view, compare…).
"""

from __future__ import annotations

import re

from atelier.geom import ROOT, norm

LD: dict[int, dict] = {}
for _l in (ROOT / "data" / "ldraw" / "LDConfig.ldr").read_text(errors="ignore").splitlines():
    _m = re.match(r"0 !COLOUR (\S+)\s+CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})(.*)", _l)
    if _m:
        LD[int(_m.group(2))] = {"name": _m.group(1).replace("_", " "), "hex": _m.group(3).upper(),
                                "trans": "ALPHA" in _m.group(4)}

FR = {
    0: "noir", 1: "bleu", 2: "vert", 4: "rouge", 5: "rose foncé", 6: "marron", 14: "jaune", 15: "blanc",
    19: "beige", 25: "orange", 26: "magenta", 27: "vert lime", 28: "beige foncé", 29: "rose", 70: "brun-roux",
    71: "gris clair", 72: "gris foncé", 73: "bleu moyen", 78: "chair claire", 84: "nougat", 85: "violet foncé",
    92: "chair", 191: "jaune orangé", 212: "bleu ciel", 226: "jaune clair", 272: "bleu marine", 288: "vert foncé",
    308: "brun foncé", 320: "rouge foncé", 321: "azur foncé", 322: "azur", 326: "vert clair", 330: "olive",
    378: "vert sable", 379: "bleu sable", 484: "orange foncé", 10: "vert vif", 30: "lavande", 31: "lilas",
    47: "transparent", 36: "rouge transparent", 33: "bleu transparent", 46: "jaune transparent",
}
_SYN = {"bleu fonce": 272, "marine": 272, "navy": 272, "brun": 70, "brun roux": 70, "marron roux": 70,
        "peau": 78, "peau claire": 78, "gris": 71, "gris moyen": 71, "beige clair": 19, "tan": 19, "dark tan": 28,
        "transparent clair": 47, "argent": 179}


def name(code: int) -> str:
    c = int(code)
    if c in FR:
        return FR[c]
    return LD.get(c, {}).get("name", f"couleur {c}")


def label(code: int) -> str:
    return f"{int(code)} {name(code)}"


def resolve(color) -> int:
    """Code LDraw à partir d'un code, d'un nom français ou anglais (« bleu marine », « Dark Blue »), ou « #RRGGBB »."""
    if isinstance(color, (int, float)) or (isinstance(color, str) and color.strip().lstrip("-").isdigit()):
        c = int(color)
        if c not in LD:
            raise ValueError(f"code couleur LDraw inconnu : {c}")
        return c
    s = str(color).strip()
    if re.fullmatch(r"#?[0-9A-Fa-f]{6}", s):
        return nearest_hex(s, COMMON)
    n = norm(s)
    if not n:
        raise ValueError(f"couleur inconnue « {color} »")
    for c, fr in FR.items():
        if norm(fr) == n:
            return c
    if n in _SYN:
        return _SYN[n]
    ng = n.replace("gray", "grey")
    for c, v in LD.items():
        if norm(v["name"]).replace("gray", "grey") == ng:
            return c
    cands = [c for c, v in LD.items() if ng in norm(v["name"]).replace("gray", "grey")] + [c for c, fr in FR.items() if n in norm(fr)]
    if cands:
        return cands[0]
    raise ValueError(f"couleur inconnue « {color} »")


def nearest_hex(h: str, among=None) -> int:
    h = h.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    pool = among or [c for c, v in LD.items() if not v["trans"] and c < 10000]

    def dist(c):
        v = LD[c]["hex"]
        q = [int(v[i:i + 2], 16) for i in (0, 2, 4)]
        # distance « redmean » : simple et assez fidèle à l'œil
        r = (rgb[0] + q[0]) / 2
        dr, dg, db = rgb[0] - q[0], rgb[1] - q[1], rgb[2] - q[2]
        return (2 + r / 256) * dr * dr + 4 * dg * dg + (2 + (255 - r) / 256) * db * db
    return min(pool, key=dist)


def bgr(code: int) -> tuple[int, int, int]:
    v = LD.get(int(code), {"hex": "808080"})["hex"]
    return int(v[4:6], 16), int(v[2:4], 16), int(v[0:2], 16)


# couleurs unies courantes : celles qu'on propose pour lire une image (pas de nacré, métallisé, moucheté…)
COMMON = [c for c in FR if c in LD and not LD[c]["trans"]]
