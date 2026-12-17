"""Métriques 3D BrickNet : découpage exact des tokens en 4 axes (Pièce, Couleur, Branchement 3D, Syntaxe).

Au lieu d'une seule `token_accuracy` globale (~87 %) noyée par ~78 % de syntaxe mécanique
(`\\n`, `|`, `stud`, `hole`, IDs de nœuds), ce module classifie chaque token d'une complétion
BrickNet en 4 catégories exactes :

  - `part`   : le type de pièce LEGO (`brick 2x2`, `slope curved 2x1`, `plate 1x4`...)
  - `color`  : la couleur LDraw (`olive green`, `tan`, `dark bluish gray`, `pearl gold`...)
  - `conn`   : le branchement 3D (quel parent, quel connecteur/indice, quel angle yaw, articulation hinge/ball/axle)
  - `syntax` : la grammaire mécanique pure (`\\n`, `|`, ID séquentiel du nœud courant, mots-clés `stud`/`hole` par défaut)

Et agrège également `3d` = union exacte de `part + color + conn` (les vrais choix 3D).
"""

from __future__ import annotations

from typing import Sequence

_EDGE_STRUCT_WORDS = {"stud", "hole"}
_ARTIC_WORDS = {"hinge", "ball", "axle", "fixed", "clip", "bar", "pin", "technic"}


def classify_bricknet_char_spans(text: str) -> list[str]:
    """Retourne la catégorie (`part` | `color` | `conn` | `syntax`) pour chaque caractère de `text`.

    Format BrickNet ligne par ligne :
      - Ligne nœud : `<nid> <part name> | <color name>\\n`
      - Ligne arête : `<parent_id> <kind> <sub1> <idx1> <sub2> <idx2> <yaw>\\n`
    """
    n = len(text)
    cats = ["syntax"] * n
    pos = 0
    for line in text.splitlines(keepends=True):
        ln = len(line)
        body = line.rstrip("\r\n")
        blen = len(body)
        if not body.strip():
            pos += ln
            continue

        if "|" in body:
            # Ligne nœud : "<nid> <part> | <color>"
            pipe_i = body.index("|")
            first_sp = body.find(" ")
            if first_sp != -1 and first_sp < pipe_i:
                # Partie <part> entre premier espace et '|'
                p_start = first_sp + 1
                p_end = pipe_i
                while p_start < p_end and body[p_start] == " ":
                    p_start += 1
                while p_end > p_start and body[p_end - 1] == " ":
                    p_end -= 1
                for k in range(p_start, p_end):
                    cats[pos + k] = "part"
            # Partie <color> après '|'
            c_start = pipe_i + 1
            c_end = blen
            while c_start < c_end and body[c_start] == " ":
                c_start += 1
            while c_end > c_start and body[c_end - 1] == " ":
                c_end -= 1
            for k in range(c_start, c_end):
                cats[pos + k] = "color"
        else:
            # Ligne arête : "<parent_id> <kind> <sub1> <idx1> <sub2> <idx2> <yaw>"
            # On parcourt mot par mot avec leurs offsets exacts
            idx = 0
            tok_num = 0
            while idx < blen:
                while idx < blen and body[idx] == " ":
                    idx += 1
                if idx >= blen:
                    break
                w_start = idx
                while idx < blen and body[idx] != " ":
                    idx += 1
                word = body[w_start:idx]
                w_low = word.lower()
                # tok 0 = parent_id (vrai choix 3D de branchement)
                # tok 1 = kind (stud = syntaxe par défaut, articulation = conn 3D)
                # mots "stud"/"hole" = syntaxe mécanique ; indices/yaw/articulations = conn 3D
                if tok_num == 0:
                    cat = "conn"
                elif w_low in _EDGE_STRUCT_WORDS:
                    cat = "syntax"
                elif w_low in _ARTIC_WORDS:
                    cat = "conn"
                else:
                    cat = "conn"
                for k in range(w_start, idx):
                    cats[pos + k] = cat
                tok_num += 1
        pos += ln
    return cats


def classify_token_ids(tokenizer: Any, token_ids: Sequence[int]) -> list[str]:
    """Classifie chaque token d'une séquence d'IDs BrickNet en `part` | `color` | `conn` | `syntax`.

    Décode les tokens individuellement (fast & exact sur Qwen3.5 BPE) pour aligner chaque token
    sur sa plage de caractères dans le texte complet.
    """
    pieces: list[str] = []
    for tid in token_ids:
        pieces.append(tokenizer.decode([int(tid)], skip_special_tokens=False))
    full_text = "".join(pieces)
    char_cats = classify_bricknet_char_spans(full_text)

    out: list[str] = []
    cur = 0
    for p in pieces:
        plen = len(p)
        if plen == 0:
            out.append("syntax")
            continue
        span = char_cats[cur : cur + plen]
        cur += plen
        # Priorité aux catégories 3D si le token porte un espace de préfixe + un mot 3D (BPE " brown", " 90")
        non_syn = [c for c in span if c != "syntax"]
        if non_syn:
            # Vote majoritaire parmi les caractères non-syntaxiques du token
            out.append(max(set(non_syn), key=non_syn.count))
        else:
            out.append("syntax")
    return out


def aggregate_3d_token_metrics(
    categories: Sequence[str],
    correct_flags: Sequence[bool],
) -> dict[str, float]:
    """Calcule les accuracies par axe (`part`, `color`, `conn`, `syntax`, `3d`, `all`) et leurs parts (%)."""
    counts = {"part": [0, 0], "color": [0, 0], "conn": [0, 0], "syntax": [0, 0]}
    for cat, ok in zip(categories, correct_flags):
        if cat not in counts:
            cat = "syntax"
        counts[cat][1] += 1
        if ok:
            counts[cat][0] += 1

    tot = sum(v[1] for v in counts.values())
    tot_ok = sum(v[0] for v in counts.values())
    d3_tot = counts["part"][1] + counts["color"][1] + counts["conn"][1]
    d3_ok = counts["part"][0] + counts["color"][0] + counts["conn"][0]

    res: dict[str, float] = {
        "val_acc": round(tot_ok / max(tot, 1), 4),
        "val_acc_3d": round(d3_ok / max(d3_tot, 1), 4),
        "val_share_3d": round(d3_tot / max(tot, 1), 4),
    }
    for k, (ok, n) in counts.items():
        res[f"val_acc_{k}"] = round(ok / max(n, 1), 4)
        res[f"val_share_{k}"] = round(n / max(tot, 1), 4)
    return res


def _self_test() -> None:
    sample = (
        "a brick 2x4 | olive green\n"
        "b slope curved 2x1 | tan\n"
        "a stud stud b hole a 90\n"
        "c plate 1x2 | dark bluish gray\n"
        "b ball socket a ball a 0\n"
    )
    cats = classify_bricknet_char_spans(sample)
    assert len(cats) == len(sample)
    # Vérifie que "olive green" est 100 % color, "brick 2x4" est 100 % part, "90" est conn
    i_part = sample.index("brick 2x4")
    assert all(c == "part" for c in cats[i_part : i_part + len("brick 2x4")])
    i_col = sample.index("olive green")
    assert all(c == "color" for c in cats[i_col : i_col + len("olive green")])
    i_yaw = sample.index("90")
    assert all(c == "conn" for c in cats[i_yaw : i_yaw + 2])
    i_pipe = sample.index("|")
    assert cats[i_pipe] == "syntax"
    m = aggregate_3d_token_metrics(cats, [True] * len(cats))
    assert m["val_acc_3d"] == 1.0 and 0.25 < m["val_share_3d"] < 0.75, m
    print(f"✅ metriques_3d self-test OK | share_3d={m['val_share_3d']*100:.1f}% (part={m['val_share_part']*100:.1f}%, color={m['val_share_color']*100:.1f}%, conn={m['val_share_conn']*100:.1f}%, syntax={m['val_share_syntax']*100:.1f}%)")


if __name__ == "__main__":
    _self_test()
