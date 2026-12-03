"""Copilote spatial : top-k de l'accroche sur le test (pièce et couleur imposées), comme depuis l'Atelier.

    python -m brickforge.copilote.evaluer --modele data/copilote/run2/modele.pt --n 1000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from brickforge.copilote.modele import Copilote


@torch.no_grad()
def topk(modele: Path, jeu: Path, partie="test", n=1000, faisceau=10, filtre=None):
    ck = torch.load(modele, map_location="cpu")
    net = Copilote(**ck["cfg"]).eval()
    net.load_state_dict(ck["etat"])
    v = json.loads((jeu / "vocab.json").read_text())
    RT = v["REP_T"]
    X = np.load(jeu / f"{partie}.npy")
    if filtre is not None:
        X = X[filtre]
    X = torch.from_numpy(X[np.random.default_rng(0).permutation(len(X))[:n]].astype(np.int64))
    rangs = []
    for b in X.split(100):
        nb = len(b)
        beams = b[:, None, :].clone()                                 # (nb, 1, L) ; jetons 0-1 (pièce, couleur) vrais
        scores = torch.zeros(nb, 1)
        for k in range(2, RT):
            B = beams.shape[1]
            lp = torch.log_softmax(net(beams.view(nb * B, -1))[:, k].float(), -1).view(nb, B, -1)
            tot = (scores[:, :, None] + lp).view(nb, -1)
            s, i = tot.topk(faisceau, -1)
            src, tok = i // lp.shape[-1], i % lp.shape[-1]
            beams = torch.gather(beams, 1, src[:, :, None].expand(-1, -1, beams.shape[-1])).clone()
            beams[:, :, -RT + k] = tok
            scores = s
        juste = (beams[:, :, -RT + 2:] == b[:, None, -RT + 2:]).all(-1)    # (nb, faisceau)
        r = torch.where(juste.any(1), juste.float().argmax(1), torch.full((nb,), 999))
        rangs += r.tolist()
    r = np.array(rangs)
    return {f"top{k}": round(float((r < k).mean()), 4) for k in (1, 3, 5, 10)} | {"n": len(r)}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--modele", default="data/copilote/run2/modele.pt")
    a.add_argument("--jeu", default="data/copilote/jeu")
    a.add_argument("--n", type=int, default=1000)
    x = a.parse_args()
    print(json.dumps(topk(Path(x.modele), Path(x.jeu), n=x.n)))
