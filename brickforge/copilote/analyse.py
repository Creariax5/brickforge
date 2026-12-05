"""Copilote spatial : analyse fine des variantes (sur la machine d'entraînement, après la série).

Pour chaque variante entraînée : 3 000 questions du test, toujours les mêmes, et pour chacune
  - le rang de la bonne accroche (pièce imposée) et de la bonne réponse complète (faisceau de 10) ;
  - pour chacun des 8 champs, juste ou non en imposant la vérité aux jetons précédents.
→ <sortie>/<variante>/rangs.npz. Les comparaisons appariées (même question pour deux variantes) se font ensuite en
local avec rapport.py.

    python -m brickforge.copilote.analyse --n 3000
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch

V = None                               # module des variantes (copie figée de la série sur le Mac), choisi par --module


def une(variante_dir: Path, jeu: Path, T, dev, idx):
    ck = torch.load(variante_dir / "modele.pt", map_location=dev)
    cfg = dict(V.BASE, **ck["cfg"])
    cfg.pop("minutes", None)
    model = V.Modele(cfg, len(T.mots), T).to(dev)
    model.load_state_dict(ck["etat"])
    model.eval()
    o = V.ORDRES[cfg["ordre"]]
    te = V.Donnees(jeu, "test", T, cfg["K"], o, dev, idx=idx)
    out = {}
    for nom, imp in (("accroche", {0, 1}), ("tout", set())):
        r = []
        for k in range(0, len(idx), 50):
            r += V.faisceau(model, te.ctx[k:k + 50].long(), te.rep[k:k + 50].long(), imp).tolist()
        r = np.array(r)
        r[~te.dans] = 999
        out[f"rang_{nom}"] = r
    champs = []
    with torch.no_grad():
        for k in range(0, len(idx), 200):
            c, rr = te.ctx[k:k + 200].long(), te.rep[k:k + 200].long()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=V.AUTOCAST):
                lg = model(c, rr)
            bon = (lg.float().argmax(-1) == rr)[:, [o.index(f) for f in range(8)]]
            champs.append(bon.cpu().numpy())
    ch = np.concatenate(champs)
    ch[~te.dans, 2:] = False
    out["champs"] = ch
    out["dans"] = te.dans
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--jeu", default="data/copilote/jeu2")
    a.add_argument("--sortie", default="data/copilote/variantes")
    a.add_argument("--n", type=int, default=3000)
    a.add_argument("--module", default="variantes_nuit")
    x = a.parse_args()
    V = importlib.import_module(f"brickforge.copilote.{x.module}")
    dev = V.appareil()
    jeu = Path(x.jeu)
    T = V.Tables(jeu, dev)
    n_test = len(np.load(jeu / "test.npy", mmap_mode="r"))
    idx = np.sort(np.random.default_rng(11).permutation(n_test)[:x.n])
    for d in sorted(Path(x.sortie).iterdir()):
        if not (d / "modele.pt").exists() or (d / "rangs.npz").exists():
            continue
        t0 = time.time()
        try:
            r = une(d, jeu, T, dev, idx)
            np.savez_compressed(d / "rangs.npz", idx=idx, **r)
            print(d.name, "ok", f"{(time.time() - t0) / 60:.1f} min",
                  {k: round(float((v < 5).mean()), 4) for k, v in r.items() if k.startswith("rang")}, flush=True)
        except Exception as e:  # noqa: BLE001
            print(d.name, "ERREUR", repr(e)[:300], flush=True)
    print("ANALYSE FINIE", flush=True)
