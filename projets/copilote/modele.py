"""Copilote spatial, étape 3 : le modèle et son entraînement.

Un petit transformeur (≈ 15 M de paramètres), une pièce du contexte = un jeton : il lit le contexte en entier (attention dans les deux sens), puis écrit
la réponse jeton par jeton (pièce, couleur, porteuse, son point, mon point, sens, rotation, glissement). La perte ne
porte que sur la réponse. Augmentation : un quart de tour au hasard par question (tables de jeu.py).

    python -m copilote.modele --jeu data/copilote/jeu --sortie data/copilote/run1 --pas 60000

Suivi : <sortie>/journal.jsonl (une ligne par mesure), <sortie>/modele.pt (le meilleur sur la validation).
Mesures sur la validation, en imposant la vérité aux jetons précédents :
  piece      la bonne pièce du premier coup (top-1) ;
  accroche   pièce et couleur imposées, toute l'accroche juste (porteuse, deux points, sens, rotation, glissement) :
             c'est la question « où poser CETTE pièce ? » posée depuis l'Atelier.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


AUTOCAST = False


def appareil():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Copilote(nn.Module):
    """Une pièce du contexte = UN jeton (somme des plongements de ses 6 champs) : la séquence passe de 298 à 57
    jetons (bos, 48 pièces, sep, 7 jetons de réponse décalés). La tête de sortie ne calcule que les 8 positions
    de réponse."""

    def __init__(self, vocab: int, K: int, CT: int, RT: int, d=384, couches=8, tetes=6, drop=0.1):
        super().__init__()
        self.K, self.CT, self.RT = K, CT, RT
        L = 1 + K + 1 + RT - 1
        self.prefixe = 1 + K + 1
        self.tok = nn.Embedding(vocab, d)
        self.champ = nn.Embedding(CT, d)            # quel champ (pièce, couleur, x, y, z, orientation)
        self.pos = nn.Embedding(L, d)
        lay = nn.TransformerEncoderLayer(d, tetes, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.corps = nn.TransformerEncoder(lay, couches, enable_nested_tensor=False)
        self.fin = nn.LayerNorm(d)
        self.tete = nn.Linear(d, vocab, bias=False)
        self.tete.weight = self.tok.weight
        m = torch.full((L, L), float("-inf"))
        m[:, :self.prefixe] = 0.0
        m[self.prefixe:, self.prefixe:] = torch.triu(torch.full((L - self.prefixe, L - self.prefixe), float("-inf")), 1)
        self.register_buffer("masque", m, persistent=False)
        for e in (self.tok, self.champ, self.pos):
            nn.init.normal_(e.weight, std=0.02)

    def forward(self, b):
        """b : lignes complètes (bos, contexte, sep, réponse) ; renvoie les logits des RT jetons de réponse."""
        n, K, CT, RT = b.shape[0], self.K, self.CT, self.RT
        ctx = b[:, 1:1 + K * CT].view(n, K, CT)
        hc = (self.tok(ctx) + self.champ.weight).sum(2) * (ctx[:, :, :1] != 0)      # pièce absente → 0
        bos = self.tok(b[:, :1])
        sep_rep = self.tok(b[:, 1 + K * CT:-1])                                     # sep + 7 premiers jetons
        h = torch.cat([bos, hc, sep_rep], 1) + self.pos.weight
        h = self.corps(h, mask=self.masque)
        return self.tete(self.fin(h[:, -RT:]))


class Donnees:
    def __init__(self, jeu: Path, partie: str, dev):
        self.x = torch.from_numpy(np.load(jeu / f"{partie}.npy").astype(np.int64))
        v = json.loads((jeu / "vocab.json").read_text())
        self.K, self.CT, self.RT = v["K"], v["CTX_T"], v["REP_T"]
        q = json.loads((jeu / "quart.json").read_text())
        self.TX, self.TZ, self.TO = (torch.tensor(q[k]) for k in ("X", "Z", "O"))
        self.dev = dev
        self.x = self.x.to(dev)
        self.TX, self.TZ, self.TO = self.TX.to(dev), self.TZ.to(dev), self.TO.to(dev)

    def __len__(self):
        return len(self.x)

    def lot(self, n, rng, augmente=True):
        i = torch.from_numpy(rng.integers(0, len(self.x), n)).to(self.dev)
        b = self.x[i].clone()
        if augmente:
            c = b[:, 1:1 + self.K * self.CT].view(n, self.K, self.CT)
            q = rng.integers(0, 4, n)                        # 0, 1, 2 ou 3 quarts de tour (uniforme)
            for bit, reps in ((1, 1), (2, 2)):
                s = torch.from_numpy((q & bit) != 0).to(self.dev)[:, None]
                for _ in range(reps):
                    X, Z, O = c[:, :, 2], c[:, :, 4], c[:, :, 5]
                    nX, nZ, nO = torch.where(s, self.TZ[Z], X), torch.where(s, self.TX[X], Z), torch.where(s, self.TO[O], O)
                    c[:, :, 2], c[:, :, 4], c[:, :, 5] = nX, nZ, nO
        return b


def perte(model, b, RT):
    with torch.autocast(b.device.type, dtype=torch.bfloat16, enabled=AUTOCAST):
        logits = model(b).float()
    cible = b[:, -RT:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cible.reshape(-1)), logits, cible


@torch.no_grad()
def mesurer(model, data, RT, n=4096, lot=256):
    model.eval()
    rng = np.random.default_rng(1)
    n = min(n, len(data))
    pertes, ok_piece, ok_acc, champ = [], 0, 0, np.zeros(RT)
    idx = rng.permutation(len(data))[:n]
    for k in range(0, n, lot):
        b = data.x[torch.from_numpy(idx[k:k + lot]).to(data.dev)]
        l, logits, cible = perte(model, b, RT)
        pertes.append(l.item() * len(b))
        bon = (logits.argmax(-1) == cible)
        ok_piece += bon[:, 0].sum().item()
        ok_acc += bon[:, 2:].all(1).sum().item()
        champ += bon.float().sum(0).cpu().numpy()
    model.train()
    noms = ["piece", "couleur", "porteuse", "son_point", "mon_point", "sens", "rotation", "glissement"]
    return {"perte": sum(pertes) / n, "piece": ok_piece / n, "accroche": ok_acc / n,
            "champs": {nm: round(float(c / n), 4) for nm, c in zip(noms, champ)}}


def entrainer(jeu: Path, sortie: Path, pas: int, lot: int, lr: float, d: int, couches: int, mesure_tous: int,
              banc: int = 0):
    dev = appareil()
    sortie.mkdir(parents=True, exist_ok=True)
    tr, va = Donnees(jeu, "train", dev), Donnees(jeu, "val", dev)
    v = json.loads((jeu / "vocab.json").read_text())
    cfg = {"vocab": len(v["mots"]), "K": v["K"], "CT": v["CTX_T"], "RT": v["REP_T"], "d": d, "couches": couches,
           "tetes": max(1, d // 64)}
    model = Copilote(**cfg).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    rng = np.random.default_rng(0)
    if banc:                                         # banc d'essai : pas par seconde, puis on s'arrête
        for s in range(banc + 5):
            if s == 5:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                elif dev.type == "mps":
                    torch.mps.synchronize()
                t0 = time.time()
            l, _, _ = perte(model, tr.lot(lot, rng), tr.RT)
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
        l.item()
        dt = (time.time() - t0) / banc
        print(json.dumps({"lot": lot, "d": d, "couches": couches, "bf16": AUTOCAST, "pas_par_s": round(1 / dt, 2),
                          "questions_par_s": round(lot / dt)}), flush=True)
        return
    with (sortie / "journal.jsonl").open("a") as journal:
        for s in range(1, pas + 1):
            f = min(1.0, s / 1000) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / pas)))   # échauffement puis cosinus
            for g in opt.param_groups:
                g["lr"] = lr * max(f, 0.02)
            l, _, _ = perte(model, tr.lot(lot, rng), tr.RT)
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if s % 100 == 0:
                el = time.time() - t0
                print(f"pas {s}/{pas} perte {l.item():.3f} ; {s / el:.1f} pas/s ; reste {(pas - s) * el / s / 60:.0f} min", flush=True)
            if s % mesure_tous == 0 or s == pas:
                m = mesurer(model, va, tr.RT)
                m.update({"pas": s, "perte_train": round(l.item(), 4), "minutes": round((time.time() - t0) / 60, 1)})
                journal.write(json.dumps(m) + "\n")
                journal.flush()
                print(json.dumps(m), flush=True)
                if m["perte"] < meilleur:
                    meilleur = m["perte"]
                    torch.save({"cfg": cfg, "etat": model.state_dict(), "mesure": m}, sortie / "modele.pt")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--jeu", default="data/copilote/jeu")
    a.add_argument("--sortie", default="data/copilote/run1")
    a.add_argument("--pas", type=int, default=60000)
    a.add_argument("--lot", type=int, default=256)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--d", type=int, default=384)
    a.add_argument("--couches", type=int, default=8)
    a.add_argument("--mesure-tous", type=int, default=1000)
    a.add_argument("--bf16", action="store_true")
    a.add_argument("--banc", type=int, default=0, help="banc d'essai : N pas chronométrés, sans entraîner")
    x = a.parse_args()
    AUTOCAST = x.bf16
    entrainer(Path(x.jeu), Path(x.sortie), x.pas, x.lot, x.lr, x.d, x.couches, x.mesure_tous, x.banc)
