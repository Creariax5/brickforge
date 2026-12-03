"""Copilote spatial : comparer des architectures, mêmes données, même temps d'entraînement, même mesure.

Données : data/copilote/jeu2 (96 voisines, 7 champs par pièce dont sa porteuse dans le contexte, tables de points).
Chaque variante ne change qu'une chose par rapport à la référence (v0) :
  v1_gros        largeur 512, 12 couches
  v2_96          96 voisines au lieu de 48
  v3_ou_dabord   la réponse commence par la porteuse et son point, puis la pièce
  v4_distances   la distance 3D entre deux pièces du contexte pèse dans l'attention
  v5_liens       les liens du graphe (qui est accroché à qui) pèsent dans l'attention
  v6_pointeur    la porteuse est désignée par un pointeur sur le contexte
  v7_points_geo  les points d'accroche sont décrits par leur géométrie, et seuls les points qui existent sur la pièce
                 sont permis
Mesure finale (test, 1 000 questions tirées une fois pour toutes parmi celles dont la porteuse est dans les 96) :
  accroche_topk  pièce et couleur imposées, la bonne accroche dans les k premières (une question dont la porteuse est
                 hors des voisines de la variante compte comme ratée) ;
  tout_topk      rien d'imposé, la bonne réponse complète (8 jetons) dans les k premières.

    python -m brickforge.copilote.variantes --variante v4_distances --minutes 40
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

CHAMPS = ["piece", "couleur", "porteuse", "son_point", "mon_point", "sens", "rotation", "glissement"]
ORDRES = {"quoi": [0, 1, 2, 3, 4, 5, 6, 7], "ou": [2, 3, 0, 1, 4, 5, 6, 7]}
BASE = {"d": 384, "couches": 8, "K": 48, "ordre": "quoi", "distances": False, "liens": False, "pointeur": False,
        "points_geo": False, "drop": 0.1}
VARIANTES = {
    "v0_reference": {},
    "v1_gros": {"d": 512, "couches": 12},
    "v2_96": {"K": 96},
    "v3_ou_dabord": {"ordre": "ou"},
    "v4_distances": {"distances": True},
    "v5_liens": {"liens": True},
    "v6_pointeur": {"pointeur": True},
    "v7_points_geo": {"points_geo": True},
}
BORNES = [0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
NEG = -1e4


def appareil():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Tables:
    """Ce que le modèle sait du vocabulaire : valeurs des jetons de position, colonnes S et N, points des pièces."""

    def __init__(self, jeu: Path, dev):
        v = json.loads((jeu / "vocab.json").read_text())
        self.mots = v["mots"]
        self.Kmax, self.CT, self.RT = v["K"], v["CTX_T"], v["REP_T"]
        self.id = {m: i for i, m in enumerate(self.mots)}
        V = len(self.mots)
        val = np.zeros((3, V), np.float32)
        for i, m in enumerate(self.mots):
            for a, (pre, f) in enumerate((("X:", 0.5), ("Y:", 0.4), ("Z:", 0.5))):
                if m.startswith(pre):
                    val[a, i] = int(m[2:]) * f
        self.val = torch.from_numpy(val).to(dev)
        self.S0 = self.id["S:0"]
        self.colS = torch.tensor([i for i, m in enumerate(self.mots) if m.startswith("S:")], device=dev)
        self.colN = torch.tensor([i for i, m in enumerate(self.mots) if m.startswith("N:")], device=dev)
        q = json.loads((jeu / "quart.json").read_text())
        self.TX, self.TZ, self.TO = (torch.tensor(q[k], device=dev) for k in ("X", "Z", "O"))
        p = np.load(jeu / "points.npz")
        self.ptok = torch.from_numpy(p["tok"].astype(np.int64)).to(dev)
        self.pgeo = torch.from_numpy(p["geo"]).to(dev)
        self.pcomplet = torch.from_numpy(p["complet"]).to(dev)


class Bloc(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.drop = h, drop
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.dr = nn.Dropout(drop)

    def forward(self, x, masque):
        n, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=masque.to(q.dtype),
                                           dropout_p=self.drop if self.training else 0.0)
        x = x + self.dr(self.proj(a.transpose(1, 2).reshape(n, L, d)))
        return x + self.dr(self.mlp(self.n2(x)))


class Modele(nn.Module):
    def __init__(self, cfg: dict, V: int, T: Tables):
        super().__init__()
        self.cfg, self.T = cfg, T
        d, K = cfg["d"], cfg["K"]
        self.h = max(1, d // 64)
        self.K, self.ordre = K, ORDRES[cfg["ordre"]]
        L = 1 + K + 1 + 7
        self.pref = K + 2
        self.tok = nn.Embedding(V, d)
        self.champ = nn.Embedding(6, d)
        self.pos = nn.Embedding(L, d)
        self.blocs = nn.ModuleList([Bloc(d, self.h, cfg["drop"]) for _ in range(cfg["couches"])])
        self.fin = nn.LayerNorm(d)
        self.tete = nn.Linear(d, V, bias=False)
        self.tete.weight = self.tok.weight
        m = torch.full((L, L), NEG)
        m[:, :self.pref] = 0.0
        m[self.pref:, self.pref:] = torch.triu(torch.full((L - self.pref, L - self.pref), NEG), 1)
        self.register_buffer("masque", m, persistent=False)
        if cfg["distances"]:
            self.b_dist = nn.Embedding(len(BORNES) + 1, self.h)
            nn.init.zeros_(self.b_dist.weight)
        if cfg["liens"]:
            self.b_lien = nn.Parameter(torch.zeros(self.h))
        if cfg["pointeur"]:
            self.pq, self.pk = nn.Linear(d, d), nn.Linear(d, d)
        if cfg["points_geo"]:
            self.gq = nn.Linear(d, d)
            self.gmlp = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        for e in (self.tok, self.champ, self.pos):
            nn.init.normal_(e.weight, std=0.02)

    def forward(self, ctx, rep):
        """ctx (n, K, 7) ; rep (n, 8) dans l'ordre de la variante ; renvoie les logits (n, 8, V)."""
        n, K, T = ctx.shape[0], self.K, self.T
        c6 = ctx[:, :, :6]
        hc = (self.tok(c6) + self.champ.weight).sum(2) * (c6[:, :, :1] != 0)
        bos = self.tok.weight[T.id["<bos>"]].expand(n, 1, -1)
        sep = self.tok.weight[T.id["<sep>"]].expand(n, 1, -1)
        h = torch.cat([bos, hc, sep, self.tok(rep[:, :-1])], 1) + self.pos.weight
        masque = self.masque.expand(n, self.h, -1, -1)
        if self.cfg["distances"] or self.cfg["liens"]:
            masque = masque.clone()
            if self.cfg["distances"]:
                xyz = torch.stack([T.val[0][ctx[:, :, 2]], T.val[1][ctx[:, :, 3]], T.val[2][ctx[:, :, 4]]], -1)
                dist = torch.cdist(xyz, xyz)
                b = torch.bucketize(dist, torch.tensor(BORNES, device=dist.device))
                masque[:, :, 1:1 + K, 1:1 + K] += self.b_dist(b).permute(0, 3, 1, 2)
            if self.cfg["liens"]:
                par = ctx[:, :, 6] - T.S0
                ok = (ctx[:, :, 6] != 0) & (par >= 0) & (par < K)
                A = F.one_hot(par.clamp(0, K - 1), K).float() * ok[..., None]
                A = ((A + A.transpose(1, 2)) > 0).float()
                masque[:, :, 1:1 + K, 1:1 + K] += A[:, None] * self.b_lien[None, :, None, None]
        for b in self.blocs:
            h = b(h, masque)
        hr = self.fin(h[:, -8:])
        logits = self.tete(hr).float()
        o = self.ordre
        if self.cfg["pointeur"]:
            k = o.index(2)
            sc = torch.einsum("nd,nkd->nk", self.pq(hr[:, k]), self.pk(self.fin(h[:, 1:1 + K]))).float() / math.sqrt(hr.shape[-1])
            lk = torch.full_like(logits[:, k], NEG)
            lk[:, T.colS[:K]] = sc
            logits[:, k] = lk
        if self.cfg["points_geo"]:
            slot = (rep[:, o.index(2)] - T.S0).clamp(0, K - 1)
            porteuse = torch.gather(ctx[:, :, 0], 1, slot[:, None])[:, 0]
            for champ, piece in ((3, porteuse), (4, rep[:, o.index(0)])):
                k = o.index(champ)
                ids, geo, complet = T.ptok[piece], T.pgeo[piece], T.pcomplet[piece]
                e = self.gmlp(geo)
                sc = torch.einsum("nd,nsd->ns", self.gq(hr[:, k]), e).float() / math.sqrt(hr.shape[-1])
                sc = sc * (ids > 0)
                lk = logits[:, k].scatter_add(1, ids, sc)
                pen = torch.zeros_like(lk)
                pen[:, T.colN] = NEG
                pen = pen * complet[:, None].float()
                pen = pen.scatter(1, ids, 0.0)
                logits[:, k] = lk + pen
        return logits


class Donnees:
    def __init__(self, jeu: Path, partie: str, T: Tables, K: int, ordre: list[int], dev, n_max=None, idx=None):
        x = np.load(jeu / f"{partie}.npy")
        if idx is not None:
            x = x[idx]
        Km, CT = T.Kmax, T.CT
        ctx = x[:, 1:1 + Km * CT].reshape(len(x), Km, CT)[:, :K]
        rep = x[:, -8:]
        slot = rep[:, 2].astype(np.int64) - T.S0
        self.dans = slot < K                                      # porteuse dans les voisines de la variante
        if idx is None:                                           # entraînement / validation : seulement les questions possibles
            ctx, rep = ctx[self.dans], rep[self.dans]
        ctx = ctx.copy()
        par = ctx[:, :, 6].astype(np.int64) - T.S0
        ctx[:, :, 6] = np.where((ctx[:, :, 6] != 0) & (par < K), ctx[:, :, 6], 0)
        self.ctx = torch.from_numpy(ctx.astype(np.int32)).to(dev)
        self.rep = torch.from_numpy(rep[:, ordre].astype(np.int32)).to(dev)
        self.T, self.dev = T, dev

    def __len__(self):
        return len(self.rep)

    def lot(self, n, rng, augmente=True):
        i = torch.from_numpy(rng.integers(0, len(self), n)).to(self.dev)
        c, r = self.ctx[i].long(), self.rep[i].long()
        if augmente:
            T = self.T
            for _ in range(3):
                s = torch.from_numpy(rng.random(n) < 0.5).to(self.dev)[:, None]
                X, Z, O = c[:, :, 2], c[:, :, 4], c[:, :, 5]
                c[:, :, 2], c[:, :, 4], c[:, :, 5] = torch.where(s, T.TZ[Z], X), torch.where(s, T.TX[X], Z), torch.where(s, T.TO[O], O)
        return c, r


AUTOCAST = True


def perte(model, c, r):
    with torch.autocast(c.device.type, dtype=torch.bfloat16, enabled=AUTOCAST):
        lg = model(c, r)
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), r.reshape(-1)), lg


@torch.no_grad()
def mesurer(model, data, n=4096, lot=256):
    model.eval()
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(data))[:n]
    o = model.ordre
    tot, acc, piece, champ = 0.0, 0, 0, np.zeros(8)
    for k in range(0, len(idx), lot):
        i = torch.from_numpy(idx[k:k + lot]).to(data.dev)
        c, r = data.ctx[i].long(), data.rep[i].long()
        l, lg = perte(model, c, r)
        tot += l.item() * len(i)
        bon = (lg.argmax(-1) == r)
        par_champ = bon[:, [o.index(f) for f in range(8)]]          # remis dans l'ordre des CHAMPS
        champ += par_champ.float().sum(0).cpu().numpy()
        piece += par_champ[:, 0].sum().item()
        acc += par_champ[:, 2:].all(1).sum().item()
    model.train()
    m = len(idx)
    return {"perte": tot / m, "piece": piece / m, "accroche": acc / m,
            "champs": {nm: round(float(c / m), 4) for nm, c in zip(CHAMPS, champ)}}


@torch.no_grad()
def faisceau(model, c, r, imposer: set, B=10):
    """Recherche en faisceau sur les 8 positions ; les champs de « imposer » prennent la vraie valeur. Rang de la vérité."""
    n = len(c)
    o = model.ordre
    beams = torch.zeros(n, 1, 8, dtype=torch.long, device=c.device)
    sc = torch.zeros(n, 1, device=c.device)
    for k in range(8):
        nb = beams.shape[1]
        cc = c[:, None].expand(-1, nb, -1, -1).reshape(n * nb, *c.shape[1:])
        with torch.autocast(c.device.type, dtype=torch.bfloat16, enabled=AUTOCAST):
            lp = torch.log_softmax(model(cc, beams.view(n * nb, 8))[:, k].float(), -1).view(n, nb, -1)
        if o[k] in imposer:
            t = r[:, k][:, None].expand(-1, nb)
            sc = sc + torch.gather(lp, 2, t[..., None])[..., 0]
            beams = beams.clone()
            beams[:, :, k] = t
            continue
        tot = (sc[:, :, None] + lp).view(n, -1)
        s, i = tot.topk(B, -1)
        src, tok = i // lp.shape[-1], i % lp.shape[-1]
        beams = torch.gather(beams, 1, src[:, :, None].expand(-1, -1, 8)).clone()
        beams[:, :, k] = tok
        sc = s
    juste = (beams == r[:, None]).all(-1)
    return torch.where(juste.any(1), juste.float().argmax(1), torch.full((n,), 999, device=c.device))


def evaluer_test(model, jeu, T, cfg, dev, n=1000):
    xt = np.load(jeu / "test.npy", mmap_mode="r")
    idx = np.sort(np.random.default_rng(7).permutation(len(xt))[:n])
    te = Donnees(jeu, "test", T, cfg["K"], ORDRES[cfg["ordre"]], dev, idx=idx)
    model.eval()
    res = {}
    for nom, imp in (("accroche", {0, 1}), ("tout", set())):
        rangs = []
        for k in range(0, n, 50):
            c, r = te.ctx[k:k + 50].long(), te.rep[k:k + 50].long()
            rangs += faisceau(model, c, r, imp).tolist()
        rg = np.array(rangs)
        rg[~te.dans] = 999                                     # porteuse hors des voisines : ratée
        res.update({f"{nom}_top{k}": round(float((rg < k).mean()), 4) for k in (1, 5, 10)})
    return res


def entrainer(variante: str, jeu: Path, sortie: Path, minutes: float, lot: int, lr: float, mesure_tous: int):
    dev = appareil()
    cfg = dict(BASE, **VARIANTES[variante])
    T = Tables(jeu, dev)
    o = ORDRES[cfg["ordre"]]
    tr = Donnees(jeu, "train", T, cfg["K"], o, dev)
    va = Donnees(jeu, "val", T, cfg["K"], o, dev)
    model = Modele(cfg, len(T.mots), T).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    rng = np.random.default_rng(0)
    out = sortie / variante
    out.mkdir(parents=True, exist_ok=True)
    journal = (out / "journal.jsonl").open("w")
    print(f"{variante} : {dev} ; {n_par / 1e6:.1f} M ; {len(tr)} questions ; cfg {cfg}", flush=True)
    pas, s, t0, meilleur = 10 ** 9, 0, time.time(), float("inf")
    while s < pas:
        s += 1
        f = min(1.0, s / 500) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / pas))) if pas < 10 ** 9 else 1.0)
        for g in opt.param_groups:
            g["lr"] = lr * max(f, 0.02)
        l, _ = perte(model, *tr.lot(lot, rng))
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s == 200:                                          # budget de temps → nombre de pas
            l.item()
            pas = int(200 / (time.time() - t0) * minutes * 60 * 0.93)
            print(f"{variante} : {pas} pas prévus", flush=True)
        if s % 100 == 0:
            print(f"pas {s}/{pas} perte {l.item():.3f} ; {(time.time() - t0) / 60:.1f} min", flush=True)
        if s % mesure_tous == 0 or s == pas:
            m = mesurer(model, va)
            m.update({"pas": s, "minutes": round((time.time() - t0) / 60, 1)})
            journal.write(json.dumps(m) + "\n")
            journal.flush()
            print(json.dumps(m), flush=True)
            if m["perte"] < meilleur:
                meilleur = m["perte"]
                torch.save({"cfg": cfg, "etat": model.state_dict(), "mesure": m}, out / "modele.pt")
    ck = torch.load(out / "modele.pt", map_location=dev)
    model.load_state_dict(ck["etat"])
    res = {"variante": variante, "parametres_M": round(n_par / 1e6, 1), "pas": pas,
           "minutes": round((time.time() - t0) / 60, 1), "val": ck["mesure"], "test": evaluer_test(model, jeu, T, cfg, dev)}
    (out / "resultats.json").write_text(json.dumps(res, indent=1))
    print("RESULTAT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--variante", required=True, choices=list(VARIANTES))
    a.add_argument("--jeu", default="data/copilote/jeu2")
    a.add_argument("--sortie", default="data/copilote/variantes")
    a.add_argument("--minutes", type=float, default=40)
    a.add_argument("--lot", type=int, default=256)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--mesure-tous", type=int, default=1000)
    a.add_argument("--cpu-essai", action="store_true")
    x = a.parse_args()
    entrainer(x.variante, Path(x.jeu), Path(x.sortie), x.minutes, x.lot, x.lr, x.mesure_tous)
