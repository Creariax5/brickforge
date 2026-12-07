"""Copilote spatial : comparer des architectures, mêmes données, même temps d'entraînement, même mesure.

Données : data/copilote/jeu2 (96 voisines, 7 champs par pièce dont sa porteuse dans le contexte, tables de points).
ATTENTION : jeu2/boites.npz (variantes v8_voxels, v13, v14) et jeu2/test_meta.json (rapport.py) ont été produits hors
dépôt ; aucun script de projets/ ne les régénère. Sans eux, v8/v13/v14 échouent (T.boite absent).
Chaque variante ne change qu'une chose par rapport à la référence (v0) :
  v1_gros        largeur 512, 12 couches
  v2_96          96 voisines au lieu de 48
  v3_ou_dabord   la réponse commence par la porteuse et son point, puis la pièce
  v4_distances   la distance 3D entre deux pièces du contexte pèse dans l'attention
  v5_liens       les liens du graphe (qui est accroché à qui) pèsent dans l'attention
  v6_pointeur    la porteuse est désignée par un pointeur sur le contexte
  v7_points_geo  les points d'accroche sont décrits par leur géométrie, et seuls les points qui existent sur la pièce
                 sont permis
  v8_voxels      vision en voxels : les voisines deviennent une grille 3D (plein / dessus libre), lue par une
                 convolution 3D, 64 jetons de plus
  v9_graphe_pur  sans aucune position : seulement les pièces et les liens du graphe (la géométrie sert-elle ?)
  v10_profond_etroit  largeur 256, 16 couches
  v11_aux_masque on cache 15 % des voisines et le modèle doit aussi les deviner (tâche annexe, comme BERT)
  v12_bruit      on retire au hasard 20 % des voisines (jamais la porteuse) : robustesse pour le builder
  v13_combo      v4 + v5 + v6 + v7 + v8 ensemble
  v14_combo_long v13 avec 90 min au lieu de 40
Troisième série (référence r0 = v6, places vides du pointeur masquées) :
  r0b_graine     r0 avec une autre graine (bruit d'un entraînement à l'autre)
  r1_pointeur_bruit  v6 + v12 ;  r2_plus_distances  + v4 ;  r3_32 / r4_96  v6 avec 32 / 96 voisines
  r5_ou_dabord   v6 + v12, la réponse commence par la porteuse
Mesure finale (test, 1 000 questions tirées une fois pour toutes parmi celles dont la porteuse est dans les 96) :
  accroche_topk  pièce et couleur imposées, la bonne accroche dans les k premières (une question dont la porteuse est
                 hors des voisines de la variante compte comme ratée) ;
  tout_topk      rien d'imposé, la bonne réponse complète (8 jetons) dans les k premières.

    python -m copilote.variantes --variante v4_distances --minutes 40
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
        "pointeur_points": False, "points_geo": False, "voxels": False, "sans_position": False, "aux_masque": False,
        "bruit": False, "drop": 0.1, "graine": 0}
VARIANTES = {
    "v0_reference": {},
    "v1_gros": {"d": 512, "couches": 12},
    "v2_96": {"K": 96},
    "v3_ou_dabord": {"ordre": "ou"},
    "v4_distances": {"distances": True},
    "v5_liens": {"liens": True},
    "v6_pointeur": {"pointeur": True},
    "v7_points_geo": {"points_geo": True},
    # deuxième série (nuit)
    "v8_voxels": {"voxels": True},
    "v9_graphe_pur": {"sans_position": True, "liens": True},
    "v10_profond_etroit": {"d": 256, "couches": 16},
    "v11_aux_masque": {"aux_masque": True},
    "v12_bruit": {"bruit": True},
    "v13_combo": {"distances": True, "liens": True, "pointeur": True, "points_geo": True, "voxels": True},
    "v14_combo_long": {"distances": True, "liens": True, "pointeur": True, "points_geo": True, "voxels": True,
                       "minutes": 90},
    # troisième série : le pointeur (places vides masquées) devient la référence
    "r0_pointeur": {"pointeur": True},
    "r0b_graine": {"pointeur": True, "graine": 1},
    "r1_pointeur_bruit": {"pointeur": True, "bruit": True},
    "r2_plus_distances": {"pointeur": True, "bruit": True, "distances": True},
    "r3_32": {"pointeur": True, "K": 32},
    "r4_96": {"pointeur": True, "K": 96},
    "r5_ou_dabord": {"pointeur": True, "bruit": True, "ordre": "ou"},
    # quatrième série : base r3 (pointeur + 32 voisines), données élargies, pointeur sur les vrais points, taille
    "s4_base": {"pointeur": True, "K": 32},
    "s4_pts": {"pointeur": True, "K": 32, "pointeur_points": True},
    "s4_moyen": {"pointeur": True, "K": 32, "d": 512, "couches": 12},
    "s4_moyen_pts": {"pointeur": True, "K": 32, "d": 512, "couches": 12, "pointeur_points": True},
    "s4_gros": {"pointeur": True, "K": 32, "d": 768, "couches": 12},
}
GRILLE = 16                    # vision en voxels : 16 × 16 × 16 cases (1 tenon × 1 plate × 1 tenon) autour de la dernière posée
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
        if (jeu / "boites.npz").exists():
            b = np.load(jeu / "boites.npz")
            self.boite = torch.from_numpy(b["boite"]).to(dev)
            self.bok = torch.from_numpy(b["ok"]).to(dev)
            self.orient = torch.from_numpy(b["orient"]).to(dev)
        self.inconnu = self.id["<inconnu>"]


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
        self.nv = 64 if cfg["voxels"] else 0
        L = 1 + K + self.nv + 1 + 7
        self.pref = K + self.nv + 2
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
        if cfg.get("pointeur_points"):
            self.pt_q, self.pt_ctx = nn.Linear(d, d), nn.Linear(d, d)
            self.pt_geo = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        if cfg["points_geo"]:
            self.gq = nn.Linear(d, d)
            self.gmlp = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        if cfg["voxels"]:
            self.conv = nn.Sequential(nn.Conv3d(2, 32, 3, padding=1), nn.GELU(), nn.Conv3d(32, 64, 4, stride=2, padding=1),
                                      nn.GELU(), nn.Conv3d(64, d, 4, stride=2, padding=1))
            c = (torch.arange(GRILLE) - GRILLE // 2 + 0.5)
            self.register_buffer("centres", torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).view(-1, 3), persistent=False)
        if cfg["aux_masque"]:
            self.aux = True
        for e in (self.tok, self.champ, self.pos):
            nn.init.normal_(e.weight, std=0.02)

    def grille(self, ctx):
        """Les voisines en voxels (boîtes) : canal 0 plein, canal 1 la couche juste au-dessus (où l'on peut poser)."""
        T, n, K = self.T, ctx.shape[0], ctx.shape[1]
        P = ctx[:, :, 0]
        B = T.boite[P]                                                       # (n, K, 6) LDU, repère de la pièce
        R = T.orient[ctx[:, :, 5]]                                           # (n, K, 3, 3)
        lo, hi = B[..., :3], B[..., 3:]
        coins = torch.stack([torch.where(torch.tensor(m, device=B.device, dtype=torch.bool), hi, lo)
                             for m in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))], 2)
        w = torch.einsum("nkij,nkcj->nkci", R, coins)                        # (n, K, 8, 3)
        w = w * torch.tensor([1 / 20, -1 / 8, 1 / 20], device=w.device)
        org = torch.stack([T.val[0][ctx[:, :, 2]], T.val[1][ctx[:, :, 3]] / 0.4, T.val[2][ctx[:, :, 4]]], -1)
        mn, mx = w.min(2).values + org[:, :, None, :][:, :, 0], w.max(2).values + org[:, :, None, :][:, :, 0]
        ok = (T.bok[P] & (P != 0))[..., None]
        cen = self.centres                                                    # (G³, 3)
        dedans = ((cen[None, None] + 0.5 > mn[:, :, None] + 1e-3) & (cen[None, None] - 0.5 < mx[:, :, None] - 1e-3)).all(-1) & ok
        plein = dedans.any(1).float()
        haut = mx.clone(); haut[..., 1] = mx[..., 1] + 1; bas = mn.clone(); bas[..., 1] = mx[..., 1]
        dessus = ((cen[None, None] + 0.5 > bas[:, :, None] + 1e-3) & (cen[None, None] - 0.5 < haut[:, :, None] - 1e-3)).all(-1) & ok
        dessus = dessus.any(1).float() * (1 - plein)
        G = GRILLE
        return torch.stack([plein, dessus], 1).view(n, 2, G, G, G)

    def forward(self, ctx, rep, retour_ctx=False):
        """ctx (n, K, 7) ; rep (n, 8) dans l'ordre de la variante ; renvoie les logits (n, 8, V)."""
        n, K, T = ctx.shape[0], self.K, self.T
        c6 = ctx[:, :, :6]
        if self.cfg["sans_position"]:
            c6 = c6.clone()
            c6[:, :, 2:5] = 0
        hc = (self.tok(c6) + self.champ.weight).sum(2) * (c6[:, :, :1] != 0)
        bos = self.tok.weight[T.id["<bos>"]].expand(n, 1, -1)
        sep = self.tok.weight[T.id["<sep>"]].expand(n, 1, -1)
        morceaux = [bos, hc]
        if self.nv:
            g = self.conv(self.grille(ctx).to(hc.dtype))                       # (n, d, 4, 4, 4)
            morceaux.append(g.flatten(2).transpose(1, 2))
        h = torch.cat(morceaux + [sep, self.tok(rep[:, :-1])], 1) + self.pos.weight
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
        if retour_ctx:
            self._hctx = self.tete(self.fin(h[:, 1:1 + K])).float()
        o = self.ordre
        h_ctx_fin = self.fin(h[:, 1:1 + K]) if (self.cfg["pointeur"] or self.cfg.get("pointeur_points")) else None
        if self.cfg["pointeur"]:
            k = o.index(2)
            sc = torch.einsum("nd,nkd->nk", self.pq(hr[:, k]), self.pk(h_ctx_fin)).float() / math.sqrt(hr.shape[-1])
            lk = torch.full_like(logits[:, k], NEG)
            lk[:, T.colS[:K]] = sc.masked_fill(ctx[:, :, 0] == 0, NEG)      # places vides (ou retirées) interdites
            logits[:, k] = lk
        if self.cfg.get("pointeur_points"):
            k = o.index(3)
            slot = (rep[:, o.index(2)] - T.S0).clamp(0, K - 1)
            porteuse = torch.gather(ctx[:, :, 0], 1, slot[:, None])[:, 0]
            ph = torch.gather(h_ctx_fin, 1, slot[:, None, None].expand(-1, 1, h_ctx_fin.shape[-1]))[:, 0]
            ids, geo, complet = T.ptok[porteuse], T.pgeo[porteuse], T.pcomplet[porteuse]
            q = self.pt_q(hr[:, k]) + self.pt_ctx(ph)
            sc = torch.einsum("nd,nsd->ns", q, self.pt_geo(geo)).float() / math.sqrt(hr.shape[-1])
            valide = (ids > 0) & (ids != T.inconnu)
            lk = torch.full_like(logits[:, k], NEG)
            lk = lk.scatter(1, ids, torch.where(valide, sc, lk.gather(1, ids)))
            lk[:, 0] = NEG
            logits[:, k] = torch.where(complet[:, None], lk, logits[:, k])
        if self.cfg["points_geo"]:
            slot = (rep[:, o.index(2)] - T.S0).clamp(0, K - 1)
            porteuse = torch.gather(ctx[:, :, 0], 1, slot[:, None])[:, 0]
            for champ, piece in ((3, porteuse), (4, rep[:, o.index(0)])):
                k = o.index(champ)
                ids, geo, complet = T.ptok[piece], T.pgeo[piece], T.pcomplet[piece]
                e = self.gmlp(geo)
                sc = torch.einsum("nd,nsd->ns", self.gq(hr[:, k]), e).float() / math.sqrt(hr.shape[-1])
                valide = (ids > 0) & (ids != T.inconnu)
                sc = sc * valide
                lk = logits[:, k].scatter_add(1, ids, sc)
                pen = torch.zeros_like(lk)
                pen[:, T.colN] = NEG
                pen = pen * complet[:, None].float()
                pen = pen.scatter(1, torch.where(valide, ids, torch.zeros_like(ids)), 0.0)
                logits[:, k] = lk + pen
        return logits


class Donnees:
    def __init__(self, jeu: Path, partie: str, T: Tables, K: int, ordre: list[int], dev, n_max=None, idx=None,
                 fichiers: list[Path] | None = None):
        paths = fichiers if fichiers else [jeu / f"{partie}.npy"]
        ctxs, reps, dans_list = [], [], []
        CT = T.CT
        for p in paths:
            x = np.load(p, mmap_mode="r" if idx is not None else None)
            if idx is not None:
                x = np.asarray(x[idx])
            Km = (x.shape[1] - 2 - T.RT) // CT
            c = x[:, 1:1 + Km * CT].reshape(len(x), Km, CT)[:, :K]
            r = x[:, -T.RT:]
            slot = r[:, 2].astype(np.int64) - T.S0
            dans = (slot >= 0) & (slot < K)
            if idx is None:
                c, r = c[dans], r[dans]
            if len(T.mots) > 32767:
                raise ValueError(f"vocabulaire trop grand ({len(T.mots)}) pour le stockage int16")
            c = np.array(c, dtype=np.int16, copy=True)
            par = c[:, :, 6].astype(np.int64) - T.S0
            c[:, :, 6] = np.where((c[:, :, 6] != 0) & (par >= 0) & (par < K), c[:, :, 6], 0)
            ctxs.append(c)
            reps.append(np.array(r[:, ordre], dtype=np.int16, copy=True))
            dans_list.append(dans)
        ctx = np.concatenate(ctxs) if len(ctxs) > 1 else ctxs[0]
        rep = np.concatenate(reps) if len(reps) > 1 else reps[0]
        self.dans = np.concatenate(dans_list) if len(dans_list) > 1 else dans_list[0]
        # grands jeux d'entraînement (>100k) gardés en int16 sur CPU pour économiser 4× de RAM/VRAM
        if idx is None and len(rep) > 100_000:
            self.ctx = torch.from_numpy(ctx)
            self.rep = torch.from_numpy(rep)
            self.sur_cpu = True
        else:
            self.ctx = torch.from_numpy(ctx.astype(np.int32)).to(dev)
            self.rep = torch.from_numpy(rep.astype(np.int32)).to(dev)
            self.sur_cpu = False
        self.T, self.dev = T, dev

    def __len__(self):
        return len(self.rep)

    def lot(self, n, rng, augmente=True):
        idx = rng.integers(0, len(self), n)
        if self.sur_cpu:
            c = self.ctx[idx].to(self.dev, non_blocking=True).long()
            r = self.rep[idx].to(self.dev, non_blocking=True).long()
        else:
            i = torch.from_numpy(idx).to(self.dev)
            c, r = self.ctx[i].long(), self.rep[i].long()
        if augmente:
            T = self.T
            q = rng.integers(0, 4, n)
            for bit, reps in ((1, 1), (2, 2)):
                s = torch.from_numpy((q & bit) != 0).to(self.dev)[:, None]
                for _ in range(reps):
                    X, Z, O = c[:, :, 2], c[:, :, 4], c[:, :, 5]
                    c[:, :, 2], c[:, :, 4], c[:, :, 5] = torch.where(s, T.TZ[Z], X), torch.where(s, T.TX[X], Z), torch.where(s, T.TO[O], O)
        return c, r


AUTOCAST = True


def perte(model, c, r, entrainement=False, ignorer_couleur=False):
    cfg, T = model.cfg, model.T
    aux = entrainement and cfg["aux_masque"]
    if entrainement and (cfg["bruit"] or aux):
        o = model.ordre
        slot = (r[:, o.index(2)] - T.S0)[:, None]
        k = torch.arange(c.shape[1], device=c.device)[None]
        tire = (torch.rand(c.shape[:2], device=c.device) < (0.2 if cfg["bruit"] else 0.15)) & (k != slot) & (c[:, :, 0] != 0)
        c = c.clone()
        vrai = c[:, :, 0].clone()
        if cfg["bruit"]:
            c[tire] = 0                                       # la voisine disparaît
        else:
            c[:, :, 0] = torch.where(tire, torch.full_like(vrai, T.inconnu), vrai)   # la pièce est cachée
    with torch.autocast(c.device.type, dtype=torch.bfloat16, enabled=AUTOCAST):
        lg = model(c, r, retour_ctx=aux)
    if ignorer_couleur:
        pertes = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), r.reshape(-1), reduction="none").view_as(r)
        k_coul = model.ordre.index(1)
        m = torch.ones(8, device=r.device, dtype=pertes.dtype)
        m[k_coul] = 0.0
        l = (pertes * m).sum() / (len(r) * 7.0)
    else:
        l = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), r.reshape(-1))
    if aux and tire.any():
        l = l + 0.5 * F.cross_entropy(model._hctx[tire], vrai[tire])
    return l, lg


@torch.no_grad()
def mesurer(model, data, n=4096, lot=256, ignorer_couleur=False):
    model.eval()
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(data))[:n]
    o = model.ordre
    tot, acc, piece, champ = 0.0, 0, 0, np.zeros(8)
    for k in range(0, len(idx), lot):
        sl = idx[k:k + lot]
        if getattr(data, "sur_cpu", False):
            c, r = data.ctx[sl].to(data.dev).long(), data.rep[sl].to(data.dev).long()
        else:
            i = torch.from_numpy(sl).to(data.dev)
            c, r = data.ctx[i].long(), data.rep[i].long()
        l, lg = perte(model, c, r, ignorer_couleur=ignorer_couleur)
        tot += l.item() * len(sl)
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
        for k in range(0, len(idx), 50):
            c, r = te.ctx[k:k + 50].long(), te.rep[k:k + 50].long()
            rangs += faisceau(model, c, r, imp).tolist()
        rg = np.array(rangs)
        rg[~te.dans] = 999                                     # porteuse hors des voisines : ratée
        res.update({f"{nom}_top{k}": round(float((rg < k).mean()), 4) for k in (1, 5, 10)})
    return res


def entrainer(variante: str, jeu: Path, sortie: Path, minutes: float, lot: int, lr: float, mesure_tous: int,
              nom: str | None = None, train_fichiers: list[Path] | None = None,
              val_fichiers: list[Path] | None = None, init: Path | None = None,
              graine: int | None = None, ignorer_couleur: bool = False, pas_test: bool = False,
              cpu_essai: bool = False):
    global AUTOCAST
    dev = torch.device("cpu") if cpu_essai else appareil()
    if cpu_essai:
        AUTOCAST = False
    cfg = dict(BASE, **VARIANTES[variante])
    if graine is not None:
        cfg["graine"] = graine
    minutes = cfg.pop("minutes", minutes)
    nom_run = nom or variante
    T = Tables(jeu, dev)
    o = ORDRES[cfg["ordre"]]
    tr = Donnees(jeu, "train", T, cfg["K"], o, dev, fichiers=train_fichiers)
    va = Donnees(jeu, "val", T, cfg["K"], o, dev, fichiers=val_fichiers)
    model = Modele(cfg, len(T.mots), T).to(dev)
    if init is not None:
        ck0 = torch.load(init, map_location=dev)
        model.load_state_dict(ck0["etat"], strict=True)
        print(f"{nom_run} : poids chargés depuis {init}", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    rng = np.random.default_rng(cfg["graine"])
    torch.manual_seed(cfg["graine"])
    out = sortie / nom_run
    out.mkdir(parents=True, exist_ok=True)
    print(f"{nom_run} ({variante}) : {dev} ; {n_par / 1e6:.1f} M ; {len(tr)} questions ; cfg {cfg}", flush=True)
    pas, s, t0, meilleur, derniere_m = (5 if cpu_essai else 10 ** 9), 0, time.time(), float("inf"), None
    with (out / "journal.jsonl").open("w") as journal:
        while s < pas:
            s += 1
            f = min(1.0, s / 500) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / pas))) if pas < 10 ** 9 else 1.0)
            for g in opt.param_groups:
                g["lr"] = lr * max(f, 0.02)
            l, _ = perte(model, *tr.lot(lot, rng), entrainement=True, ignorer_couleur=ignorer_couleur)
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if not cpu_essai and s == 200:                    # budget de temps → nombre de pas
                l.item()
                pas = max(s, int(200 / max(1e-6, time.time() - t0) * minutes * 60 * 0.93))
                print(f"{nom_run} : {pas} pas prévus", flush=True)
            if s % 100 == 0:
                print(f"pas {s}/{pas} perte {l.item():.3f} ; {(time.time() - t0) / 60:.1f} min", flush=True)
            if s % mesure_tous == 0 or s == pas:
                m = mesurer(model, va, ignorer_couleur=ignorer_couleur)
                m.update({"pas": s, "minutes": round((time.time() - t0) / 60, 1)})
                derniere_m = m
                journal.write(json.dumps(m) + "\n")
                journal.flush()
                print(json.dumps(m), flush=True)
                if m["perte"] < meilleur:
                    meilleur = m["perte"]
                    torch.save({"cfg": cfg, "etat": model.state_dict(), "mesure": m}, out / "modele.pt")
    torch.save({"cfg": cfg, "etat": model.state_dict(), "mesure": derniere_m}, out / "dernier.pt")
    ck = torch.load(out / "modele.pt", map_location=dev)
    model.load_state_dict(ck["etat"])
    test_res = {} if pas_test else evaluer_test(model, jeu, T, cfg, dev)
    res = {"variante": nom_run, "base": variante, "parametres_M": round(n_par / 1e6, 1), "pas": pas,
           "minutes": round((time.time() - t0) / 60, 1), "questions_train": len(tr),
           "init": str(init) if init else None, "val": ck["mesure"], "test": test_res}
    (out / "resultats.json").write_text(json.dumps(res, indent=1))
    print("RESULTAT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--variante", required=True, choices=list(VARIANTES))
    a.add_argument("--nom", help="nom du dossier de sortie (par défaut : --variante)")
    a.add_argument("--jeu", default="data/copilote/jeu2")
    a.add_argument("--train", help="fichier(s) .npy d'entraînement séparés par des virgules")
    a.add_argument("--val", help="fichier(s) .npy de validation séparés par des virgules (défaut : val.npy du jeu)")
    a.add_argument("--init", help="checkpoint modele.pt ou dernier.pt de pré-entraînement")
    a.add_argument("--graine", type=int)
    a.add_argument("--ignorer-couleur", action="store_true")
    a.add_argument("--pas-test", action="store_true")
    a.add_argument("--sortie", default="data/copilote/variantes")
    a.add_argument("--minutes", type=float, default=40)
    a.add_argument("--lot", type=int, default=256)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--mesure-tous", type=int, default=1000)
    a.add_argument("--cpu-essai", action="store_true")
    x = a.parse_args()
    tf = [Path(p) for p in x.train.split(",")] if x.train else None
    vf = [Path(p) for p in x.val.split(",")] if x.val else None
    entrainer(x.variante, Path(x.jeu), Path(x.sortie), x.minutes, x.lot, x.lr, x.mesure_tous,
              nom=x.nom, train_fichiers=tf, val_fichiers=vf, init=Path(x.init) if x.init else None,
              graine=x.graine, ignorer_couleur=x.ignorer_couleur, pas_test=x.pas_test,
              cpu_essai=x.cpu_essai)
