/* Aperçu : transforme une photo en briques vues de côté, entièrement dans le navigateur.
   C'est une illustration, pas le modèle 3D : le vrai moteur est dans moteur/brickforge. */
import { SUJETS, type Sujet } from './sujets';

const PALETTE = [
  [255, 255, 255], [238, 234, 224], [214, 208, 194], [163, 162, 158], [108, 110, 108], [60, 62, 64], [24, 24, 26],
  [222, 198, 156], [196, 160, 112], [160, 118, 72], [150, 88, 48], [112, 66, 38], [78, 46, 30], [50, 30, 24],
  [214, 126, 52], [238, 178, 72], [250, 214, 120], [178, 62, 34], [120, 30, 30], [232, 160, 150], [246, 206, 194],
  [196, 221, 240], [120, 168, 206], [52, 96, 150], [30, 44, 80], [170, 196, 140], [104, 142, 84], [52, 84, 56], [122, 128, 90], [130, 100, 130],
];
const COL = 36, LIG = 64, LARG = 24, HAUT = 16;
const LUMIERE_MIN = 38, COTE_MIN = 300;

function couleurProche(r: number, g: number, b: number) {
  let choix = 0, min = Infinity;
  PALETTE.forEach(([pr, pg, pb], i) => {
    const m = (r + pr) / 2, dr = r - pr, dg = g - pg, db = b - pb;
    const d = (2 + m / 256) * dr * dr + 4 * dg * dg + (2 + (255 - m) / 256) * db * db;
    if (d < min) { min = d; choix = i; }
  });
  return choix;
}

/** Dessine l'image en briques. Renvoie null si elle est trop sombre. */
function empiler(img: HTMLImageElement): HTMLCanvasElement | null {
  const l = img.naturalWidth, h = img.naturalHeight;
  const cl = Math.min(l, h * 5 / 6), ch = cl * 6 / 5;
  const petit = document.createElement('canvas');
  petit.width = COL; petit.height = LIG;
  const c = petit.getContext('2d', { willReadFrequently: true })!;
  c.fillStyle = '#fff'; c.fillRect(0, 0, COL, LIG);
  c.imageSmoothingQuality = 'high';
  c.drawImage(img, (l - cl) / 2, (h - ch) / 2, cl, ch, 0, 0, COL, LIG);
  const px = c.getImageData(0, 0, COL, LIG).data;
  let lum = 0;
  for (let i = 0; i < px.length; i += 4) lum += .3 * px[i] + .59 * px[i + 1] + .11 * px[i + 2];
  if (lum / (COL * LIG) < LUMIERE_MIN) return null;

  const canvas = document.createElement('canvas');
  canvas.width = COL * LARG; canvas.height = LIG * HAUT;
  const t = canvas.getContext('2d')!;
  for (let y = 0; y < LIG; y++) {
    const rang: number[] = [];
    for (let x = 0; x < COL; x++) { const i = (y * COL + x) * 4; rang.push(couleurProche(px[i], px[i + 1], px[i + 2])); }
    for (let x = 0; x < COL;) {
      // Joints décalés d'un rang à l'autre, briques de 4 tenons au plus
      const max = x === 0 ? 1 + (y * 3) % 4 : 4;
      let n = 1;
      while (n < max && x + n < COL && rang[x + n] === rang[x]) n++;
      const X = x * LARG, Y = y * HAUT, w = n * LARG;
      t.fillStyle = `rgb(${PALETTE[rang[x]]})`; t.fillRect(X, Y, w, HAUT);
      t.fillStyle = 'rgba(255,255,255,.16)'; t.fillRect(X, Y, w, 2);
      t.fillStyle = 'rgba(30,10,25,.26)'; t.fillRect(X, Y + HAUT - 2, w, 2); t.fillRect(X + w - 2, Y, 2, HAUT);
      x += n;
    }
  }
  return canvas;
}

export type Apercu = { ok: true; image: string } | { ok: false; titre: string; texte: string };

/** Vérifie la photo et renvoie son aperçu en briques, ou un message d'erreur à afficher. */
export async function creerApercu(blob: Blob, sujet: Sujet, exemple = false): Promise<Apercu> {
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.src = url;
    try { await img.decode(); } catch {
      return { ok: false, titre: 'On n’arrive pas à ouvrir cette image', texte: 'Essaie avec une photo au format JPG ou PNG.' };
    }
    if (!exemple && Math.min(img.naturalWidth, img.naturalHeight) < COTE_MIN) {
      return { ok: false, titre: 'Cette photo est trop petite', texte: 'Essaie avec l’image d’origine, pas une capture ou une miniature.' };
    }
    const canvas = empiler(img);
    if (!canvas) {
      const s = SUJETS[sujet];
      return { ok: false, titre: `On distingue mal ${s.visible} sur cette photo`, texte: `Essaie avec une image plus claire, ${s.entier}.` };
    }
    return { ok: true, image: canvas.toDataURL('image/png') };
  } finally {
    URL.revokeObjectURL(url);
  }
}
