// Skin colour from a photo (decision log 31).
//
// 1. Skin samples: discs around cheek and forehead landmarks (radius 6 % of the
//    outer-eye-corner distance), away from lips, brows, nostrils and eyes. Pixels are
//    converted to linear RGB; only the middle of the luminance distribution (30th-70th
//    percentile) is kept, which drops shadows, stubble, pores and specular highlights.
// 2. White balance and exposure reference: the whites of the eyes. Sclera pixels are
//    inside the eyelid contour, outside the iris circle (MediaPipe iris points, x 1.2),
//    brightest quarter of their luminance (lid and lash shadow removed). A camera's colour cast and
//    exposure scale skin and sclera alike, so skin / sclera is (nearly) independent of
//    both. ASSUMPTIONS (flagged): the sclera is grey with linear reflectance
//    SCLERA_ALBEDO; it is partly shaded by lids in real photos, so the result is
//    clamped to a plausible skin range; white balance is applied at WB_STRENGTH (the
//    sclera is slightly yellow-red, so a full correction would over-cool the skin).
// Without visible eyes (closed, too small) the raw skin colour is used.

export interface SkinTone {
  /** linear RGB albedo estimate (what a material colour wants) */
  albedo: [number, number, number];
  /** raw linear skin colour in the photo, and the sclera colour, for the record */
  skin: [number, number, number];
  sclera?: [number, number, number];
  pixels: number;
  note: string;
}

export const SCLERA_ALBEDO = 0.7;
export const WB_STRENGTH = 0.7;
const SKIN_IDS = [50, 280, 205, 425, 123, 352, 151, 108, 337];
const EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];

const lin = (c: number) => { const v = c / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
const luma = (p: number[]) => 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];

function inPoly(x: number, y: number, P: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
    const [xi, yi] = P[i], [xj, yj] = P[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function meanBand(px: number[][], lo: number, hi: number): [number, number, number] | undefined {
  if (px.length < 20) return undefined;
  px.sort((a, b) => luma(a) - luma(b));
  const s = px.slice(Math.floor(px.length * lo), Math.max(Math.floor(px.length * lo) + 1, Math.floor(px.length * hi)));
  const m: [number, number, number] = [0, 0, 0];
  for (const p of s) for (let c = 0; c < 3; c++) m[c] += p[c] / s.length;
  return m;
}

export function skinTone(img: { width: number; height: number; data: Uint8ClampedArray }, lms: { x: number; y: number }[]): SkinTone {
  const W = img.width, H = img.height;
  const P = (i: number): [number, number] => [lms[i].x * W, lms[i].y * H];
  const get = (x: number, y: number) => { const o = (Math.round(y) * W + Math.round(x)) * 4; return [lin(img.data[o]), lin(img.data[o + 1]), lin(img.data[o + 2])]; };
  const [ax, ay] = P(33), [bx, by] = P(263);
  const r = 0.06 * Math.hypot(bx - ax, by - ay);
  const skinPx: number[][] = [];
  for (const id of SKIN_IDS) {
    const [cx, cy] = P(id);
    for (let y = Math.max(0, cy - r); y < Math.min(H - 1, cy + r); y++)
      for (let x = Math.max(0, cx - r); x < Math.min(W - 1, cx + r); x++)
        if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) skinPx.push(get(x, y));
  }
  const skin = meanBand(skinPx, 0.3, 0.7) ?? [0.5, 0.35, 0.28];
  // sclera
  let sclera: [number, number, number] | undefined;
  if (lms.length >= 478) {
    const scl: number[][] = [];
    for (const [poly, ic, ring] of [[EYE_R, 468, [469, 470, 471, 472]], [EYE_L, 473, [474, 475, 476, 477]]] as [number[], number, number[]][]) {
      const Q = poly.map(P);
      const [icx, icy] = P(ic);
      const ir = 1.2 * ring.reduce((s, i) => s + Math.hypot(P(i)[0] - icx, P(i)[1] - icy), 0) / ring.length;
      const xs = Q.map((q) => q[0]), ys = Q.map((q) => q[1]);
      for (let y = Math.floor(Math.min(...ys)); y <= Math.ceil(Math.max(...ys)); y++)
        for (let x = Math.floor(Math.min(...xs)); x <= Math.ceil(Math.max(...xs)); x++)
          if (x >= 0 && y >= 0 && x < W && y < H && inPoly(x, y, Q) && Math.hypot(x - icx, y - icy) > ir) scl.push(get(x, y));
    }
    sclera = meanBand(scl, 0.75, 0.98); // brightest part: the lit sclera, not lid/lash shadow
  }
  let albedo: [number, number, number], note: string;
  if (sclera && luma(sclera) >= luma(skin)) { // lit sclera is brighter than any skin; darker = shaded or hidden
    const sl = luma(sclera);
    // white balance: scale channels toward a grey sclera, at WB_STRENGTH
    const wb = sclera.map((c) => (sl / Math.max(c, 1e-4)) ** WB_STRENGTH);
    const k = SCLERA_ALBEDO / sl;
    albedo = skin.map((c, i) => c * wb[i] * k) as [number, number, number];
    note = `skin colour from ${skinPx.length} cheek/forehead pixels, white-balanced and exposure-matched on the whites of the eyes`;
  } else {
    albedo = [...skin];
    note = `skin colour from ${skinPx.length} cheek/forehead pixels (whites of the eyes too dark or hidden: no white balance or exposure correction)`;
  }
  // plausible skin albedo range (linear luminance about 0.04 to 0.6): clamp brightness, keep the hue
  const L = luma(albedo), Lc = Math.min(0.6, Math.max(0.04, L));
  if (L > 0) albedo = albedo.map((c) => Math.min(1, (c * Lc) / L)) as [number, number, number];
  if (Lc !== L) note += ` (brightness clamped from ${L.toFixed(2)})`;
  return { albedo, skin, sclera, pixels: skinPx.length, note };
}
