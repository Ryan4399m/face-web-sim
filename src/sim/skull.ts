// Skull, mandible and teeth geometry (display + head shape + jaw hinge).
//
// The asset public/anatomy/skull.bin is built by tools/build-skull.ts from
// BodyParts3D (DBCLS) meshes and is already registered to the MediaPipe
// canonical face (metres, y up, face toward +z). See public/anatomy/NOTICE.txt
// for its licence, which is separate from the MIT licence of the code.
//
// Format "SKL1" (little endian):
//   magic 'SKL1' | u32 jsonBytes | JSON (utf8, padded to 4)
//   then for every part in meta.parts: i16 x 3*nv quantised positions
//   (padded to 4), then indices (u16 if nv < 65536 else u32, padded to 4).
//   position = quant.min + (q + 32768) * quant.step

export type SkullBone = 'skull' | 'jaw';

export interface SkullPartMeta {
  name: string;
  /** rigid body the part moves with */
  bone: SkullBone;
  /** 'bone' or 'teeth' (render material) */
  kind: 'bone' | 'teeth';
  nv: number;
  nt: number;
}

export interface SkullMeta {
  format: 'SKL1';
  units: 'm';
  frame: string;
  quant: { min: [number, number, number]; step: number };
  parts: SkullPartMeta[];
  /** TMJ hinge point (m): midpoint of the two condyle heads */
  jawPivot: [number, number, number];
  condyles: [[number, number, number], [number, number, number]];
  registration: Record<string, unknown>;
  source: Record<string, unknown>;
}

export interface SkullPart extends SkullPartMeta {
  positions: Float32Array;
  indices: Uint32Array;
}

export interface SkullGeometry {
  meta: SkullMeta;
  parts: SkullPart[];
}

const pad4 = (n: number) => (n + 3) & ~3;

export function encodeSkull(meta: Omit<SkullMeta, 'quant' | 'parts' | 'format'>, parts: { name: string; bone: SkullBone; kind: 'bone' | 'teeth'; positions: Float32Array; indices: Uint32Array }[]): Uint8Array {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  let max = -Infinity;
  for (const p of parts) for (let i = 0; i < p.positions.length; i++) min[i % 3] = Math.min(min[i % 3], p.positions[i]);
  for (const p of parts) for (let i = 0; i < p.positions.length; i++) max = Math.max(max, p.positions[i] - min[i % 3]);
  const step = max / 65535;
  const full: SkullMeta = {
    format: 'SKL1',
    ...meta,
    quant: { min, step },
    parts: parts.map((p) => ({ name: p.name, bone: p.bone, kind: p.kind, nv: p.positions.length / 3, nt: p.indices.length / 3 })),
  };
  const json = new TextEncoder().encode(JSON.stringify(full));
  let size = 8 + pad4(json.length);
  for (const p of parts) size += pad4(p.positions.length * 2) + pad4(p.indices.length * (p.positions.length / 3 < 65536 ? 2 : 4));
  const out = new Uint8Array(size);
  const dv = new DataView(out.buffer);
  out.set(new TextEncoder().encode('SKL1'), 0);
  dv.setUint32(4, json.length, true);
  out.set(json, 8);
  let o = 8 + pad4(json.length);
  for (const p of parts) {
    for (let i = 0; i < p.positions.length; i++) {
      const q = Math.round((p.positions[i] - min[i % 3]) / step) - 32768;
      dv.setInt16(o + i * 2, Math.max(-32768, Math.min(32767, q)), true);
    }
    o += pad4(p.positions.length * 2);
    const wide = p.positions.length / 3 >= 65536;
    for (let i = 0; i < p.indices.length; i++) wide ? dv.setUint32(o + i * 4, p.indices[i], true) : dv.setUint16(o + i * 2, p.indices[i], true);
    o += pad4(p.indices.length * (wide ? 4 : 2));
  }
  return out;
}

export function decodeSkull(buf: ArrayBuffer | Uint8Array): SkullGeometry {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (new TextDecoder().decode(bytes.subarray(0, 4)) !== 'SKL1') throw new Error('not a SKL1 skull file');
  const jl = dv.getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + jl))) as SkullMeta;
  let o = 8 + pad4(jl);
  const { min, step } = meta.quant;
  const parts: SkullPart[] = meta.parts.map((pm) => {
    const positions = new Float32Array(pm.nv * 3);
    for (let i = 0; i < positions.length; i++) positions[i] = min[i % 3] + (dv.getInt16(o + i * 2, true) + 32768) * step;
    o += pad4(positions.length * 2);
    const wide = pm.nv >= 65536;
    const indices = new Uint32Array(pm.nt * 3);
    for (let i = 0; i < indices.length; i++) indices[i] = wide ? dv.getUint32(o + i * 4, true) : dv.getUint16(o + i * 2, true);
    o += pad4(indices.length * (wide ? 4 : 2));
    return { ...pm, positions, indices };
  });
  return { meta, parts };
}

/** All vertex positions of the parts on one bone (optionally of one kind), concatenated. */
export function bonePoints(g: SkullGeometry, bone: SkullBone, kind?: 'bone' | 'teeth'): Float32Array {
  const ps = g.parts.filter((p) => p.bone === bone && (!kind || p.kind === kind));
  const out = new Float32Array(ps.reduce((a, p) => a + p.positions.length, 0));
  let o = 0;
  for (const p of ps) { out.set(p.positions, o); o += p.positions.length; }
  return out;
}

/** Uniform grid for nearest-point queries on a point cloud. */
export class PointGrid {
  private cells = new Map<number, number[]>();
  constructor(readonly pts: ArrayLike<number>, readonly cell = 0.01) {
    for (let i = 0; i < pts.length / 3; i++) {
      const k = this.key(pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]);
      let c = this.cells.get(k);
      if (!c) this.cells.set(k, (c = []));
      c.push(i);
    }
  }
  private ijk(v: number) { return Math.floor(v / this.cell); }
  private key(x: number, y: number, z: number) { return ((this.ijk(x) + 512) * 1024 + (this.ijk(y) + 512)) * 1024 + (this.ijk(z) + 512); }
  /** distance to the nearest point (searches outward shell by shell up to maxR) */
  nearest(x: number, y: number, z: number, maxR = 0.2): { i: number; d: number } {
    const ci = this.ijk(x), cj = this.ijk(y), ck = this.ijk(z);
    let best = -1, bd = Infinity;
    const rmax = Math.ceil(maxR / this.cell);
    for (let r = 0; r <= rmax; r++) {
      for (let a = -r; a <= r; a++)
        for (let b = -r; b <= r; b++)
          for (let c = -r; c <= r; c++) {
            if (Math.max(Math.abs(a), Math.abs(b), Math.abs(c)) !== r) continue;
            const cell = this.cells.get(((ci + a + 512) * 1024 + (cj + b + 512)) * 1024 + (ck + c + 512));
            if (!cell) continue;
            for (const i of cell) {
              const d = Math.hypot(this.pts[i * 3] - x, this.pts[i * 3 + 1] - y, this.pts[i * 3 + 2] - z);
              if (d < bd) { bd = d; best = i; }
            }
          }
      if (best >= 0 && bd <= r * this.cell) break; // nothing in a further shell can be closer
    }
    return { i: best, d: bd };
  }
}

/** the app's teeth setback (m): clears the lips at the canines when the teeth are on (decision log 37) */
export const TEETH_SETBACK = 0.006;

/**
 * The skull with its teeth moved back by d (m, along -z in the head frame; decision log 37).
 * The registered teeth (decision log 17) sit where they push the lower lip forward at the
 * canines (log 36); moving them back clears the lips. Bone parts are unchanged.
 */
export function setBackTeeth(g: SkullGeometry, d: number): SkullGeometry {
  if (!d) return g;
  return { ...g, parts: g.parts.map((p) => {
    if (p.kind !== 'teeth') return p;
    const pos = p.positions.slice();
    for (let i = 2; i < pos.length; i += 3) pos[i] -= d;
    return { ...p, positions: pos };
  }) };
}
