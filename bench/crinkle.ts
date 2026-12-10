// Smoothness and teeth clipping of the face under the lab poses (decision log section 24).
// Run: npx tsx bench/crinkle.ts   (OUT=<name>; SPREAD=<m> landmark spread; NOFIT=1 uniform
// extrusion; NOCOLL=1 collisions off; MARGIN=<m> contact margin; RSMOOTH=<n> render smoothing pairs)
//
// For each of the 25 lab poses (fitted muscle targets, as the app plays them): 0.33 s
// minimum-jerk ramp from neutral + 0.67 s hold at 60 Hz, 6 L-BFGS iterations per frame, full
// head, BodyParts3D skull/teeth, collisions on, every generic muscle. Then:
//  - spike: |u_i - mean of u over i's surface neighbours| at each landmark node (muscle layer)
//    and at the skin vertex above it (mm). A point pull gives a tent: large spike.
//  - drawnAbs*: absolute dihedral angle of the drawn (smoothed render) skin, at rest and per pose (section 28)
//  - crease: change of the dihedral angle at every interior skin edge within 45 mm of the
//    mouth or eyes, vs rest (degrees; p99 and max). Crinkling = many sharp creases.
//  - clip: simulation nodes and smooth render vertices (skin, muscles) inside a tooth at the
//    pose that were not inside at rest (ray parity against the closed BodyParts3D teeth).
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { DEFAULT_CONTACT } from '../src/sim/contact';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES } from '../src/sim/visemes';
import { layerSurfaces, renderMeshes } from '../src/sim/layers';
import { deformEmbedded, smoothDisplacement } from '../src/sim/embed';
import { CONTROL_LANDMARKS } from '../src/sim/landmarks';

const RAMP = 20, HOLD = 40;
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const mesh = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const }, skull, fitToTeeth: process.env.NOFIT ? false : undefined };
const spreadOpt = { ...(process.env.SPREAD ? { landmarkSpread: +process.env.SPREAD } : {}), ...(process.env.NOCOLL ? { collision: false as const } : {}), ...(process.env.MARGIN ? { collision: { ...DEFAULT_CONTACT, margin: +process.env.MARGIN } } : {}), ...(process.env.BLEND ? { landmarkBlend: process.env.BLEND as 'blend' | 'gaussian' } : {}), ...(process.env.BEND ? { skinBending: +process.env.BEND } : {}) };
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh, muscles: GENERIC_MUSCLES, ...spreadOpt });
const S = sim.mesh.nSurf, R = sim.mesh.rest;
const sideOf = (id: number) => Math.sign(R[id * 3]) || 1;
const layers = layerSurfaces(sim.mesh, sim.model.fiber);
const RIT = process.env.RSMOOTH ? +process.env.RSMOOTH : undefined;
const render = RIT === undefined ? renderMeshes(sim.mesh, sim.model, layers) : renderMeshes(sim.mesh, sim.model, layers, { skinSub: 2, muscleSub: 1, skinSmooth: RIT, muscleSmooth: RIT });

// skin surface adjacency (vertex neighbours) from the skin triangles
const T = sim.mesh.skinTris, nbr: Set<number>[] = Array.from({ length: S }, () => new Set());
for (let t = 0; t < T.length; t += 3) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) if (a !== b) nbr[T[t + a]].add(T[t + b]);
// interior edges near the mouth/eyes: edge -> its two triangles
const ctr = [sim.mesh.mouthCenter, [R[159 * 3], R[159 * 3 + 1], R[159 * 3 + 2]], [R[386 * 3], R[386 * 3 + 1], R[386 * 3 + 2]]];
const near = (v: number) => ctr.some((c) => Math.hypot(R[v * 3] - c[0], R[v * 3 + 1] - c[1], R[v * 3 + 2] - c[2]) < 0.045);
const edgeTris = new Map<string, number[]>();
for (let t = 0; t < T.length / 3; t++) for (let a = 0; a < 3; a++) {
  const u = T[t * 3 + a], v = T[t * 3 + (a + 1) % 3], k = u < v ? `${u},${v}` : `${v},${u}`;
  (edgeTris.get(k) ?? edgeTris.set(k, []).get(k)!).push(t);
}
const edges = [...edgeTris.entries()].filter(([k, ts]) => ts.length === 2 && k.split(',').every((s) => near(+s))).map(([k, ts]) => [...k.split(',').map(Number), ...ts]);
const triN = (x: ArrayLike<number>, t: number) => {
  const a = T[t * 3] * 3, b = T[t * 3 + 1] * 3, c = T[t * 3 + 2] * 3;
  const ux = x[b] - x[a], uy = x[b + 1] - x[a + 1], uz = x[b + 2] - x[a + 2], vx = x[c] - x[a], vy = x[c + 1] - x[a + 1], vz = x[c + 2] - x[a + 2];
  const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l];
};
const dihedrals = (x: ArrayLike<number>) => edges.map(([, , t1, t2]) => { const a = triN(x, t1), b = triN(x, t2); return Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))) * 180 / Math.PI; });
const d0 = dihedrals(R);

// teeth (full BodyParts3D teeth, as used for contact), triangles in their bone frame
const teeth = skull.parts.filter((p) => p.kind === 'teeth');
const box = teeth.map((p) => { const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9]; for (let i = 0; i < p.positions.length; i++) { mn[i % 3] = Math.min(mn[i % 3], p.positions[i]); mx[i % 3] = Math.max(mx[i % 3], p.positions[i]); } return { mn, mx }; });
const [, py, pz] = sim.mesh.jawPivot;
const DIRS = [[0.9567, 0.2018, 0.2097], [-0.3112, 0.9221, 0.2299], [0.1739, -0.3301, 0.9278]];
function parity(P: Float32Array | Float64Array, I: ArrayLike<number>, ox: number, oy: number, oz: number, d: number[]): number {
  let hits = 0;
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
    const e1x = P[b] - P[a], e1y = P[b + 1] - P[a + 1], e1z = P[b + 2] - P[a + 2];
    const e2x = P[c] - P[a], e2y = P[c + 1] - P[a + 1], e2z = P[c + 2] - P[a + 2];
    const px = d[1] * e2z - d[2] * e2y, py2 = d[2] * e2x - d[0] * e2z, pz2 = d[0] * e2y - d[1] * e2x;
    const det = e1x * px + e1y * py2 + e1z * pz2;
    if (Math.abs(det) < 1e-20) continue;
    const sx = ox - P[a], sy = oy - P[a + 1], sz = oz - P[a + 2];
    const u = (sx * px + sy * py2 + sz * pz2) / det;
    if (u < 0 || u > 1) continue;
    const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
    const v = (d[0] * qx + d[1] * qy + d[2] * qz) / det;
    if (v < 0 || u + v > 1) continue;
    if ((e2x * qx + e2y * qy + e2z * qz) / det > 0) hits++;
  }
  return hits;
}
function insideTeeth(x: number, y: number, z: number, jaw: number): boolean {
  for (let q = 0; q < teeth.length; q++) {
    let X = x, Y = y, Z = z;
    if (teeth[q].bone === 'jaw' && jaw) { const c = Math.cos(-jaw), s = Math.sin(-jaw), yy = y - py, zz = z - pz; Y = py + c * yy - s * zz; Z = pz + s * yy + c * zz; }
    const b = box[q];
    if (X < b.mn[0] || X > b.mx[0] || Y < b.mn[1] || Y > b.mx[1] || Z < b.mn[2] || Z > b.mx[2]) continue;
    // ray parity, majority of three skewed directions (a ray along an axis grazes the
    // quantised vertices and edges and miscounts)
    let votes = 0;
    for (const D of DIRS) if (parity(teeth[q].positions, teeth[q].indices, X, Y, Z, D) % 2) votes++;
    const hits = votes >= 2 ? 1 : 0;
    if (hits % 2) return true;
  }
  return false;
}
const tissue: number[] = [];
for (let i = 0; i < sim.mesh.nNodes; i++) if (sim.mesh.bone[i] === 0 && Math.abs(R[i * 3]) < 0.045 && Math.abs(R[i * 3 + 1] - sim.mesh.mouthCenter[1]) < 0.045) tissue.push(i);
const renders = [render.skin, ...render.muscles];

// the same crease measure on the drawn (render) skin, which is what the viewer sees: the
// embedding alone (piecewise linear in the tets) and with displacement smoothing (app)
const RS = render.skin, RT = RS.tris, RX = RS.rest;
const rNear = (v: number) => ctr.some((c) => Math.hypot(RX[v * 3] - c[0], RX[v * 3 + 1] - c[1], RX[v * 3 + 2] - c[2]) < 0.045);
const rEdgeTris = new Map<string, number[]>();
for (let t = 0; t < RT.length / 3; t++) for (let a = 0; a < 3; a++) {
  const u = RT[t * 3 + a], v = RT[t * 3 + (a + 1) % 3], k = u < v ? `${u},${v}` : `${v},${u}`;
  (rEdgeTris.get(k) ?? rEdgeTris.set(k, []).get(k)!).push(t);
}
const rEdges = [...rEdgeTris.entries()].filter(([k, ts]) => ts.length === 2 && k.split(',').every((q) => rNear(+q))).map(([, ts]) => ts);
const rTriN = (x: ArrayLike<number>, t: number) => {
  const a = RT[t * 3] * 3, b = RT[t * 3 + 1] * 3, c = RT[t * 3 + 2] * 3;
  const ux = x[b] - x[a], uy = x[b + 1] - x[a + 1], uz = x[b + 2] - x[a + 2], vx = x[c] - x[a], vy = x[c + 1] - x[a + 1], vz = x[c + 2] - x[a + 2];
  const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l];
};
const rDihedrals = (x: ArrayLike<number>) => rEdges.map(([t1, t2]) => { const a = rTriN(x, t1), b = rTriN(x, t2); return Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))) * 180 / Math.PI; });
const rd0 = rDihedrals(RX);
const restInside = { nodes: new Set(tissue.filter((i) => insideTeeth(R[i * 3], R[i * 3 + 1], R[i * 3 + 2], 0))), render: renders.map((r) => { const s = new Set<number>(); for (let v = 0; v < r.rest.length / 3; v++) if (insideTeeth(r.rest[v * 3], r.rest[v * 3 + 1], r.rest[v * 3 + 2], 0)) s.add(v); return s; }) };

const lmIds = CONTROL_LANDMARKS.map((c) => c.id);
// lip lines (decision log 25): bend of each lip line between neighbouring points vs rest
// (second difference of position minus its rest value, mm); lumps at landmarks raise it
const LIP_LINES = { innerLow: [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308], outerLow: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291], innerUp: [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], outerUp: [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291] };
const lipRough = (x: ArrayLike<number>) => {
  let mx = 0, sum = 0, n = 0;
  for (const ring of Object.values(LIP_LINES))
    for (let i = 1; i < ring.length - 1; i++) {
      let d = 0;
      for (let c = 0; c < 3; c++) {
        const q = (a: number, A: ArrayLike<number>) => A[ring[a] * 3 + c];
        const dd = q(i - 1, x) - 2 * q(i, x) + q(i + 1, x) - (q(i - 1, R) - 2 * q(i, R) + q(i + 1, R));
        d += dd * dd;
      }
      d = Math.sqrt(d) * 1e3; mx = Math.max(mx, d); sum += d; n++;
    }
  return { lipRoughMax: mx, lipRoughMean: sum / n };
};
const pct = (a: number[], p: number) => { const b = a.slice().sort((x, y) => x - y); return b[Math.min(b.length - 1, Math.floor(p * (b.length - 1)))]; };
const rows: Record<string, number | string>[] = [];
for (const lp of LAB_POSES) {
  const pose0 = labPose(lp, DEFAULT_VISEMES, sideOf);
  // JAWONLY=1: the jaw alone (no landmark targets, no muscles), the floor for lip lumps
  const pose = process.env.JAWONLY ? { jaw: pose0.jaw, landmarks: {}, muscles: {} } : pose0;
  sim.reset(); sim.setPose(NEUTRAL); sim.step();
  for (let f = 1; f <= RAMP + HOLD; f++) { sim.setPose(lerpPose(NEUTRAL, pose, minJerk(Math.min(1, f / RAMP)))); sim.step(); }
  const x = sim.x;
  const spike = (layer: number) => lmIds.filter((id) => pose.landmarks[id]).map((id) => {
    const n = layer * S + id, u = [0, 1, 2].map((c) => x[n * 3 + c] - R[n * 3 + c]);
    const m = [0, 0, 0]; let k = 0;
    for (const j of nbr[id]) { const nj = layer * S + j; for (let c = 0; c < 3; c++) m[c] += x[nj * 3 + c] - R[nj * 3 + c]; k++; }
    return Math.hypot(u[0] - m[0] / k, u[1] - m[1] / k, u[2] - m[2] / k) * 1e3;
  });
  const sM = spike(sim.opts.landmarkLayer), sS = spike(0);
  const dd = dihedrals(x).map((d, i) => Math.abs(d - d0[i]));
  const clipNodes = tissue.filter((i) => !restInside.nodes.has(i) && insideTeeth(x[i * 3], x[i * 3 + 1], x[i * 3 + 2], pose.jaw)).length;
  const rOut = new Float32Array(RX.length);
  deformEmbedded(RS.emb, x, rOut);
  const rdPlain = rDihedrals(rOut).map((d, i) => Math.abs(d - rd0[i]));
  smoothDisplacement(RS.smooth, rOut);
  const rdAbs = rDihedrals(rOut);
  const rdSmooth = rdAbs.map((d, i) => Math.abs(d - rd0[i]));
  let clipRender = 0;
  renders.forEach((r, ri) => {
    const out = new Float32Array(r.rest.length);
    deformEmbedded(r.emb, x, out);
    if (r.smooth.iters > 0) smoothDisplacement(r.smooth, out);
    for (let v = 0; v < out.length / 3; v++) if (!restInside.render[ri].has(v) && insideTeeth(out[v * 3], out[v * 3 + 1], out[v * 3 + 2], pose.jaw)) clipRender++;
  });
  rows.push({ pose: lp.name, ...lipRough(x), spikeMuscleMax: Math.max(0, ...sM), spikeSkinMax: Math.max(0, ...sS), creaseP99: pct(dd, 0.99), creaseMax: Math.max(...dd), creasesOver20: dd.filter((d) => d > 20).length, renderCreaseP99: pct(rdPlain, 0.99), renderCreaseMax: Math.max(...rdPlain), renderCreasesOver10: rdPlain.filter((d) => d > 10).length, smoothCreaseP99: pct(rdSmooth, 0.99), smoothCreaseMax: Math.max(...rdSmooth), smoothCreasesOver10: rdSmooth.filter((d) => d > 10).length, drawnAbsP99: pct(rdAbs, 0.99), drawnAbsOver10: rdAbs.filter((d) => d > 10).length, clipNodes, clipRender });
  console.log(JSON.stringify(rows[rows.length - 1]));
}
const mean = (k: string) => rows.reduce((s, r) => s + (r[k] as number), 0) / rows.length;
const restByLayer = [0, 0, 0, 0]; for (const i of restInside.nodes) restByLayer[Math.floor(i / S)]++;
const summary = { spread: sim.opts.landmarkSpread, blend: sim.opts.landmarkBlend, skinBending: sim.opts.skinBending, meanLipRoughMax: mean('lipRoughMax'), meanLipRoughMean: mean('lipRoughMean'), fitToTeeth: mesh.fitToTeeth, restInsideNodes: restInside.nodes.size, restInsideByLayer: restByLayer, restInsideRender: restInside.render.reduce((s, r) => s + r.size, 0), meanSpikeMuscleMax: mean('spikeMuscleMax'), meanSpikeSkinMax: mean('spikeSkinMax'), meanCreaseP99: mean('creaseP99'), meanCreaseMax: mean('creaseMax'), totalCreasesOver20: rows.reduce((s, r) => s + (r.creasesOver20 as number), 0), renderSmoothIters: RS.smooth.iters, meanRenderCreaseP99: mean('renderCreaseP99'), meanRenderCreaseMax: mean('renderCreaseMax'), totalRenderCreasesOver10: rows.reduce((s, r) => s + (r.renderCreasesOver10 as number), 0), meanSmoothCreaseP99: mean('smoothCreaseP99'), meanSmoothCreaseMax: mean('smoothCreaseMax'), totalSmoothCreasesOver10: rows.reduce((s, r) => s + (r.smoothCreasesOver10 as number), 0), totalClipNodes: rows.reduce((s, r) => s + (r.clipNodes as number), 0), totalClipRender: rows.reduce((s, r) => s + (r.clipRender as number), 0),
  // absolute drawn smoothness (section 28): dihedral angle itself, not its change from rest
  restDrawnAbsP99: pct(rd0, 0.99), restDrawnAbsOver10: rd0.filter((d) => d > 10).length, meanDrawnAbsP99: mean('drawnAbsP99'), meanDrawnAbsOver10: mean('drawnAbsOver10') };
console.log(JSON.stringify(summary));
const name = process.env.OUT ?? 'crinkle';
writeFileSync(new URL(`./results/${name}.json`, import.meta.url), JSON.stringify({ date: new Date().toISOString(), summary, rows }, null, 1));
