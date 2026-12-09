// Build public/anatomy/skull.bin from BodyParts3D: skull bones, mandible, teeth.
// Run: npx tsx tools/build-skull.ts   (downloads ~22 MB of STL into scratch/bp3d, gitignored)
//
// Steps: download + verify SHA-256 -> weld STL triangle soup -> axes (x, z, -y), mm -> m
// -> register to the MediaPipe canonical face (similarity ICP of the skull's outer surface
// against the face skin moved inward by typical soft-tissue depths) -> find the condyles
// (jaw hinge) -> simplify (meshoptimizer) -> quantise -> write.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { MeshoptSimplifier } from 'meshoptimizer';
import { buildFaceMesh, DEFAULT_FACE_OPTIONS } from '../src/sim/faceMesh';
import { encodeSkull, type SkullBone } from '../src/sim/skull';

const MIRROR = 'https://raw.githubusercontent.com/Kevin-Mattheus-Moerman/BodyParts3D/main/assets/BodyParts3D_data/stl';
// SHA-256 of the files as retrieved on 2026-12-09 (BodyParts3D 3.0 / 20110915 converted to STL by K. Moerman)
const SHA: Record<string, string> = {
  52734: '0791c2e2dde886005d3d5997b75a05353d3ae20d908fc74ab820a58520d26f46',
  52735: '22467369bae988b5afc2699c631f3ae0d2db2ef65a624ccb5c6a259d767415b5',
  52736: '76e95b3525d5e94964f5ed5308e8234f78945b9c2ffdc6065e5d3a6e2dc08777',
  52738: 'c4d134473a62f43ab18efa415f394ff6c01a07ca14664a640a4ba787eaa6cadc',
  52739: 'c42357deb26fb0468d7a2f4b471e7e7d8e7363cc5abe7e6d90e982c3d1ae449f',
  52740: '732b19d2f1784564cdcbe3dd892eebbc1d0274a62491fecb3779186371faaf93',
  52748: 'e0321ce797a06e8e14fea22261084262cf28099172224e22f44a60d66c42a888',
  52788: 'b2bb58e09216066e45af9d74894b8974cbe84bc3a0fa4db5b614670272d5c428',
  52789: 'fbff8a906a4a96ff287b842c5a14ebbee2d96c2df6d554608861b011836a1346',
  52892: 'a7af6f93c52cd816c3b5f134811ebe1cba5766e0ab170747cff37c089cbcc001',
  52893: 'a47bff85f4f2fbde1ed67cdb79688414616f9ca05187425bc2ffa1b841295feb',
  53645: '19849965bec68b62f2d6c08968ab1d421cddd433f65e7d7e60fedaa4b5cf3466',
  53646: '9c3dc16643b4d11476b055f6785775a725d6e1cdf7497e26d4c634fda446e010',
  53647: 'a2c4e73f0346df903e9fcc4c7522c2ce9a82fd65f2f8f2993867812306577303',
  53648: '576a778c98145cbe676ca7c97f599430f8f52ed367ba4907d7ab1ebb720bb5ca',
  53649: 'a83de38623317730c5f6c47be8c98b1fd7780b23317d09ca35e1f4f0735dd02e',
  53650: '875a8fafabc5df5c11d9cdc6c99ac37326c7f77c5ab5987e8d5b3d00e0d8b907',
  53655: '318b033125aa504ed5583e61c4a6808a7fd998835d2dceef9df17c327726582b',
  53656: '1ac7ac814f39eb834d2f175002825085c6b04ecc94751ec247ab7c0161cabe37',
  54737: '7797ac8cb5c391b89091f704b810ee72d0a2e6f2bc31e088d9d9732c12606acf',
  54738: 'b5433ce863c424e22f113062e23812b81afbbdacac33b5afa73ecab03b6ebeff',
  55680: '95b2c9a73f4acca66ce3804950e69f5d676d035cd481ff6ac25abfaea324a258',
  55681: 'f9b97d30e28e0530ceae510686614fcf518f5442b42816fd48a29af1a1f28ec5',
  55682: 'a865442be1fbdfd16b4174002c8efc590afb0af0ee4a709da4bd7554ae382eb0',
  55683: 'b1bd6e5252cfbb4c5fb2b2bdb4cc019fad4453efc78042cb247364798a7759b5',
  55686: 'a448f3fd190a34efa6e5f77ac67267acc97e9ea1166f2d6b1d769a568cda5d4f',
  55687: '1b056063581a365190b2eaf1991509902fcaef62c3f106b4a4168f0957833cde',
  55688: 'e46433442c66c783d6d4cbf6b585dc10a6c3ab3abec72624cc2d38f5214360d2',
  55689: '6e93a9b2699f7bdf5e16a009ad47cad9906c367d47cd345988f10910689e4e80',
  55690: '002a49aca9eeb242424fcb904063a78ea49023cf79f638cbc01ddc960113489f',
  55691: '1f9bd6cb02d622790b812f676eb7510efbe66fdabf5fd11e3394fef8d030028c',
  55692: '1da52cc756f3bc2c014322baa6ae0e56dd417d296c20691468852bf7825f465a',
  55693: 'bcb674a84db3d6ea6199d076e19324acf06d6bbbb7e54d61d11cd14b65a86b99',
  55694: '663d2a09fec95607aec307c5c3def9eab2367f5f320fd8837de70260d7ba2007',
  55695: 'cd45a0e020941d34148c4a42e3acdd1ed4d0be0bb8f12f90ce534d45690cd5d7',
  55697: '1cacc611a0216a07f6dcb3dd777b3ec33c7ed7977329735390d310e9d85988ab',
  55698: '3944de47e0b1ad5cd83e581b04baae16ad60d4c73eccccbe77eda0f93f9aeab2',
  55699: 'b4fd03826d7204d9786141792c4b29521a66d5c18768c037a57d5cb89bd392b1',
  55700: 'ad82e6cde92bed7e6a425f5e733a21ad445ec9c3aff038ef91cf091cd1612ad1',
  55703: '54edfccad23111696fdef7439f412f9f1afde598fc79ec849c620e8d25c49675',
  55704: 'a6b2eba1ecfc739634ea19e82210d584ddc8634ac1fe0fb02380f37a5e907d8c',
  55705: 'a6692865e4fc253886dd802a6d2b42875025e413341a800a5c89627ee2759863',
  55706: 'd19d10f6b9ac68e04e49dca66f46f4e1fd536cd69fd26dfed04816929bf46c08',
  55798: 'ed6746c668157d2fa9074ed3a00068a3a1018fc683aab5dc189557ebccfc81f7',
  55799: '4e419b98ebbca1d0f77317f4b9ae2d987bd98608f09dbaebec1ebcf9d40470e2',
  57140: 'e4c60decce8ca5a3a9e335853ce215267ca72c232f8475ce4d763ea49be91a8d',
  57141: '282dfaa6527effdc3207752db77770fe83289f5bca05a6fc2d53f725e652f8a0',
  57142: 'cec1f659f43089d3b89e17c435364b5441e68e13fbea84203063873bbfe71fc6',
  57143: 'a1e7443d8e9179938ee942ddc619b2587c7b8e77199430112bf726a62b84464a',
  9710: '8504c22ef2017bf56768f1127d607ccb0947dab8b2893e546d0ececc76d28d9b',
};
const NAMES: Record<string, string> = {
  52734: 'frontal bone', 52735: 'occipital bone', 52736: 'sphenoid bone', 52738: 'right temporal bone', 52739: 'left temporal bone',
  52788: 'right parietal bone', 52789: 'left parietal bone', 52892: 'right zygomatic bone', 52893: 'left zygomatic bone',
  53645: 'right lacrimal bone', 53646: 'left lacrimal bone', 53647: 'right nasal bone', 53648: 'left nasal bone',
  53649: 'right maxilla', 53650: 'left maxilla', 53655: 'right palatine bone', 53656: 'left palatine bone', 52748: 'mandible',
};
const CRANIUM = [52734, 52735, 52736, 52738, 52739, 52788, 52789, 52892, 52893, 53645, 53646, 53647, 53648, 53649, 53650, 53655, 53656];
// teeth (FMA ids of the 28 permanent teeth, no third molars in the source)
const UPPER = [55680, 55681, 55682, 55683, 55688, 55689, 55690, 55691, 55697, 55698, 55699, 55700, 55798, 55799];
const LOWER = [55686, 55687, 55692, 55693, 55694, 55695, 55703, 55704, 55705, 55706, 57140, 57141, 57142, 57143];
const MANDIBLE = 52748;

const dir = new URL('../scratch/bp3d/', import.meta.url);
mkdirSync(dir, { recursive: true });
function load(id: number): Buffer {
  const f = new URL(`FMA${id}.stl`, dir);
  if (!existsSync(f)) execFileSync('curl', ['-sSfL', '-o', f.pathname, `${MIRROR}/FMA${id}.stl`]);
  const b = readFileSync(f);
  const h = createHash('sha256').update(b).digest('hex');
  if (h !== SHA[id]) throw new Error(`FMA${id}.stl: SHA-256 ${h} does not match the pinned ${SHA[id]}`);
  return b;
}

interface Mesh { p: Float64Array; t: Uint32Array }
/** binary STL -> welded mesh in the face frame (x, z, -y), metres */
function readStl(b: Buffer): Mesh {
  const n = b.readUInt32LE(80);
  const map = new Map<string, number>();
  const p: number[] = [], t: number[] = [];
  for (let f = 0; f < n; f++) {
    const o = 84 + f * 50 + 12;
    const tri: number[] = [];
    for (let v = 0; v < 3; v++) {
      const x = b.readFloatLE(o + v * 12), y = b.readFloatLE(o + v * 12 + 4), z = b.readFloatLE(o + v * 12 + 8);
      const k = `${x},${y},${z}`;
      let id = map.get(k);
      if (id === undefined) { id = p.length / 3; map.set(k, id); p.push(x * 1e-3, z * 1e-3, -y * 1e-3); }
      tri.push(id);
    }
    if (tri[0] !== tri[1] && tri[1] !== tri[2] && tri[0] !== tri[2]) t.push(...tri);
  }
  return { p: Float64Array.from(p), t: Uint32Array.from(t) };
}
function merge(ms: Mesh[]): Mesh {
  const nv = ms.reduce((a, m) => a + m.p.length, 0), nt = ms.reduce((a, m) => a + m.t.length, 0);
  const p = new Float64Array(nv), t = new Uint32Array(nt);
  let ov = 0, ot = 0;
  for (const m of ms) {
    p.set(m.p, ov);
    for (let i = 0; i < m.t.length; i++) t[ot + i] = m.t[i] + ov / 3;
    ov += m.p.length; ot += m.t.length;
  }
  return { p, t };
}
function vertexNormals(m: Mesh): Float64Array {
  const N = new Float64Array(m.p.length);
  for (let f = 0; f < m.t.length; f += 3) {
    const [a, b, c] = [m.t[f] * 3, m.t[f + 1] * 3, m.t[f + 2] * 3];
    const ux = m.p[b] - m.p[a], uy = m.p[b + 1] - m.p[a + 1], uz = m.p[b + 2] - m.p[a + 2];
    const vx = m.p[c] - m.p[a], vy = m.p[c + 1] - m.p[a + 1], vz = m.p[c + 2] - m.p[a + 2];
    const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    for (const v of [a, b, c]) for (let k = 0; k < 3; k++) N[v + k] += n[k];
  }
  for (let v = 0; v < N.length; v += 3) { const l = Math.hypot(N[v], N[v + 1], N[v + 2]) || 1; N[v] /= l; N[v + 1] /= l; N[v + 2] /= l; }
  return N;
}

const cranium = merge(CRANIUM.map((id) => readStl(load(id))));
const mandible = readStl(load(MANDIBLE));
const upper = UPPER.map((id) => readStl(load(id)));
const lower = LOWER.map((id) => readStl(load(id)));
console.log(`cranium ${cranium.p.length / 3} v / ${cranium.t.length / 3} t, mandible ${mandible.p.length / 3} v, teeth ${upper.length}+${lower.length}`);

// ---------------------------------------------------------------- registration
// Face skin points over thin, bone-backed soft tissue, moved inward along the
// skin normal by an approximate mean adult soft-tissue depth. Depths are rounded
// values of the size reported in craniofacial soft-tissue depth tables (e.g. the
// pooled adult T-table, Stephan et al., Int J Legal Med 2024); they are
// approximations, not values copied from one table.
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const face = buildFaceMesh(obj, DEFAULT_FACE_OPTIONS);
const S = face.nSurf, L = face.layers, R = face.rest;
const at = (i: number) => [R[i * 3], R[i * 3 + 1], R[i * 3 + 2]];
const nasion = at(168), menton = at(152);
interface Pt { q: number[]; n: number[]; w: number; region: string }
const pts: Pt[] = [];
for (let v = 0; v < 468; v++) {
  const [x, y, z] = at(v);
  const n = [0, 1, 2].map((k) => R[v * 3 + k] - R[(L * S + v) * 3 + k]);
  const ln = Math.hypot(n[0], n[1], n[2]);
  const nn = n.map((c) => c / ln);
  let depth = 0, region = '';
  if (y > nasion[1] + 0.012 && Math.abs(x) < 0.05) { depth = 0.005; region = 'forehead'; }
  else if (Math.hypot(x, y - nasion[1]) < 0.008) { depth = 0.0065; region = 'nasion/glabella'; }
  else if (Math.abs(x) < 0.006 && y < nasion[1] - 0.008 && y > nasion[1] - 0.02) { depth = 0.0035; region = 'nasal dorsum (bony part)'; }
  else if (y < menton[1] + 0.022 && Math.abs(x) < 0.022) { depth = nn[1] < -0.6 ? 0.0075 : 0.011; region = 'chin'; }
  else if (Math.abs(x) > 0.062 && y > nasion[1] - 0.035 && y < nasion[1] - 0.005) { depth = 0.008; region = 'zygomatic arch'; }
  if (!depth) continue;
  pts.push({ q: [x - depth * nn[0], y - depth * nn[1], z - depth * nn[2]], n: nn, w: 1, region });
}
const regions = [...new Set(pts.map((p) => p.region))];
// balance the regions so the large forehead does not dominate
for (const r of regions) { const k = pts.filter((p) => p.region === r).length; for (const p of pts) if (p.region === r) p.w = 1 / k; }

const outer = merge([cranium, mandible]);
const ON = vertexNormals(outer);
type T = { s: number; Rm: number[][]; t: number[] };
const apply = (T: T, p: ArrayLike<number>, o: number) => [0, 1, 2].map((r) => T.s * (T.Rm[r][0] * p[o] + T.Rm[r][1] * p[o + 1] + T.Rm[r][2] * p[o + 2]) + T.t[r]);
const rot = (T: T, n: ArrayLike<number>, o: number) => [0, 1, 2].map((r) => T.Rm[r][0] * n[o] + T.Rm[r][1] * n[o + 1] + T.Rm[r][2] * n[o + 2]);

/** weighted Umeyama similarity: argmin sum w |s R a + t - b|^2 */
function umeyama(A: number[][], B: number[][], W: number[]): T {
  const sw = W.reduce((a, b) => a + b, 0);
  const ma = [0, 1, 2].map((k) => A.reduce((s, a, i) => s + W[i] * a[k], 0) / sw);
  const mb = [0, 1, 2].map((k) => B.reduce((s, b, i) => s + W[i] * b[k], 0) / sw);
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let va = 0;
  A.forEach((a, i) => {
    const da = a.map((c, k) => c - ma[k]), db = B[i].map((c, k) => c - mb[k]);
    va += W[i] * (da[0] ** 2 + da[1] ** 2 + da[2] ** 2);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) C[r][c] += W[i] * db[r] * da[c];
  });
  // polar decomposition of C via quaternion method (Horn): maximise tr(R^T C)
  const [[a, b, c], [d, e, f], [g, h, k]] = C;
  const Nq = [
    [a + e + k, h - f, c - g, d - b],
    [h - f, a - e - k, b + d, c + g],
    [c - g, b + d, -a + e - k, f + h],
    [d - b, c + g, f + h, -a - e + k],
  ];
  let q = [1, 0, 0, 0];
  const shift = 4 * Math.abs(a) + 4 * Math.abs(e) + 4 * Math.abs(k) + 1e-12 + Math.abs(b) + Math.abs(c) + Math.abs(d) + Math.abs(f) + Math.abs(g) + Math.abs(h);
  for (let it = 0; it < 200; it++) {
    const nq = Nq.map((row, r) => row.reduce((s, x, j) => s + x * q[j], 0) + shift * q[r]);
    const l = Math.hypot(...nq);
    q = nq.map((x) => x / l);
  }
  const [w, x, y, z] = q;
  const Rm = [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
  let tr = 0;
  for (let r = 0; r < 3; r++) for (let cc = 0; cc < 3; cc++) tr += Rm[r][cc] * C[r][cc];
  const s = tr / va;
  const t = [0, 1, 2].map((r) => mb[r] - s * (Rm[r][0] * ma[0] + Rm[r][1] * ma[1] + Rm[r][2] * ma[2]));
  return { s, Rm, t };
}

// initial guess: bony nasion (top of the nasal bones) onto the face nasion moved 6.5 mm in, scale from N-Me
const nb = merge([readStl(load(53647)), readStl(load(53648))]);
let top = 0;
for (let v = 0; v < nb.p.length / 3; v++) if (nb.p[v * 3 + 1] > nb.p[top * 3 + 1]) top = v;
let low = 0;
for (let v = 0; v < mandible.p.length / 3; v++) if (mandible.p[v * 3 + 1] < mandible.p[low * 3 + 1]) low = v;
const bonyNMe = nb.p[top * 3 + 1] - mandible.p[low * 3 + 1];
const softNMe = nasion[1] - menton[1] - 0.0065 - 0.0075;
let Tf: T = { s: softNMe / bonyNMe, Rm: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0] };
{
  const a = apply(Tf, nb.p, top * 3);
  const target = pts.find((p) => p.region === 'nasion/glabella')!.q;
  Tf.t = [0, 1, 2].map((k) => target[k] - a[k]);
  Tf.t[0] = 0;
}
// ICP: closest outward-facing skull vertex for each target point
let rms = 0;
const residual: Record<string, number[]> = {};
for (let it = 0; it < 40; it++) {
  const A: number[][] = [], B: number[][] = [], W: number[] = [];
  rms = 0;
  for (const r of regions) residual[r] = [];
  for (const p of pts) {
    let best = -1, bd = Infinity;
    for (let v = 0; v < outer.p.length / 3; v++) {
      const n = rot(Tf, ON, v * 3);
      if (n[0] * p.n[0] + n[1] * p.n[1] + n[2] * p.n[2] < 0.3) continue;
      const x = apply(Tf, outer.p, v * 3);
      const d = (x[0] - p.q[0]) ** 2 + (x[1] - p.q[1]) ** 2 + (x[2] - p.q[2]) ** 2;
      if (d < bd) { bd = d; best = v; }
    }
    A.push([outer.p[best * 3], outer.p[best * 3 + 1], outer.p[best * 3 + 2]]);
    B.push(p.q);
    W.push(p.w);
    rms += p.w * bd;
    residual[p.region].push(Math.sqrt(bd));
  }
  rms = Math.sqrt(rms / regions.length);
  const next = umeyama(A, B, W);
  const dt = Math.hypot(...next.t.map((c, k) => c - Tf.t[k])) + Math.abs(next.s - Tf.s);
  Tf = next;
  if (dt < 1e-7) break;
}
const regionRes = Object.fromEntries(regions.map((r) => {
  const a = residual[r];
  return [r, { points: a.length, meanMm: +(1e3 * a.reduce((s, x) => s + x, 0) / a.length).toFixed(2), maxMm: +(1e3 * Math.max(...a)).toFixed(2) }];
}));
console.log('registration scale', Tf.s.toFixed(4), 'weighted rms', (rms * 1e3).toFixed(2), 'mm', regionRes);

// ---------------------------------------------------------------- vault size
// One similarity cannot match both: the BodyParts3D face is short (bony N-Me
// 106 mm) for its braincase, so scaling it to the MediaPipe face (scale ~1.15)
// makes the braincase ~10 % larger than an average adult. Behind the condyles
// the vault is therefore scaled (smoothly blended, the face is untouched) to an
// average adult male maximum cranial length (glabella-opisthocranion) and
// breadth (euryon-euryon). GOL 190 mm / XCB 145 mm are rounded population means (assumption).
const GOL = 0.19, XCB = 0.145;
// blends: identity in front, full vault scale behind. Length is blended behind the
// condyles; breadth from the face rim at the temples (z -0.02) backwards.
const ramp = (z: number, z0: number, z1: number) => { const u = Math.min(1, Math.max(0, (z0 - z) / (z0 - z1))); return u * u * (3 - 2 * u); };
const Z0 = -0.045;
const vault = { fx: 1, fz: 1, golMm: 0, xcbMm: 0, golAfterMm: 0, xcbAfterMm: 0 };
const warpWith = (p: number[], fx: number, fz: number) => {
  const wz = ramp(p[2], Z0, -0.105), wx = ramp(p[2], -0.02, -0.06);
  return [p[0] * (1 + (fx - 1) * wx), p[1], p[2] < Z0 ? Z0 + (p[2] - Z0) * (1 + (fz - 1) * wz) : p[2]];
};
{
  const cp: number[][] = [];
  for (let v = 0; v < cranium.p.length / 3; v++) cp.push(apply(Tf, cranium.p, v * 3));
  const measure = (fx: number, fz: number) => {
    let gz = -Infinity, back = Infinity, xmax = 0;
    for (const q of cp) {
      const [x, y, z] = warpWith(q, fx, fz);
      if (Math.abs(x) < 0.005 && y > nasion[1] && y < nasion[1] + 0.03) gz = Math.max(gz, z); // glabella
      if (Math.abs(x) < 0.005) back = Math.min(back, z); // opisthocranion
      if (y > nasion[1] - 0.01) xmax = Math.max(xmax, Math.abs(x)); // euryon (above the zygomatic arches)
    }
    return { gol: gz - back, xcb: 2 * xmax };
  };
  const m0 = measure(1, 1);
  vault.golMm = m0.gol * 1e3; vault.xcbMm = m0.xcb * 1e3;
  const bisect = (f: (k: number) => number, target: number) => { let lo = 0.6, hi = 1; for (let i = 0; i < 30; i++) { const mid = (lo + hi) / 2; if (f(mid) > target) hi = mid; else lo = mid; } return (lo + hi) / 2; };
  vault.fz = m0.gol > GOL ? bisect((k) => measure(1, k).gol, GOL) : 1;
  vault.fx = m0.xcb > XCB ? bisect((k) => measure(k, vault.fz).xcb, XCB) : 1;
  const m1 = measure(vault.fx, vault.fz);
  vault.golAfterMm = m1.gol * 1e3; vault.xcbAfterMm = m1.xcb * 1e3;
  console.log('vault GOL', vault.golMm.toFixed(1), '->', vault.golAfterMm.toFixed(1), 'mm, XCB', vault.xcbMm.toFixed(1), '->', vault.xcbAfterMm.toFixed(1), 'mm; factors', vault.fz.toFixed(3), vault.fx.toFixed(3));
}
const warp = (p: number[]) => warpWith(p, vault.fx, vault.fz);
// ---------------------------------------------------------------- local fit (RBF warp)
// A similarity leaves the lower face wrong: the BodyParts3D upper face is long
// and its lower face short compared with the MediaPipe face, so the incisors end
// up ~1 cm low and in the lower lip. A smooth radial-basis warp (biharmonic
// kernel |r| + affine, with smoothing) moves the skull so that
//  - each fitted face point's matched bone point lands on its target (skin - depth),
//  - the upper incisor labial face sits 12.5 mm behind the upper lip surface and its
//    edge 2.5 mm below the upper lip line (assumed rest position, closed lips),
//  - the lower incisors keep their bite on the upper ones (same displacement),
//  - the condyles (jaw hinge) and the vault behind z = -0.06 m stay put.
const base = (m: Mesh, v: number) => warp(apply(Tf, m.p, v * 3));
const ctrlSrc: number[][] = [], ctrlDst: number[][] = [];
{
  const ob: number[][] = [];
  for (let v = 0; v < outer.p.length / 3; v++) ob.push(base(outer, v));
  for (const p of pts) {
    let best = -1, bd = Infinity;
    for (let v = 0; v < ob.length; v++) {
      const n = rot(Tf, ON, v * 3);
      if (n[0] * p.n[0] + n[1] * p.n[1] + n[2] * p.n[2] < 0.3) continue;
      const d = (ob[v][0] - p.q[0]) ** 2 + (ob[v][1] - p.q[1]) ** 2 + (ob[v][2] - p.q[2]) ** 2;
      if (d < bd) { bd = d; best = v; }
    }
    ctrlSrc.push(ob[best]); ctrlDst.push(p.q);
  }
  // incisors: most anterior points within 6 mm of the midline
  const front = (ms: Mesh[]) => {
    let b = [0, 0, -1];
    for (const m of ms) for (let v = 0; v < m.p.length / 3; v++) { const x = base(m, v); if (Math.abs(x[0]) < 0.006 && x[2] > b[2]) b = x; }
    return b;
  };
  const ui = front(upper), li = front(lower);
  const lip0 = at(0), lip13 = at(13);
  const uiT = [ui[0], lip13[1] - 0.0025, lip0[2] - 0.0125];
  const disp = uiT.map((c, k) => c - ui[k]);
  ctrlSrc.push(ui, li); ctrlDst.push(uiT, li.map((c, k) => c + disp[k]));
  console.log('incisor move (mm)', disp.map((c) => (c * 1e3).toFixed(1)));
  // condyles + vault anchors stay
  const mb: number[][] = [];
  for (let v = 0; v < mandible.p.length / 3; v++) mb.push(base(mandible, v));
  let zmn = Infinity; for (const x of mb) zmn = Math.min(zmn, x[2]);
  for (const side of [-1, 1]) {
    let top = mb[0], yt = -Infinity;
    for (const x of mb) if (Math.sign(x[0]) === side && x[2] < zmn + 0.02 && x[1] > yt) { yt = x[1]; top = x; }
    ctrlSrc.push(top); ctrlDst.push(top);
  }
  for (let k = 0; k < 24; k++) {
    // ring of anchors on the vault behind z = -0.06
    const th = (2 * Math.PI * k) / 24;
    const dir = [Math.cos(th) * 0.8, Math.sin(th) * 0.8, -0.6];
    let best = ob[0], bd = -Infinity;
    for (const x of ob) {
      if (x[2] > -0.06) continue;
      const r = Math.hypot(x[0], x[1] - 0.05, x[2] + 0.03);
      const c = (x[0] * dir[0] + (x[1] - 0.05) * dir[1] + (x[2] + 0.03) * dir[2]) / r;
      if (c > 0.97 && r > bd) { bd = r; best = x; }
    }
    if (bd > 0) { ctrlSrc.push(best); ctrlDst.push(best); }
  }
}
// solve [K + lam I, P; P^T, 0] [w; a] = [d; 0] per coordinate (displacements)
const nC = ctrlSrc.length, LAM = 2e-4;
function solveDense(A: number[][], b: number[]): number[] {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s2 = M[r][n]; for (let k = r + 1; k < n; k++) s2 -= M[r][k] * x[k]; x[r] = s2 / M[r][r]; }
  return x;
}
const A: number[][] = [];
for (let i = 0; i < nC + 4; i++) A.push(new Array(nC + 4).fill(0));
for (let i = 0; i < nC; i++) {
  for (let j = 0; j < nC; j++) A[i][j] = Math.hypot(ctrlSrc[i][0] - ctrlSrc[j][0], ctrlSrc[i][1] - ctrlSrc[j][1], ctrlSrc[i][2] - ctrlSrc[j][2]);
  A[i][i] += LAM;
  const P = [1, ...ctrlSrc[i]];
  for (let k = 0; k < 4; k++) { A[i][nC + k] = P[k]; A[nC + k][i] = P[k]; }
}
const coef = [0, 1, 2].map((k) => solveDense(A, [...ctrlSrc.map((s2, i) => ctrlDst[i][k] - s2[k]), 0, 0, 0, 0]));
const rbf = (p: number[]) => {
  const out = [...p];
  for (let k = 0; k < 3; k++) {
    const c = coef[k];
    let d = c[nC] + c[nC + 1] * p[0] + c[nC + 2] * p[1] + c[nC + 3] * p[2];
    for (let i = 0; i < nC; i++) d += c[i] * Math.hypot(p[0] - ctrlSrc[i][0], p[1] - ctrlSrc[i][1], p[2] - ctrlSrc[i][2]);
    out[k] += d;
  }
  return out;
};
let warpRes = 0, warpMax = 0;
for (let i = 0; i < nC; i++) { const e = Math.hypot(...rbf(ctrlSrc[i]).map((c, k) => c - ctrlDst[i][k])); warpRes += e * e; warpMax = Math.max(warpMax, e); }
const rbfStats = { controls: nC, smoothing: LAM, rmsMm: +(Math.sqrt(warpRes / nC) * 1e3).toFixed(2), maxMm: +(warpMax * 1e3).toFixed(2) };
console.log('rbf warp', rbfStats);

const xf = (m: Mesh): Float32Array => {
  const out = new Float32Array(m.p.length);
  for (let v = 0; v < m.p.length / 3; v++) out.set(rbf(base(m, v)), v * 3);
  return out;
};

// ---------------------------------------------------------------- condyles (TMJ)
// The two highest mandible points behind the coronoid notch are the condyle heads;
// take the mean of each side's points within 4 mm of its top.
const mp = xf(mandible);
let zmin = Infinity, zmax = -Infinity;
for (let v = 0; v < mp.length / 3; v++) { zmin = Math.min(zmin, mp[v * 3 + 2]); zmax = Math.max(zmax, mp[v * 3 + 2]); }
const condyle = (side: number): [number, number, number] => {
  const back = (v: number) => mp[v * 3 + 2] < zmin + 0.3 * (zmax - zmin) && Math.sign(mp[v * 3]) === side;
  let ytop = -Infinity;
  for (let v = 0; v < mp.length / 3; v++) if (back(v)) ytop = Math.max(ytop, mp[v * 3 + 1]);
  const s = [0, 0, 0];
  let n = 0;
  for (let v = 0; v < mp.length / 3; v++) if (back(v) && mp[v * 3 + 1] > ytop - 0.004) { for (let k = 0; k < 3; k++) s[k] += mp[v * 3 + k]; n++; }
  return s.map((c) => c / n) as [number, number, number];
};
const cR = condyle(-1), cL = condyle(1);
const jawPivot: [number, number, number] = [0, (cR[1] + cL[1]) / 2, (cR[2] + cL[2]) / 2];
console.log('condyles', cR.map((c) => c.toFixed(4)), cL.map((c) => c.toFixed(4)), 'old assumed pivot', face.jawPivot.map((c) => c.toFixed(4)));

// ---------------------------------------------------------------- simplify
await MeshoptSimplifier.ready;
function simplify(m: Mesh, ratio: number, err: number): { positions: Float32Array; indices: Uint32Array } {
  const pos = xf(m);
  const target = Math.max(3, Math.floor((m.t.length / 3) * ratio)) * 3;
  const [idx] = MeshoptSimplifier.simplify(m.t, pos, 3, target, err, ['Prune']);
  // compact
  const remap = new Int32Array(pos.length / 3).fill(-1);
  const out: number[] = [];
  const ind = new Uint32Array(idx.length);
  for (let i = 0; i < idx.length; i++) {
    const v = idx[i];
    if (remap[v] < 0) { remap[v] = out.length / 3; out.push(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]); }
    ind[i] = remap[v];
  }
  return { positions: Float32Array.from(out), indices: ind };
}
const parts: { name: string; bone: SkullBone; kind: 'bone' | 'teeth'; positions: Float32Array; indices: Uint32Array }[] = [
  { name: 'cranium', bone: 'skull', kind: 'bone', ...simplify(cranium, 0.12, 0.002) },
  { name: 'mandible', bone: 'jaw', kind: 'bone', ...simplify(mandible, 0.25, 0.002) },
  { name: 'upper teeth', bone: 'skull', kind: 'teeth', ...simplify(merge(upper), 0.06, 0.004) },
  { name: 'lower teeth', bone: 'jaw', kind: 'teeth', ...simplify(merge(lower), 0.06, 0.004) },
];
for (const p of parts) console.log(p.name, p.positions.length / 3, 'v', p.indices.length / 3, 't');

const bin = encodeSkull(
  {
    units: 'm',
    frame: 'MediaPipe canonical face model (x right of viewer = subject left, y up, z toward viewer), metres',
    jawPivot,
    condyles: [cR, cL],
    registration: {
      method: 'similarity ICP (Umeyama/Horn), skull outer surface vs face skin moved inward by approximate soft-tissue depths',
      scale: +Tf.s.toFixed(5),
      rotation: Tf.Rm.map((r) => r.map((c) => +c.toFixed(5))),
      translation: Tf.t.map((c) => +c.toFixed(5)),
      weightedRmsMm: +(rms * 1e3).toFixed(2),
      regions: regionRes,
      localWarp: { method: 'biharmonic RBF + affine on face fit points, incisor position (12.5 mm behind upper lip, edge 2.5 mm below lip line), condyle and vault anchors', ...rbfStats },
      vault: { method: 'smooth scale of the braincase behind the condyles to GOL 190 mm / XCB 145 mm (assumed adult male means)', before: { golMm: +vault.golMm.toFixed(1), xcbMm: +vault.xcbMm.toFixed(1) }, after: { golMm: +vault.golAfterMm.toFixed(1), xcbMm: +vault.xcbAfterMm.toFixed(1) }, fz: +vault.fz.toFixed(4), fx: +vault.fx.toFixed(4) },
    },
    source: {
      dataset: 'BodyParts3D 3.0 (20110915), (c) The Database Center for Life Science (DBCLS)',
      license: 'CC BY-SA 2.1 Japan (see public/anatomy/NOTICE.txt)',
      mirror: MIRROR,
      fma: { cranium: CRANIUM.map((id) => `FMA${id} ${NAMES[id]}`), mandible: `FMA${MANDIBLE}`, upperTeeth: UPPER.map((i) => `FMA${i}`), lowerTeeth: LOWER.map((i) => `FMA${i}`) },
      changes: 'welded, axes converted (x, z, -y), mm to m, registered (similarity), simplified with meshoptimizer, quantised to 16 bit',
    },
  },
  parts,
);
mkdirSync(new URL('../public/anatomy/', import.meta.url), { recursive: true });
writeFileSync(new URL('../public/anatomy/skull.bin', import.meta.url), bin);
console.log('wrote public/anatomy/skull.bin', bin.length, 'bytes');
