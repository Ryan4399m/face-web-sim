// Structured tetrahedral box (Freudenthal / Kuhn 6-tet split per cube; conforming).
// Used by the analytic acceptance tests.

export function boxMesh(size: [number, number, number], cells: [number, number, number]): { rest: Float64Array; tets: Uint32Array; nodeIndex: (i: number, j: number, k: number) => number } {
  const [nx, ny, nz] = cells;
  const id = (i: number, j: number, k: number) => i + (nx + 1) * (j + (ny + 1) * k);
  const rest = new Float64Array((nx + 1) * (ny + 1) * (nz + 1) * 3);
  for (let k = 0; k <= nz; k++)
    for (let j = 0; j <= ny; j++)
      for (let i = 0; i <= nx; i++) {
        const p = id(i, j, k) * 3;
        rest[p] = (size[0] * i) / nx;
        rest[p + 1] = (size[1] * j) / ny;
        rest[p + 2] = (size[2] * k) / nz;
      }
  const tets: number[] = [];
  // the 6 monotone lattice paths from corner 000 to 111
  const paths = [
    [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0],
  ];
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++)
        for (const path of paths) {
          const c = [i, j, k];
          const verts = [id(c[0], c[1], c[2])];
          for (const ax of path) {
            c[ax]++;
            verts.push(id(c[0], c[1], c[2]));
          }
          // orient positively
          const P = (n: number) => [rest[n * 3], rest[n * 3 + 1], rest[n * 3 + 2]];
          const [a, b, cc, d] = verts.map(P);
          const e1 = b.map((v, q) => v - a[q]), e2 = cc.map((v, q) => v - a[q]), e3 = d.map((v, q) => v - a[q]);
          const det = e1[0] * (e2[1] * e3[2] - e2[2] * e3[1]) - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0]) + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]);
          if (det < 0) [verts[2], verts[3]] = [verts[3], verts[2]];
          tets.push(...verts);
        }
  return { rest, tets: Uint32Array.from(tets), nodeIndex: id };
}
