// The simulated face with either drive (decision log 51): 'springs' = landmark springs + activations, the app before;
// 'muscles' = activations and jaw only; 'jaw' = the muscles-only face with every muscle quiet. PUCKER=1: lips that pout (decision log 57).
import { readFileSync } from 'node:fs';
import { FaceSim, type FaceSimOptions, type Pose } from '../../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../../src/sim/faceMesh';
import { decodeSkull } from '../../src/sim/skull';
import { GENERIC_MUSCLES } from '../../src/sim/anatomy';
import { MUSCLE_ONLY, MUSCLE_ONLY_PUCKER, MuscleDrive, PUCKER_DRIVE } from '../../src/sim/muscleDrive';
import { PUCKER_MAP } from '../../src/sim/puckerMap.data';
import { setDrive, setPucker } from '../../src/sim/muscleTargets';

export type Mode = 'springs' | 'muscles' | 'jaw';
export function driveSim(mode: Mode, extra: Partial<FaceSimOptions> = {}, pucker = !!process.env.PUCKER) {
  setPucker(pucker);
  setDrive(mode === 'springs' ? 'springs' : 'muscles');
  const obj = readFileSync(new URL('../../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
  const skull = decodeSkull(readFileSync(new URL('../../public/anatomy/skull.bin', import.meta.url)));
  const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, teethSetback: 0.006, muscles: GENERIC_MUSCLES, ...(mode === 'springs' ? {} : pucker ? MUSCLE_ONLY_PUCKER : MUSCLE_ONLY), ...extra });
  sim.setTeeth(mode !== 'springs');
  const R = sim.mesh.rest, drive = mode === 'springs' ? undefined : pucker ? new MuscleDrive(sim, PUCKER_MAP, PUCKER_DRIVE) : new MuscleDrive(sim);
  return {
    sim, drive,
    sideOf: (id: number) => Math.sign(R[id * 3]) || 1,
    reset: () => { sim.reset(); drive?.reset(); },
    /** one frame towards a pose; returns the activations used */
    frame: (p: Pose) => {
      const q = mode === 'springs' ? p : mode === 'jaw' ? { jaw: p.jaw, landmarks: {} } : drive!.pose(p);
      sim.setPose(q); sim.step();
      if (mode === 'muscles') drive!.observe();
      return q.muscles ?? {};
    },
  };
}
