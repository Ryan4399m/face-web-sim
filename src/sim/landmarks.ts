// MediaPipe Face Mesh topology indices (canonical_face_model.obj, Apache-2.0).
// These are the same indices facemotion reads from the MediaPipe Face Landmarker,
// so simulated landmarks can be compared 1:1 with video measurements.
// Index lists follow mediapipe/python/solutions/face_mesh_connections.py.

export const INNER_LIP_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308];
export const INNER_LIP_LOWER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308];
export const EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
export const EYE_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];

export interface NamedLandmark {
  id: number;
  name: string;
}

/** Default draggable landmarks (subject's left/right as in MediaPipe docs). */
export const CONTROL_LANDMARKS: NamedLandmark[] = [
  { id: 61, name: 'mouth corner R' },
  { id: 291, name: 'mouth corner L' },
  { id: 0, name: 'upper lip (outer)' },
  { id: 13, name: 'upper lip (inner)' },
  { id: 14, name: 'lower lip (inner)' },
  { id: 17, name: 'lower lip (outer)' },
  { id: 40, name: 'upper lip R' },
  { id: 270, name: 'upper lip L' },
  { id: 91, name: 'lower lip R' },
  { id: 321, name: 'lower lip L' },
  { id: 105, name: 'brow mid R' },
  { id: 334, name: 'brow mid L' },
  { id: 107, name: 'brow inner R' },
  { id: 336, name: 'brow inner L' },
  { id: 70, name: 'brow outer R' },
  { id: 300, name: 'brow outer L' },
  { id: 205, name: 'cheek R' },
  { id: 425, name: 'cheek L' },
  { id: 48, name: 'nostril R' },
  { id: 278, name: 'nostril L' },
];
