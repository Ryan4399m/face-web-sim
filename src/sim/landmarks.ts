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
  /** node the landmark drives (on a muscle); default: FaceSim.landmarkNode(id) */
  node?: number;
}

/**
 * Default draggable landmarks (subject's left/right as in MediaPipe docs). As in the
 * lab pipeline (john, Dec 9; "Beneath the Skin" Sec. 4.4 and App. Q) they are only on
 * the lip muscle (orbicularis oris), the muscle around the eyes (orbicularis oculi)
 * and the forehead (frontalis), and FaceSim attaches them to the muscle layer under
 * these skin ids (FaceSimOptions.landmarkLayer), not to the skin. Cheek and nostril
 * landmarks were removed: those regions move only through the tissue.
 */
export const CONTROL_LANDMARKS: NamedLandmark[] = [
  // orbicularis oris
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
  // orbicularis oculi (palpebral and orbital parts)
  { id: 159, name: 'upper eyelid R' },
  { id: 386, name: 'upper eyelid L' },
  { id: 145, name: 'lower eyelid R' },
  { id: 374, name: 'lower eyelid L' },
  { id: 230, name: 'below eye R' },
  { id: 450, name: 'below eye L' },
  { id: 226, name: 'outer eye corner R' },
  { id: 446, name: 'outer eye corner L' },
  // frontalis (with the corrugator under the inner brow)
  { id: 107, name: 'brow inner R' },
  { id: 336, name: 'brow inner L' },
  { id: 105, name: 'brow mid R' },
  { id: 334, name: 'brow mid L' },
  { id: 63, name: 'brow outer R' },
  { id: 293, name: 'brow outer L' },
  { id: 104, name: 'forehead R' },
  { id: 333, name: 'forehead L' },
];
