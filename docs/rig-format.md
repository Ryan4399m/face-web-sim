# Rig file format (v1)

A rig file replaces the generic anatomy with your own volumetric model, for
example the lab's Maya + Ziva rig. Load it with **Rig → Load rig (.json)**. The
file is read inside the browser tab and is never uploaded, so lab geometry is not
published by the website. **Download rig** saves the current rig in this format,
which is the easiest way to see a complete example.

Units: metres. Axes: +y up, +z out of the face. Arrays are flat.

| field | type | meaning |
|---|---|---|
| `format`, `version` | `"face-web-sim-rig"`, `1` | identifies the file |
| `nodes` | number[3n] | rest positions |
| `tets` | int[4m] | tetrahedra, positively oriented (checked on load) |
| `skinTris` | int[3k] | outward-facing skin surface, node ids; rendered and used for landmark spreading |
| `bone` | int[n] | per node: 0 free, 1 attached to skull, 2 attached to jaw |
| `tetIsSkin` | int[m] | per tet: 1 = skin material, 0 = tissue/muscle material |
| `muscles` | `{name, sigma}`[] | optional; `sigma` = max active stress in Pa |
| `tetMuscle` | int[m] | optional; muscle index per tet, -1 = passive |
| `fiberDir` | number[3m] | optional; unit fibre direction per tet in the rest pose |
| `jawPivot` | [x, y, z] | the jaw rotates about the +x axis through this point |
| `mouthCenter` | [x, y, z] | landmark targets on nodes below this height ride on the jaw |
| `controls` | `{id, name}`[] | draggable landmarks (node ids) |

Name muscles `<name> R` / `<name> L` for paired muscles so the "Symmetric" slider
option can pair them.

## Mapping from a Ziva scene (to be written and verified on the lab PC)

Not yet implemented, because it needs Maya + Ziva to test. The intended mapping is:

- each zTissue's tet mesh → `nodes` / `tets` (merged; shared surfaces welded),
  with the skin tissue's tets flagged in `tetIsSkin`;
- zAttachments to the skull and jaw bones → `bone` = 1 / 2 on the attached nodes;
- each zFiber → one `muscles` entry, its tets in `tetMuscle`, and its fibre field
  sampled per tet into `fiberDir`;
- the lab's landmark joints (nearest node) → `controls`, and the jaw joint's pivot
  → `jawPivot`;
- positions converted from Maya units (cm by default) to metres.
