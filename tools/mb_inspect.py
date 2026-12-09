#!/usr/bin/env python3
"""Inventory a Maya binary scene (.mb) that contains a Ziva VFX rig, without Maya.

Usage:  python3 -I tools/mb_inspect.py scene.mb [--json out.json]

Prints node counts by type, the meshes (vertex counts, bounding boxes in scene
units), and the Ziva setup: tissues, bones, tet sizes, fibres, attachments.
It writes NO geometry, so its output can be shared without publishing the rig.

Format notes (reverse engineered, Maya 2023 files, "FOR8" = 64-bit IFF):
  chunk  = tag(4) + flags(4) + size(8, big-endian) + payload
  group  = FOR8 / LIS8 / CAT8 / PROP chunk whose payload starts with a 4-byte
           form type (node type such as XFRM, DMSH, or a plugin type id) followed by
           child chunks. Data chunks are padded to 8 bytes relative to the start of
           their parent's children; groups are not padded.
  CREA   = node creation record: 1 flag byte, node name, parent name.
  DMSH/MESH 'o'   : 'o\\0' + flag(1) + float count(4) + float32 xyz ..., then
                    edges/faces in an encoding not decoded here.
  zGeo/MESH 'iNMh': input mesh copy kept by Ziva, same layout with a 6-byte prefix.
  zTet 'tetSz'    : tet size (double, scene units).
"""
import json
import struct
import sys
from collections import Counter, defaultdict

GROUPS = {b'FOR8', b'LIS8', b'CAT8', b'PROP'}
ZIVA_IDS = {  # plugin type ids seen in Ziva VFX 2.x files, identified by node names
    b'\x00\x12;\x90': 'zSolverTransform/shape', b'\x00\x12;\x92': 'zSolver', b'\x00\x12;\x94': 'zGeo',
    b'\x00\x12;\x96': 'zTet', b'\x00\x12;\x97': 'zAttachment', b'\x00\x12;\x99': 'zEmbedder',
    b'\x00\x12;\x9a': 'zMaterial', b'\x00\x12;\x9b': 'zBone', b'\x00\x12;\x9c': 'zFiber', b'\x00\x12;\x9e': 'zTissue',
}


def walk(buf, start, end, cb, parent=None):
    off = start
    while off + 16 <= end:
        tag = buf[off:off + 4]
        size = struct.unpack('>Q', buf[off + 8:off + 16])[0]
        body = off + 16
        if tag in GROUPS:
            ftype = buf[body:body + 4]
            cb(tag, ftype, body + 4, body + size, parent)
            walk(buf, body + 4, body + size, cb, ftype)
        else:
            cb(tag, None, body, body + size, parent)
        off = body + size
        if tag not in GROUPS:
            off = start + ((off - start + 7) & ~7)


def floats(raw, count_at):
    nf = struct.unpack('>I', raw[count_at:count_at + 4])[0]
    data = raw[count_at + 4:count_at + 4 + 4 * nf]
    if len(data) < 4 * nf or nf % 3:
        return None
    v = struct.unpack('>%df' % nf, data)
    return [v[i:i + 3] for i in range(0, nf, 3)]


def bbox(pts):
    lo = [min(p[k] for p in pts) for k in range(3)]
    hi = [max(p[k] for p in pts) for k in range(3)]
    return [round(hi[k] - lo[k], 2) for k in range(3)]


def inspect(path):
    buf = open(path, 'rb').read()
    if buf[:4] != b'FOR8' or buf[16:20] != b'Maya':
        raise SystemExit('not a 64-bit Maya binary file')
    cur = {'name': None, 'type': None}
    types = Counter()
    names = defaultdict(list)
    meshes, zgeo, tetsz = [], [], []
    head = {}

    def cb(tag, ftype, s, e, parent):
        if ftype is not None:
            cur['name'] = None
            cur['type'] = ZIVA_IDS.get(ftype, ftype.decode('latin1'))
            return
        raw = buf[s:e]
        if parent == b'HEAD' and tag in (b'VERS', b'LUNI', b'CHNG'):
            head[tag.decode()] = raw.split(b'\0')[0].decode('latin1')
        if tag == b'CREA':
            cur['name'] = raw[1:].split(b'\0')[0].decode('latin1')
            types[cur['type']] += 1
            names[cur['type']].append(cur['name'])
        elif tag == b'MESH' and parent == b'DMSH' and len(raw) > 64:
            pts = floats(raw, 3)
            if pts:
                meshes.append({'shape': cur['name'], 'vertices': len(pts), 'bbox': bbox(pts)})
        elif tag == b'MESH' and cur['type'] == 'zGeo' and raw.startswith(b'iNMh'):
            pts = floats(raw, 6)
            if pts:
                zgeo.append({'zGeo': cur['name'], 'vertices': len(pts), 'bbox': bbox(pts)})
        elif tag == b'DBLE' and cur['type'] == 'zTet' and raw.startswith(b'tetSz\0'):
            tetsz.append({'zTet': cur['name'], 'tetSize': round(struct.unpack('>d', raw[7:15])[0], 3)})

    walk(buf, 20, len(buf), cb)
    ziva = {k: types.get(k, 0) for k in ZIVA_IDS.values()}
    return {'file': path, 'header': head, 'nodeTypes': dict(types.most_common()), 'ziva': ziva,
            'joints': types.get('JOIN', 0), 'meshes': meshes, 'zGeoInputs': zgeo, 'tetSizes': tetsz,
            'muscleShapes': sorted({m['shape'] for m in meshes})}


if __name__ == '__main__':
    r = inspect(sys.argv[1])
    if '--json' in sys.argv:
        json.dump(r, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
    print('header', r['header'])
    print('ziva nodes', r['ziva'], 'joints', r['joints'])
    for m in r['meshes']:
        print('mesh %-50s V=%6d bbox=%s' % (m['shape'], m['vertices'], m['bbox']))
    for g, t in zip(r['zGeoInputs'], r['tetSizes']):
        ratio = t['tetSize'] / max(g['bbox'])
        print('%-7s V=%6d bbox=%-22s %s tetSize=%7.2f  tetSize/maxExtent=%.2f' % (g['zGeo'], g['vertices'], g['bbox'], t['zTet'], t['tetSize'], ratio))
