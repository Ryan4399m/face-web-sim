# Multiface subset for bench/real-faces.ts (decision log 31)

Real faces with measured 3-D motion: Multiface (Wuu et al. 2022, https://github.com/facebookresearch/multiface),
licence CC BY-NC 4.0. **Nothing from it is committed**; these scripts fetch a small subset to `/tmp/mf`.

The image archives are 3-7 GB per expression (all ~40 cameras), so `rtar.py` walks the remote tar
with HTTP range requests and downloads only the wanted members (one frame, two cameras).

```
python3 pickcam.py 7889059                       # metadata + the two most frontal cameras
python3 fetch.py 7889059 E008_Smile_Mouth_Closed 400015,400029   # peak frame mesh + 2 photos
python3 prep.py 7889059                          # -> /tmp/mf/set/7889059/multiface.json
MULTIFACE=/tmp/mf/set/6795937/multiface.json,/tmp/mf/set/7889059/multiface.json npx tsx bench/real-faces.ts
```

Peak frame = largest mean vertex motion from the first frame of the expression (middle frame for the
neutral). Tracked meshes (`.bin`) are head-local mm; `transform.txt` maps them to the camera rig frame.
Subjects used: 6795937 (cameras 400030, 400016), 7889059 (400015, 400029), 2183941 (400029, 400015).
