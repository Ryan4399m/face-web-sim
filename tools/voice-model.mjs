// Prepares public/models/voice-model.onnx for the "Speak from a voice" option, before `npm run build` (or run it by hand
// before `npm run dev`). Downloads WavLM base+ once (378 MB), checks its sha256 and shrinks it with tools/voice-model.py in
// a private Python environment under node_modules/.cache. Without Python or network it only warns: the rest of the site
// builds as usual and the option says that the model is missing. VOICE_MODEL=skip leaves it out on purpose.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const path = (p) => fileURLToPath(new URL(p, import.meta.url));
const out = path('../public/models/voice-model.onnx'), cache = path('../node_modules/.cache/voice-model/');
const URL_ = 'https://huggingface.co/Xenova/wavlm-base-plus/resolve/main/onnx/model.onnx';
const SHA256 = '07789ad4d9e01cba75fce7fd923e7a5e9a0aaf0f43df25ba6ee6d3d6d7adaa1c';
if (process.env.VOICE_MODEL === 'skip') console.log('voice model: skipped');
else if (existsSync(out)) console.log('voice model: ready in public/models/');
else {
  try {
    mkdirSync(cache, { recursive: true });
    const venv = `${cache}venv`, py = process.platform === 'win32' ? `${venv}/Scripts/python.exe` : `${venv}/bin/python`, src = `${cache}wavlm.onnx`;
    execFileSync(process.platform === 'win32' ? 'python' : 'python3', ['-m', 'venv', venv], { stdio: 'inherit' });
    execFileSync(py, ['-m', 'pip', 'install', '-q', '--disable-pip-version-check', 'onnx>=1.17,<2', 'onnxruntime>=1.20,<2'], { stdio: 'inherit' });
    const res = await fetch(URL_);
    if (!res.ok) throw new Error(`download failed: ${res.status}`);
    const buf = Buffer.from(await res.arrayBuffer());
    if (createHash('sha256').update(buf).digest('hex') !== SHA256) throw new Error('downloaded file has the wrong sha256');
    writeFileSync(src, buf);
    execFileSync(py, [path('./voice-model.py'), src, out], { stdio: 'inherit' });
    rmSync(src);
    console.log(`voice model: built, ${(statSync(out).size / 1e6).toFixed(0)} MB`);
  } catch (e) {
    console.warn(`voice model: NOT built (${e.message}). The site works, but "Speak from a voice" will not.`);
  }
}
