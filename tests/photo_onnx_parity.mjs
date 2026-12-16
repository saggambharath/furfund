// Parity check: onnxruntime-web (the browser runtime) vs the outputs Kaggle's Python onnxruntime produced.
// Inputs: X.bin (uint8 crops), a.bin (appeal), f.bin (flags) from parity_ref.npz in stayless_photo_v2.zip. Not in the repo:
// they are PetFinder competition photos. Usage: node tests/photo_onnx_parity.mjs <folder with the .bin files>
import * as ort from 'onnxruntime-web';
const DIR = process.argv[2] || 'parity';
import fs from 'fs';
const rd = (p, T) => { const b = fs.readFileSync(p); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const X = rd('' + DIR + '/X.bin', Uint8Array), A = rd('' + DIR + '/a.bin', Float32Array), F = rd('' + DIR + '/f.bin', Float32Array);
ort.env.wasm.numThreads = 1;
const t0 = Date.now();
const s = await ort.InferenceSession.create(fs.readFileSync('models/stayless_photo_coach.onnx'), { executionProviders: ['wasm'] });
console.log('load ms', Date.now() - t0);
let ma = 0, mf = 0; const n = A.length, sz = 224 * 224 * 3;
for (let i = 0; i < n; i++) {
  const t = Date.now();
  const r = await s.run({ image: new ort.Tensor('uint8', X.slice(i * sz, (i + 1) * sz), [1, 224, 224, 3]) });
  if (i < 2) console.log('run ms', Date.now() - t, 'appeal', r.appeal.data[0], 'ref', A[i]);
  ma = Math.max(ma, Math.abs(r.appeal.data[0] - A[i]));
  for (let j = 0; j < 12; j++) mf = Math.max(mf, Math.abs(r.flags.data[j] - F[i * 12 + j]));
}
console.log('ort-web vs Kaggle python: max |appeal diff|', ma, 'max |flag diff|', mf);
