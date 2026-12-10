import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { classify, frameFeatures, validateWeights } from '../dist/location-model.mjs';

const asset = name => readFile(new URL('../dist/' + name, import.meta.url));
for (const page of ['location.html', 'index.html']) {
  const html = (await asset(page)).toString('utf8');
  assert.ok(html.includes(`http-equiv="Content-Security-Policy" content="connect-src 'self' blob:"`));
}
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const bytes = await asset('location-weights.json');
assert.equal(sha256(bytes), 'f0e8d3d6ec5a98df3f650bf07de48837c62e0505dcef001be61474f45269a66b');
assert.equal(sha256(await asset('vision/holistic_landmarker.task')),
  'e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8');
const weights = validateWeights(JSON.parse(bytes));
assert.throws(() => validateWeights({ ...weights, scale: [] }));
const pose = Array.from({ length: 33 }, () => ({x: 0.5, y: 0.5, visibility: 1}));
pose[11].x = 0.25;
pose[12].x = 0.75;
const right = Array.from({ length: 21 }, () => ({x: 0.75, y: 0.5}));
const frame = frameFeatures({ poseLandmarks: [pose], rightHandLandmarks: [right] }, 1280, 720);
assert.deepEqual(Array.from(frame.slice(0, 4)), [-0.5, 0, 0.5, 0]);
assert.deepEqual(Array.from(frame.slice(102)), [0, 1]);
assert.equal(frame[54], 0.5);
assert.equal(classify(Array(7).fill(frame), weights).reason, 'insufficient_landmarks');
const missing = frameFeatures({}, 1280, 720);
assert.equal(classify(Array(50).fill(missing), weights).label, 'other');
assert.throws(() => classify([[0]], weights));
console.log('PASS: location model and tracker hashes, handedness, normalization and input rejection.');
