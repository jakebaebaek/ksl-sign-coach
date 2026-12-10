// Synthetic classifier contract checks, not real sign-language accuracy measurements.
import assert from 'node:assert/strict';
import { mock } from 'node:test';
import { classify, DISPLAY_MIN_SCORE, loadDigitClassifier, selectPracticeHand } from '../dist/vision/digits.mjs';
import { HandLandmarker } from '../dist/vision/vision_bundle.mjs';

const labels = Array.from({ length: 10 }, (_, i) => String(i + 1));
const points = Array.from({ length: 21 }, (_, i) => ({
  x: 0.2 + i * 0.02, y: 0.3 + (i % 5) * 0.03, z: i * 0.001,
}));
const model = {
  labels, weights: labels.map(() => Array(210).fill(0)),
  bias: Array(10).fill(0), threshold: null,
};
assert.equal(DISPLAY_MIN_SCORE, 0.6);
for (let i = 0; i < labels.length; i++) {
  model.bias.fill(0);
  model.bias[i] = 10;
  assert.equal(classify(points, 1080, 1920, model), labels[i]);
}
model.bias.fill(0);
assert.equal(classify(points, 1080, 1920, model), '', 'Tied scores of 0.1 must remain blank');
for (const [score, expected] of [[0.59, ''], [0.61, '1']]) {
  model.bias[0] = Math.log(9 * score / (1 - score));
  assert.equal(classify(points, 1080, 1920, model), expected, 'Trial display gate must be applied');
}
model.bias.fill(0);
model.bias[9] = 10;
for (const [landmarks, width, height] of [
  [[], 1080, 1920], [null, 1080, 1920],
  [points, 0, 1920], [points, -1, 1920], [points, 1080, Infinity],
  [points.map((p, i) => i === 7 ? { ...p, z: NaN } : p), 1080, 1920],
  [points.map((p, i) => i === 7 ? null : p), 1080, 1920],
  [Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5, z: 0 })), 1080, 1920],
]) assert.equal(classify(landmarks, width, height, model), '');
console.log('PASS: synthetic 1–10 return values, low-score hold, invalid coordinates and degenerate-hand guards.');

const left = [{ categoryName: 'Left' }];
const right = [{ categoryName: 'Right' }];
const flipped = points.map(p => ({ ...p, x: 1 - p.x }));
assert.equal(selectPracticeHand([], []), null);
assert.equal(selectPracticeHand([points], [left]), points);
assert.equal(selectPracticeHand([points], [right]), points);
assert.equal(selectPracticeHand([points, flipped], [left, right]), flipped);
assert.equal(selectPracticeHand([flipped, points], [right, left]), flipped);
assert.equal(selectPracticeHand([flipped, points], [left, right]), points);
for (const metadata of [[left, left], [right, right], [right], [right, []], undefined]) {
  assert.equal(selectPracticeHand([points, flipped], metadata), null);
}

// Exercise the shipped loader and its detectForVideo → matching category → classifier wiring.
// Two distinct hand shapes receive opposite synthetic scores, so a swapped index is observable.
const wide = points.map((p, i) => i === 1 ? { ...p, x: p.x + 0.5 } : p);
model.bias.fill(0);
model.bias[0] = 10;
model.handSelection = 'right-if-two';
model.weights[1][0] = 20;
assert.equal(classify(points, 1080, 1920, model), '1');
assert.equal(classify(wide, 1080, 1920, model), '2');
let detected = { landmarks: [points, wide], handedness: [left, right] };
const video = { videoWidth: 1080, videoHeight: 1920 };
const fakeFetch = mock.method(globalThis, 'fetch', async url => {
  assert.equal(new URL(url).pathname.split('/').pop(), 'digits-aihub-1-10.json');
  return { ok: true, json: async () => model };
});
const fakeDetector = mock.method(HandLandmarker, 'createFromOptions', async (_files, options) => {
  assert.equal(options.numHands, 2);
  return { detectForVideo: () => detected };
});
try {
  const predict = await loadDigitClassifier();
  assert.equal(predict(video, 100), '2');
  detected = { landmarks: [wide, points], handedness: [left, right] };
  assert.equal(predict(video, 200), '1');
  detected = { landmarks: [wide, points], handedness: [right, right] };
  assert.equal(predict(video, 300), '');
} finally {
  fakeDetector.mock.restore();
  fakeFetch.mock.restore();
}
console.log('PASS: zero/one/two-hand selection, detector order, mirrored positions, ambiguity and runtime model wiring.');
