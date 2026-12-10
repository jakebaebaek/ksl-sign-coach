import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createLiveRecognizer, createTimedAttempt } from '../dist/location-stream.mjs';
import { classify } from '../dist/location-model.mjs';

const weights = JSON.parse(await readFile(new URL('../dist/location-weights.json', import.meta.url)));
function hand(y) {
  const row = new Float32Array(104);
  row[96] = row[97] = row[103] = 1;
  row[54] = .25;
  row[55] = y;
  return row;
}
const raisedHand = hand(.45);
const restingHand = hand(1.5);
const model = createLiveRecognizer(weights);
assert.equal(model.update(0, restingHand).state, 'waiting');
assert.equal(model.update(100, raisedHand).state, 'tracking');
for (let i = 0; i < 40; i++) assert.equal(model.update(100, raisedHand).result, null);
// Missing camera time must never be replaced with repeated copies of the last pose.
assert.equal(model.update(1200, raisedHand).state, 'slow');
assert.equal(model.update(1300, raisedHand).state, 'release');
for (let t = 1400; t <= 1800; t += 100) assert.equal(model.update(t, restingHand).result, null);
assert.equal(model.update(1900, raisedHand).state, 'tracking');
model.reset();
assert.equal(model.update(0, raisedHand).state, 'tracking');
for (let t = 200; t <= 2000; t += 200) assert.equal(model.update(t, raisedHand).result, null);
let events = [];
for (let t = 2100; t <= 4000; t += 100) {
  const entry = model.update(t, restingHand);
  if (entry.result) events.push(entry.result);
}
assert.deepEqual(events.map(x => x.reason), ['insufficient_motion']);
assert.equal(model.update(0, restingHand).state, 'slow');
model.reset();
assert.equal(model.update(0, restingHand).tracked, true);
assert.equal(model.update(100, new Float32Array(104)).tracked, false);
assert.throws(() => model.update(NaN, raisedHand));
assert.throws(() => model.update(100, [0]));
model.reset();
events = [];
for (let t = 0; t < 16000; t += 100) {
  const entry = model.update(t, raisedHand);
  if (entry.result) events.push(entry.result);
}
assert.deepEqual(events.map(x => x.reason), ['too_long']);
assert.equal(model.update(16000, raisedHand).state, 'release');
model.reset({waitForLowered: true});
assert.equal(model.update(0, raisedHand).state, 'release');
assert.equal(model.update(0, raisedHand).state, 'release');
assert.equal(model.update(100, raisedHand).state, 'release');
for (let t = 200; t < 500; t += 100) assert.equal(model.update(t, restingHand).state, 'release');
assert.equal(model.update(500, restingHand).state, 'waiting');
assert.equal(model.update(600, raisedHand).state, 'tracking');
model.reset();
assert.equal(model.update(0, raisedHand).state, 'tracking');
const shifted = raisedHand.slice();
shifted[54] += .35;
let progress = model.update(0, shifted);
assert.equal(progress.captureMs, 0, 'The same frame time cannot advance the capture clock');
assert.equal(progress.hasMotion, false, 'A duplicate callback cannot create wrist motion');
progress = model.update(195, raisedHand);
assert.equal(progress.captureMs, 195, 'Show source time, not an interpolated sample count');
assert.equal(progress.hasMotion, false, 'Time spent holding still is not wrist travel');
progress = model.update(270, shifted);
assert.equal(progress.hasMotion, true);
assert.equal(progress.captureMs, 270);
assert.equal(progress.result, null, 'Live movement alone is not a translation');
assert.equal(model.update(370, restingHand).captureMs, 270, 'Rest is not counted as signing');
progress = model.update(800, shifted);
assert.equal(progress.state, 'slow');
assert.equal(progress.interruptedGapMs,430, 'Report loss of an active moving phrase once');
assert.equal(progress.hasMotion, false);
assert.equal(progress.captureMs, 0);
assert.equal(model.update(1200,shifted).interruptedGapMs,undefined,'Waiting for rest must not repeat an interruption');
model.reset();
assert.equal(model.update(1200, shifted).hasMotion, false, 'Each new attempt starts without prior movement');
assert.equal(model.update(1800,shifted).interruptedGapMs,undefined,'A still wrist is not an interrupted moving phrase');
console.log('PASS: camera-time capture progress, observed wrist movement, duplicate/gap handling, static hands, release, timeout and reset.');

// A user can delimit a whole question without lifting or lowering their hands.
const lowMotion = Array.from({length:26}, (_, i) => {
  const frame = hand(1.45);
  frame[54] += i * .02;
  return frame;
});
const timed = createTimedAttempt(weights, 1000);
timed.add(950, restingHand);
for (const [i, frame] of lowMotion.entries()) {
  timed.add(1000 + i*100, frame);
  timed.add(1000 + i*100, restingHand);
}
assert.deepEqual(timed.getSamples(),[], 'No export until the user finishes');
const decision = timed.finish(3500);
const direct = classify(lowMotion, weights);
assert.equal(decision.label,direct.label);
assert.equal(decision.reason,direct.reason);
assert.equal(decision.rejectionCause,direct.rejectionCause);
assert.deepEqual(decision.diagnostics,{durationMs:2500, frames:26, maxGapMs:100, fps:10, trackedFraction:1, shoulderFraction:1});
const exported = timed.getSamples();
const dictionary = createTimedAttempt(null, 1000, {trackingOnly:true});
lowMotion.forEach((frame, i) => dictionary.add(1000 + i*100, frame));
const observed = dictionary.finish(3500);
assert.equal(observed.reason, 'tracking_only');
assert.equal('label' in observed, false);
assert.equal('score' in observed, false);
assert.deepEqual(observed.diagnostics, decision.diagnostics);
assert.deepEqual(dictionary.getSamples(), exported);
assert.equal(exported.length,26);
assert.equal(exported[25].tMs,2500);
assert.deepEqual(exported[15].features, Array.from(lowMotion[15]));
exported[15].features[54] = 99;
assert.equal(timed.getSamples()[15].features[54],lowMotion[15][54], 'Exports are copies of real source observations');
assert.strictEqual(timed.finish(3600),decision,'Finalizing a trial twice is idempotent');
function manual(times, row, end) {
  const attempt = createTimedAttempt(weights, 0);
  for (const t of times) attempt.add(t,row);
  return attempt.finish(end);
}
const timestamps = Array.from({length:26}, (_, i) => i*100);
assert.equal(manual([],raisedHand,2000).reason,'no_frames');
assert.equal(manual([0,100],raisedHand,100).reason,'too_short');
assert.equal(manual(timestamps.filter(t => t<200 || t>700),raisedHand,2500).reason,'sparse_frames');
assert.equal(manual(timestamps,raisedHand,3300).reason,'sparse_frames');
assert.equal(manual(timestamps,raisedHand,2500).reason,'insufficient_motion');
assert.equal(manual(timestamps,new Float32Array(104),2500).reason,'insufficient_landmarks');
assert.equal(manual(timestamps,raisedHand,13000).reason,'too_long');
const forcedFloor = classify(lowMotion,{...weights,token_floor:1});
assert.ok(['unclear_noun','unclear_place','unclear_question'].includes(forcedFloor.rejectionCause));
assert.equal(classify(lowMotion,{...weights,threshold:1,token_floor:0}).rejectionCause,'weak_sequence');
assert.equal(classify(lowMotion,{...weights,threshold:0,margin:1,token_floor:0}).rejectionCause,'close_candidates');
console.log('PASS: explicitly bounded trials preserve the frozen model, skip duplicate/old frames and diagnose gaps, coverage, movement and rejection.');

// Keep the complete auto-detected segment through a tap, even when its last pose is held.
const movingThenHeld = [restingHand, ...Array.from({length:26}, (_, i) => {
  const row = hand(.45);
  row[54] += Math.min(i, 12) * .025;
  return row;
})];
const held = movingThenHeld.at(-1);
const endpoint = createLiveRecognizer(weights);
function replay(rows, start = 0) {
  return rows.map((row, i) => endpoint.update(start + i * 100, row));
}
assert.equal(endpoint.finishCurrent(0), null);
assert.ok(replay(movingThenHeld).every(event => event.result === null));
assert.equal(endpoint.finishCurrent(2590), null, 'A tap timestamp older than the newest observation is ignored');
const ended = endpoint.finishCurrent(2700);
const {boundary, ...prediction} = ended;
assert.equal(boundary, 'user_end');
assert.deepEqual(prediction, classify(movingThenHeld, weights), 'Tap must use the stored prefix and never fill the held tail');
assert.equal(endpoint.finishCurrent(2700), null, 'A second tap cannot score the same phrase');
assert.ok(replay(Array(4).fill(restingHand), 2300).every(event => event.state === 'release'));
assert.ok(replay(Array(12).fill(held), 2800).every(event => event.state === 'release' && !event.result));
assert.equal(replay(Array(4).fill(restingHand), 4000).at(-1).state, 'waiting');
assert.equal(endpoint.update(4400, held).state, 'tracking');

function autoEnd(tail) {
  endpoint.reset();
  const all = replay([...movingThenHeld, ...tail]);
  return all.filter(event => event.result).map(event => event.result);
}
assert.equal(autoEnd(Array(4).fill(restingHand))[0].boundary, 'hands_lowered');
const onlyOtherHand = hand(1.4);
onlyOtherHand[103] = 0;
onlyOtherHand[102] = 1;
onlyOtherHand[13] = 1.4;
assert.equal(autoEnd(Array(4).fill(onlyOtherHand))[0].boundary, 'tracking_lost');
const lost = autoEnd(Array(4).fill(new Float32Array(104)))[0];
assert.equal(lost.boundary, 'tracking_lost');
assert.equal(lost.reason, 'insufficient_landmarks');
const timeLimit = autoEnd(Array(130).fill(held));
assert.equal(timeLimit.length, 1);
assert.equal(timeLimit[0].boundary, 'time_limit');
assert.equal(timeLimit[0].reason, 'too_long');
endpoint.reset();
replay(movingThenHeld);
assert.deepEqual(endpoint.finishCurrent(2901), {label:'other', text:'판단 보류', reason:'sparse_frames', boundary:'input_gap'});
assert.equal(endpoint.finishCurrent(2901), null);
assert.equal(endpoint.update(3000, held).state, 'release');
endpoint.reset();
replay([raisedHand, shifted]);
assert.equal(endpoint.finishCurrent(100).reason, 'insufficient_motion');
endpoint.reset();
replay(movingThenHeld);
assert.equal(endpoint.update(3000, held).state, 'slow');
assert.equal(endpoint.finishCurrent(3000), null, 'An interrupted segment cannot be resurrected by a late tap');
console.log('PASS: held final pose, explicit current-segment ending, unchanged classification, missing hands, stale pending frames, timeout and rearming.');
