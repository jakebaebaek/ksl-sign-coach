import { classify, validateWeights } from './location-model.mjs';

// The trained classifier expects 10 Hz. Timestamps are real camera times in ms.
const STEP = 100;
const MAX_GAP = 300;
const REST_SAMPLES = 4;
const MAX_SAMPLES = 120;
const WRIST_TRAVEL = 0.15; // Fraction of the distance between shoulders.

function tracked(frame) {
  return !!(frame[96] && frame[97] && (frame[102] || frame[103]));
}

// Y is relative to the shoulder midpoint and scaled in shoulder widths.
// A hand entering upper-body signing space starts a trial. Both hands lowering
// briefly ends it, including when the lowered hands leave the field of view.
function raised(frame) {
  if (!tracked(frame)) return false;
  return (frame[102] && frame[13] < 1.0) || (frame[103] && frame[55] < 1.0);
}

function interpolate(first, second, ratio) {
  if (ratio < 0.001) return first;
  if (ratio > 0.999) return second;
  const sample = new Float32Array(104);
  for (let group = 0; group < 8; group++) {
    if (!first[96 + group] || !second[96 + group]) continue;
    sample[96 + group] = 1;
    const start = group < 6 ? group * 2 : 12 + (group - 6) * 42;
    const count = group < 6 ? 2 : 42;
    for (let i = start; i < start + count; i++) {
      sample[i] = first[i] + ratio * (second[i] - first[i]);
    }
  }
  return sample;
}

// Static hands held in frame do not constitute either multi-gloss question.
function hasMovement(frames, eligible = raised) {
  for (const [mask, wrist] of [[102, 12], [103, 54]]) {
    const first = frames.find(sample => sample[mask] && eligible(sample));
    if (first && frames.some(sample => sample[mask] && eligible(sample) &&
        Math.hypot(sample[wrist] - first[wrist], sample[wrist+1] - first[wrist+1]) >= WRIST_TRAVEL)) return true;
  }
  return false;
}

const withheld = reason => ({ label: 'other', text: '판단 보류', reason });

function validateFrame(timestamp, features) {
  if (!Number.isFinite(timestamp) || features?.length !== 104 || !features.every(Number.isFinite)) {
    throw new TypeError('Expected a camera timestamp and 104 finite feature values.');
  }
}

// Explicit boundaries bypass only the raised-hand start and lowered-hand stop.
// No target label is an input. Retain at most twelve seconds in memory.
export function createTimedAttempt(weights, startMs, {trackingOnly = false} = {}) {
  if (!trackingOnly) validateWeights(weights);
  if (!Number.isFinite(startMs)) throw new TypeError('Expected a start time.');
  const samples = [];
  // In-memory source observations for a user-initiated export after finishing.
  // The camera emits at most 10 Hz. Never offer a partial file if that contract breaks.
  let observations = [];
  let previous = null, lastTime = null, firstTime = null, nextTick, largestGap = 0;
  let frames = 0, anchored = 0, trackedFrames = 0, result;
  function add(time, row) {
    if (result) return;
    validateFrame(time, row);
    if (time < startMs || time > startMs + MAX_SAMPLES * STEP || (lastTime !== null && time <= lastTime)) return;
    frames++;
    row = Float32Array.from(row);
    if (observations && observations.length < 2 * MAX_SAMPLES) observations.push({tMs:time-startMs, row});
    else observations = null;
    if (row[96] && row[97]) anchored++;
    if (tracked(row)) trackedFrames++;
    if (lastTime === null) {
      firstTime = time;
      samples.push(row);
      nextTick = time + STEP;
    } else {
      const gap = time - lastTime;
      largestGap = Math.max(largestGap, gap);
      if (gap > MAX_GAP) {
        // Never interpolate across an unsupported gap, even in diagnostic mode.
        nextTick = time + STEP;
      } else {
        while (nextTick <= time + 0.001) {
          samples.push(interpolate(previous, row, (nextTick - lastTime) / gap));
          nextTick += STEP;
        }
      }
    }
    previous = row;
    lastTime = time;
  }
  function finish(endMs) {
    if (result) return result;
    if (!Number.isFinite(endMs) || endMs < startMs || (lastTime !== null && endMs < lastTime)) {
      throw new RangeError('End must follow the observed interval.');
    }
    const durationMs = endMs - startMs;
    const edgeGap = frames ? Math.max(firstTime - startMs, endMs - lastTime) : durationMs;
    const diagnostics = {durationMs, frames, maxGapMs:Math.max(largestGap, edgeGap),
      fps:frames > 1 ? 1000 * (frames - 1) / (lastTime - firstTime) : 0,
      trackedFraction:frames ? trackedFrames / frames : 0, shoulderFraction:frames ? anchored / frames : 0};
    // Allow a little edge latency when a button is tapped between captures.
    if (trackingOnly) result = {reason:'tracking_only'};
    else if (durationMs > MAX_SAMPLES * STEP) result = withheld('too_long');
    else if (!frames) result = withheld('no_frames');
    else if (durationMs < 1100) result = withheld('too_short');
    else if (largestGap > MAX_GAP || edgeGap > 2 * MAX_GAP || samples.length < 12) result = withheld('sparse_frames');
    else if (diagnostics.shoulderFraction < .5 || trackedFrames < 5) result = withheld('insufficient_landmarks');
    else if (!hasMovement(samples, tracked)) result = withheld('insufficient_motion');
    else result = classify(samples, weights);
    result.diagnostics = diagnostics;
    samples.length = 0;
    previous = null;
    return result;
  }
  function getSamples() {
    if (!result || !observations) return [];
    return observations.map(({tMs, row}) => ({tMs, features:Array.from(row)}));
  }
  return {add, finish, getSamples};
}

export function createLiveRecognizer(weights) {
  validateWeights(weights);
  let previous, previousTime, nextTick, frames, preRoll, rest, waitForRest;
  let firstRaisedAt, lastRaisedAt, wristOrigins, observedMotion, ignoreThrough;
  function clearObservations() {
    firstRaisedAt = lastRaisedAt = null;
    wristOrigins = [null, null];
    observedMotion = false;
  }
  // Progress describes real observations, never the interpolated samples fed to the model.
  function observeRaisedHands(time, row) {
    if (!raised(row)) return;
    firstRaisedAt ??= time;
    lastRaisedAt = time;
    for (let side = 0; side < 2; side++) {
      const wrist = 12 + 42 * side;
      if (!row[102 + side] || row[wrist + 1] >= 1) continue;
      const x = row[wrist], y = row[wrist + 1];
      const origin = wristOrigins[side] ??= [x, y];
      if (Math.hypot(x - origin[0], y - origin[1]) >= WRIST_TRAVEL) observedMotion = true;
    }
  }
  function reset({waitForLowered = false} = {}) {
    previous = null;
    previousTime = null;
    nextTick = null;
    frames = [];
    preRoll = [];
    rest = 0;
    waitForRest = waitForLowered;
    ignoreThrough = -Infinity;
    clearObservations();
  }
  reset();

  function finishSequence(boundary) {
    const segment = frames;
    frames = [];
    let result;
    if (boundary === 'time_limit') result = withheld('too_long');
    else if (boundary === 'input_gap') result = withheld('sparse_frames');
    else if (segment.length < 12 || !hasMovement(segment)) result = withheld('insufficient_motion');
    else if (boundary === 'tracking_lost' && !segment.slice(-REST_SAMPLES).some(row => row[96] && row[97])) {
      result = withheld('insufficient_landmarks');
    } else result = classify(segment, weights);
    return {...result, boundary};
  }

  // Judge visibility of the signing wrists, including when only the other hand stays in view.
  function restBoundary() {
    const lastRaised = frames[frames.length - REST_SAMPLES - 1];
    const left = lastRaised[102] && lastRaised[13] < 1;
    const right = lastRaised[103] && lastRaised[55] < 1;
    const visible = frames.slice(-REST_SAMPLES).every(row =>
      row[96] && row[97] && (!left || row[102]) && (!right || row[103]));
    return visible ? 'hands_lowered' : 'tracking_lost';
  }

  function finishCurrent(endMs) {
    if (!Number.isFinite(endMs)) throw new RangeError('Expected a finite end time.');
    if (!frames.length || previousTime === null || endMs < previousTime) return null;
    const result = finishSequence(endMs - previousTime > MAX_GAP ? 'input_gap' : 'user_end');
    reset({waitForLowered:true});
    // A detector callback that was already in flight at the tap belongs to the old attempt.
    ignoreThrough = endMs;
    return result;
  }

  function consume(sample) {
    const signing = raised(sample);
    rest = signing ? 0 : rest + 1;
    if (waitForRest) {
      if (rest >= REST_SAMPLES) waitForRest = false;
      return null;
    }
    if (!frames.length && !signing) {
      preRoll.push(sample);
      if (preRoll.length > 2) preRoll.shift();
      return null;
    }
    if (!frames.length) {
      frames = preRoll;
      preRoll = [];
    }
    frames.push(sample);
    if (rest < REST_SAMPLES && frames.length < MAX_SAMPLES) return null;

    if (rest < REST_SAMPLES) {
      waitForRest = true;
      return finishSequence('time_limit');
    }
    return finishSequence(restBoundary());
  }

  function update(timestampMs, features) {
    validateFrame(timestampMs, features);
    const visible = tracked(features);
    const response = (state, result = null) => ({
      state, result, tracked: visible, hasMotion: observedMotion,
      captureMs: firstRaisedAt === null ? 0 : lastRaisedAt - firstRaisedAt,
    });
    const currentState = () => waitForRest ? 'release' : frames.length ? 'tracking' : 'waiting';
    if (timestampMs <= ignoreThrough || (previousTime !== null && timestampMs === previousTime)) {
      return response(currentState());
    }
    if (previousTime !== null && (timestampMs < previousTime || timestampMs - previousTime > MAX_GAP)) {
      const interrupted = frames.length > 0 || waitForRest;
      const lostMotionMs = frames.length && observedMotion && timestampMs > previousTime
        ? timestampMs - previousTime : 0;
      reset();
      // Drop the interrupted phrase in full. Its tail must not be decoded as a new question.
      waitForRest = interrupted;
      previous = features;
      previousTime = timestampMs;
      nextTick = timestampMs + STEP;
      const event = response('slow');
      if (lostMotionMs) event.interruptedGapMs = lostMotionMs;
      return event;
    }
    let result = null;
    if (previousTime === null) {
      nextTick = timestampMs + STEP;
      consume(features);
    } else {
      while (nextTick <= timestampMs + 0.001) {
        const fraction = (nextTick - previousTime) / (timestampMs - previousTime);
        const event = consume(interpolate(previous, features, fraction));
        if (event) result = event;
        nextTick += STEP;
      }
    }
    previousTime = timestampMs;
    previous = features;
    if (frames.length) observeRaisedHands(timestampMs, features);
    else if (firstRaisedAt !== null) clearObservations();
    return response(result ? 'recognized' : currentState(), result);
  }
  return { update, reset, finishCurrent };
}
