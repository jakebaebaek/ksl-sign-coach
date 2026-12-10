// Inference for the frozen, 10 Hz KSL location-question model.
// Coordinates are in the unmirrored input frame; CSS mirroring is presentation only.
const VERSION = 'ksl-loc-104-10hz-v1';
const POSE_IDS = [11, 12, 13, 14, 15, 16];
const FINGERS = [4, 5, 8, 9, 12, 13, 16, 17, 20];
const LABELS = ['toilet', 'information'];
const TEXT = { toilet: '화장실이 어디예요?', information: '안내소가 어디예요?', other: '다른 표현 또는 판단 보류' };
const clip = (value, limit) => Math.max(-limit, Math.min(value, limit));
const f32 = Math.fround;

export function validateWeights(w) {
  const vector = (v, n) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);
  const matrix = (v, rows, cols) => Array.isArray(v) && v.length === rows && v.every(r => vector(r, cols));
  if (w?.version !== VERSION || !vector(w.mean, 58) || !vector(w.scale, 58) ||
      !w.scale.every(v => v > 0) || !matrix(w.w1, 48, 58) || !vector(w.b1, 48) ||
      !matrix(w.w2, 5, 48) || !vector(w.b2, 5) ||
      ![w.threshold, w.margin, w.token_floor].every(v => Number.isFinite(v) && v >= 0 && v <= 1)) {
    throw new Error('문장 분류 모델의 형식이 올바르지 않습니다.');
  }
  return w;
}

/** Convert a MediaPipe Tasks HolisticLandmarkerResult (one person) into 104 values. */
export function frameFeatures(result, width, height) {
  if (!(width > 0 && height > 0) || !Number.isFinite(width + height)) {
    throw new RangeError('Invalid video dimensions.');
  }
  const v = new Float32Array(104);
  const pose = result?.poseLandmarks?.[0];
  if (!pose || pose.length < 17) return v;
  for (const [i, id] of POSE_IDS.entries()) {
    const p = pose[id];
    if (!p || (p.visibility != null && p.visibility < 0.5) ||
        !Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
    v[2*i] = p.x * width;
    v[2*i+1] = p.y * height;
    v[96+i] = 1;
  }
  if (!v[96] || !v[97]) return v.fill(0);
  const cx = f32(v[0]+v[2])/2, cy = f32(v[1]+v[3])/2;
  const scale = f32(Math.hypot(f32(v[0]-v[2]), f32(v[1]-v[3])));
  if (scale < 4) return v.fill(0);
  for (let i=0; i<6; i++) {
    if (!v[96+i]) continue;
    v[2*i] = f32(v[2*i]-cx) / scale;
    v[2*i+1] = f32(v[2*i+1]-cy) / scale;
  }
  for (const [side, name] of ['leftHandLandmarks', 'rightHandLandmarks'].entries()) {
    const hand = result[name]?.[0];
    if (hand?.length !== 21 || !hand.every(p => p && Number.isFinite(p.x) && Number.isFinite(p.y))) continue;
    for (let i=0; i<21; i++) {
      const k = 2*(6 + side*21 + i);
      v[k] = f32(f32(hand[i].x*width)-cx)/scale;
      v[k+1] = f32(f32(hand[i].y*height)-cy)/scale;
    }
    v[102+side] = 1;
  }
  return v;
}

function description(frame, prior) {
  const x = new Float32Array(58);
  for (let k=0; k<8; k++) {
    const mask = 98 + (k >> 1);
    if (frame[mask] > .5) {
      x[k] = clip(frame[k+4], 3);
      if (prior[mask] > .5) x[46+k] = clip(x[k]-clip(prior[k+4], 3), 1.5);
    }
  }
  for (let side=0; side<2; side++) {
    const h = 2*(6+side*21);
    const palm = f32(Math.hypot(f32(frame[h+18]-frame[h]), f32(frame[h+19]-frame[h+1])));
    const seen = i => frame[h+2*i] !== 0 || frame[h+2*i+1] !== 0;
    if (frame[102+side] <= .5 || !seen(0) || !seen(9) || palm <= .035) continue;
    const base = 8+side*19;
    x[base+18] = 1;
    for (const [i, joint] of FINGERS.entries()) {
      if (!seen(joint)) continue;
      for (let d=0; d<2; d++) {
        x[base+2*i+d] = clip(f32(frame[h+2*joint+d]-frame[h+d])/palm, 3);
      }
    }
  }
  for (let i=0; i<4; i++) x[54+i] = Number(frame[98+i] > .5);
  return x;
}

function linear(input, kernel, bias) {
  const output = new Float32Array(bias.length);
  for (let i=0; i<output.length; i++) {
    let total = 0;
    for (let j=0; j<input.length; j++) total += kernel[i][j]*input[j];
    output[i] = f32(total) + bias[i];
  }
  return output;
}

function frameLogProbabilities(frame, prior, w) {
  const x = description(frame, prior);
  for (let i=0; i<x.length; i++) x[i] = clip(f32(x[i]-w.mean[i])/w.scale[i], 5);
  const hidden = linear(x, w.w1, w.b1);
  for (let i=0; i<hidden.length; i++) hidden[i] = Math.max(0, hidden[i]);
  const logits = linear(hidden, w.w2, w.b2);
  const max = Math.max(...logits);
  const exp = logits.map(v => Math.exp(f32(v-max)));
  const sum = f32(exp.reduce((a,b) => a+b, 0));
  return exp.map(v => Math.log(Math.max(1e-7, f32(v/sum))));
}

function windowMeans(logs, column, width) {
  return Array.from({length: logs.length-width+1}, (_, start) => {
    let sum = 0;
    for (let t=start; t<start+width; t++) sum += logs[t][column];
    return sum/width;
  });
}

function bestIndex(values, start, end) {
  let index = start;
  for (let k=start+1; k<end; k++) if (values[k] > values[index]) index = k;
  return index;
}

function align(noun, place, question) {
  let result = {score: 0, floor: 0, path: []};
  for (let j=3; j<place.length; j++) {
    const end = Math.min(j+22, question.length);
    if (end <= j+2) continue;
    const i = bestIndex(noun, Math.max(0,j-25), j-2);
    const k = bestIndex(question, j+2, end);
    const score = Math.exp(.5*noun[i] + .22*place[j] + .28*question[k]);
    if (score > result.score) {
      const lowest = Math.min(noun[i], place[j], question[k]);
      result = {score, floor: Math.exp(lowest), path: [i,j,k],
        weakestStage: lowest === noun[i] ? 'noun' : lowest === place[j] ? 'place' : 'question'};
    }
  }
  return result;
}

/** Returns the same result schema as location_model.py for one 10 Hz sequence. */
export function classify(frames, weights) {
  const w = validateWeights(weights);
  if (!Array.isArray(frames) || frames.some(row => row?.length !== 104 ||
      !row.every(Number.isFinite))) throw new TypeError('Expected finite features of shape [time, 104].');
  let anchored = 0, hands = 0;
  for (const row of frames) {
    if (row[96] > .5 && row[97] > .5) anchored++;
    if (row[102] > .5 || row[103] > .5) hands++;
  }
  if (frames.length < 8 || anchored/frames.length < .5 || hands < 5) {
    return {label:'other', text:TEXT.other, reason:'insufficient_landmarks'};
  }
  const logs = frames.map((row, i) => frameLogProbabilities(row, frames[Math.max(0,i-2)], w));
  const place = windowMeans(logs,3,2), question = windowMeans(logs,4,3);
  const scores = [1,2].map(column => align(windowMeans(logs,column,3),place,question));
  const winner = scores[1].score > scores[0].score ? 1 : 0;
  const best = scores[winner], second = scores[1-winner].score;
  const matched = best.score >= w.threshold && best.score-second >= w.margin && best.floor >= w.token_floor;
  const label = matched ? LABELS[winner] : 'other';
  let rejectionCause;
  if (!matched) {
    if (best.floor < w.token_floor && best.weakestStage) rejectionCause = 'unclear_' + best.weakestStage;
    else if (best.score < w.threshold) rejectionCause = 'weak_sequence';
    else rejectionCause = 'close_candidates';
  }
  return {label, text:TEXT[label], nearest_target:LABELS[winner], score:Number(best.score.toFixed(5)),
    other_target_score:Number(second.toFixed(5)), window_starts_seconds:best.path.map(n => n/10),
    ...(matched ? {} : {rejectionCause}),
    reason:matched ? 'matched_sequence' : 'weak_or_ambiguous'};
}
