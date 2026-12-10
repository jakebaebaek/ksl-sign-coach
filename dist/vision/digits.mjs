import { FilesetResolver, HandLandmarker } from './vision_bundle.mjs';

export const SUPPORTED_LABELS = Object.freeze(Array.from({ length: 10 }, (_, i) => String(i + 1)));
// Trial display gate, checked after fitting; not a calibrated probability or an unknown-sign detector.
export const DISPLAY_MIN_SCORE = 0.6;

export function selectPracticeHand(landmarks, handedness) {
  if (!Array.isArray(landmarks)) return null;
  if (landmarks.length === 1) return landmarks[0];
  if (landmarks.length !== 2 || !Array.isArray(handedness) || handedness.length !== 2) return null;
  const [first, second] = handedness.map(categories => categories?.[0]?.categoryName);
  if (first === 'Right' && second === 'Left') return landmarks[0];
  if (second === 'Right' && first === 'Left') return landmarks[1];
  return null;
}

export function classify(landmarks, width, height, model) {
  if (!Array.isArray(landmarks) || landmarks.length !== 21 ||
      !Number.isFinite(width) || width <= 0 || !Number.isFinite(height) || height <= 0 ||
      !landmarks.every(p => p && [p.x, p.y, p.z].every(Number.isFinite))) return '';
  const points = landmarks.map(({ x, y, z }) => [x, y * height / width, z]);
  const distance = (a, b) => Math.hypot(
    points[a][0] - points[b][0],
    points[a][1] - points[b][1],
    points[a][2] - points[b][2],
  );
  const scale = (distance(5, 17) + distance(0, 9)) / 2;
  if (!Number.isFinite(scale) || scale < 1e-5) return '';

  const scores = [...model.bias];
  let feature = 0;
  for (let a = 0; a < 21; a++) {
    for (let b = a + 1; b < 21; b++) {
      const value = distance(a, b) / scale;
      for (let c = 0; c < scores.length; c++) {
        scores[c] += model.weights[c][feature] * value;
      }
      feature++;
    }
  }
  const max = Math.max(...scores);
  const confidence = 1 / scores.reduce((sum, score) => sum + Math.exp(score - max), 0);
  const label = model.labels[scores.indexOf(max)];
  return confidence >= DISPLAY_MIN_SCORE && SUPPORTED_LABELS.includes(label) ? label : '';
}

export async function loadDigitClassifier() {
  const [files, model] = await Promise.all([
    FilesetResolver.forVisionTasks(new URL('./wasm', import.meta.url).href, false),
    fetch(new URL('./digits-aihub-1-10.json', import.meta.url), { cache: 'no-cache' }).then(response => {
      if (!response.ok) throw new Error('Digit model unavailable');
      return response.json();
    }),
  ]);
  if (JSON.stringify(model.labels) !== JSON.stringify(SUPPORTED_LABELS) ||
      !Array.isArray(model.weights) || model.weights.length !== 10 ||
      !model.weights.every(row => Array.isArray(row) && row.length === 210 && row.every(Number.isFinite)) ||
      !Array.isArray(model.bias) || model.bias.length !== 10 || !model.bias.every(Number.isFinite)) {
    throw new Error('Invalid digit model');
  }
  const detector = await HandLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: new URL('./hand_landmarker.task', import.meta.url).href },
    runningMode: 'VIDEO',
    numHands: 2,
  });
  return (frame, timestamp) => {
    const result = detector.detectForVideo(frame, timestamp);
    const hand = selectPracticeHand(result.landmarks, result.handedness);
    return hand
      ? classify(hand, frame.videoWidth ?? frame.width, frame.videoHeight ?? frame.height, model)
      : '';
  };
}
