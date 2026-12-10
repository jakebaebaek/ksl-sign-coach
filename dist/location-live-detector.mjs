import { frameFeatures } from './location-model.mjs';
import { packLandmarks } from './location-overlay.mjs';

const asset = path => new URL('./vision/' + path, import.meta.url).href;

// The browser camera and the previously checked clip runner use the same graph,
// options, unmirrored pixel coordinates and frozen feature representation.
export async function openDetector(canvas) {
  const { HolisticLandmarker } = await import('./vision/vision_bundle.mjs');
  const detector = await HolisticLandmarker.createFromOptions({
    wasmLoaderPath: asset('wasm/vision_wasm_internal.js'),
    wasmBinaryPath: asset('wasm/vision_wasm_internal.wasm'),
  }, {
    canvas,
    baseOptions: { modelAssetPath: asset('holistic_landmarker.task'), delegate: 'CPU' },
    runningMode: 'VIDEO',
    outputFaceBlendshapes: false,
    outputPoseSegmentationMasks: false,
  });
  return {
    read(image, width, height, timestampMs) {
      const result = detector.detectForVideo(image, timestampMs);
      return { features:frameFeatures(result, width, height), landmarks:packLandmarks(result), width, height };
    },
    close() {
      try { detector.close(); }
      finally { canvas.getContext('webgl2')?.getExtension('WEBGL_lose_context')?.loseContext(); }
    },
  };
}

// Called only in a dedicated classic Worker. Its blob entry point inherits
// the lesson document's connect-src policy, including for third-party SDKs.
export async function runWorker() {
  const detector = await openDetector(new OffscreenCanvas(1, 1));
  self.onmessage = ({ data: { image, width, height, timestampMs } }) => {
    try {
      const frame = detector.read(image, width, height, timestampMs);
      self.postMessage(frame, [frame.features.buffer, frame.landmarks.buffer]);
    } catch (error) {
      self.postMessage({ error: error.message || '카메라 프레임을 분석할 수 없습니다.' });
    } finally {
      image.close();
    }
  };
  self.postMessage({ ready: true });
}
