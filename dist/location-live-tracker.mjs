import { openDetector } from './location-live-detector.mjs';

const INTERVAL_MS = 100;
const MAX_RESULT_AGE_MS = 500;
const abortError = () => new DOMException('카메라 인식을 중지했어요.', 'AbortError');
const detectorUrl = new URL('./location-live-detector.mjs', import.meta.url).href;

function sizeCapture(video, canvas) {
  const w = video.videoWidth, h = video.videoHeight;
  const scale = Math.min(1, 960 / Math.max(w, h));
  const width = Math.max(1, Math.round(w * scale)), height = Math.max(1, Math.round(h * scale));
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
}

// Tiny, ephemeral local samples; comparing a source image to the resulting
// bitmap checks the transferred pixels independently of detector jitter.
function thumbnailReader() {
  const canvas = document.createElement('canvas');
  canvas.width = 48;
  canvas.height = 32;
  const ctx = canvas.getContext('2d', {alpha:false, willReadFrequently:true});
  if (!ctx) throw Error('영상 프레임을 확인할 수 없어요.');
  return source => {
    ctx.drawImage(source, 0, 0, 48, 32);
    return ctx.getImageData(0, 0, 48, 32).data;
  };
}

function picturesDiffer(a, b, threshold = 1, minimumPixels = 1) {
  let changed = 0;
  for (let i = 0; i < a.length; i += 4) {
    const delta = Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i+1] - b[i+1]), Math.abs(a[i+2] - b[i+2]));
    if (delta >= threshold && ++changed >= minimumPixels) return true;
  }
  return false;
}

async function backgroundProcessor(signal) {
  const canvas = new OffscreenCanvas(1, 1);
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx || typeof canvas.transferToImageBitmap !== 'function') throw Error('Worker capture unavailable');
  // A classic worker can import the SDK's classic WASM loader with importScripts.
  // Keeping this entry point in a blob also enforces the page's network policy.
  const entry = 'import(' + JSON.stringify(detectorUrl) +
    ').then(m => m.runWorker()).catch(e => self.postMessage({ error: String(e.message || e) }));';
  const url = URL.createObjectURL(new Blob([entry], { type: 'text/javascript' }));
  const thumbnail = thumbnailReader();
  let worker, resolve, reject, timer, failure, bypassTransfer = false;
  let priorBitmap, priorPreview;
  function close(reason = abortError()) {
    if (failure) return;
    failure = reason;
    clearTimeout(timer);
    signal.removeEventListener('abort', aborted);
    worker?.terminate();
    URL.revokeObjectURL(url);
    canvas.width = canvas.height = 1;
    reject?.(reason);
    resolve = reject = null;
  }
  function aborted() { close(abortError()); }
  function receive(timeout) {
    if (failure) return Promise.reject(failure);
    return new Promise((res, rej) => {
      resolve = res;
      reject = rej;
      timer = setTimeout(() => close(Error('카메라 추적 응답 시간이 길어졌어요.')), timeout);
    });
  }
  try {
    worker = new Worker(url);
    worker.onerror = event => { event.preventDefault(); close(Error(event.message || 'Worker initialization failed')); };
    worker.onmessageerror = () => close(Error('Worker response could not be read'));
    worker.onmessage = ({data}) => {
      if (data.error) { close(Error(data.error)); return; }
      clearTimeout(timer);
      const done = resolve;
      resolve = reject = null;
      done?.(data);
    };
    signal.addEventListener('abort', aborted, { once: true });
    if (signal.aborted) throw abortError();
    await receive(60000);
    return {
      async read(video, time) {
        let image;
        sizeCapture(video, canvas);
        if (!bypassTransfer) {
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          const sourcePixels = thumbnail(canvas);
          image = canvas.transferToImageBitmap();
          try {
            const pixels = thumbnail(image);
            bypassTransfer = picturesDiffer(sourcePixels, pixels, 12, 4);
            if (priorBitmap && !picturesDiffer(priorBitmap, pixels)) {
              // The canvas copy itself can be stuck. Compare changes in two
              // direct preview samples when the transferred picture repeats.
              const preview = thumbnail(video);
              if (priorPreview && picturesDiffer(priorPreview, preview, 12, 4)) bypassTransfer = true;
              priorPreview = preview;
            } else priorPreview = null;
            priorBitmap = pixels;
          } catch (error) { image.close(); throw error; }
          if (bypassTransfer) image.close();
        }
        if (bypassTransfer) {
          // Replace this very sample instead of feeding the previous pose to
          // the sentence decoder. The original detector retains temporal state.
          image = await createImageBitmap(video, {resizeWidth:canvas.width, resizeHeight:canvas.height});
        }
        if (signal.aborted) { image.close(); throw abortError(); }
        const result = receive(15000);
        try { worker.postMessage({ image, width:video.videoWidth, height:video.videoHeight, timestampMs:time }, [image]); }
        catch (error) { image.close(); close(error); }
        return result;
      },
      close,
    };
  } catch (error) { close(error); throw error; }
}

// The SDK uses a temporary global ModuleFactory on the page while creating a
// graph. Serialize main-thread initialization if the user stops and restarts.
let lastMainInit = Promise.resolve();
async function foregroundProcessor(signal) {
  const init = lastMainInit.then(async () => {
    if (signal.aborted) throw abortError();
    const detector = await openDetector(document.createElement('canvas'));
    if (signal.aborted) { detector.close(); throw abortError(); }
    return {
      read(video, time) {
        // Use the live video texture directly when the worker bitmap path fails.
        return detector.read(video, video.videoWidth, video.videoHeight, time);
      },
      close() { detector.close(); },
    };
  });
  lastMainInit = init.then(() => undefined, () => undefined);
  return init;
}

/** Read only new front-camera frames. No MediaRecorder, microphone or video retention. */
export async function startLiveTracker(video, { signal, onFrame, onError, onLag }) {
  if (signal?.aborted) throw abortError();
  const lifetime = new AbortController();
  let processor, callback = null, due = -Infinity, usingWorker = false;
  let videoCallback = typeof video.requestVideoFrameCallback === 'function' &&
    typeof video.cancelVideoFrameCallback === 'function';
  let presentationTimer, lastMedia, lastPresentedCount;
  let lateResults = 0;
  let thumbnail, lastUncertainPicture;

  function stop() {
    if (lifetime.signal.aborted) return;
    lifetime.abort();
    clearTimeout(presentationTimer);
    signal?.removeEventListener('abort', stop);
    if (callback != null) {
      if (videoCallback) video.cancelVideoFrameCallback(callback);
      else cancelAnimationFrame(callback);
    }
    processor?.close();
  }
  function schedule() {
    if (lifetime.signal.aborted) return;
    if (!videoCallback) {
      callback = requestAnimationFrame(tick);
      return;
    }
    callback = video.requestVideoFrameCallback((now, metadata) => {
      if (!videoCallback || lifetime.signal.aborted) return;
      clearTimeout(presentationTimer);
      tick(now, metadata);
    });
    // Some mobile tabs continue video playback but stop issuing presentation
    // callbacks. Switch clocks once and keep the one-inference-at-a-time rule.
    presentationTimer = setTimeout(() => {
      video.cancelVideoFrameCallback(callback);
      videoCallback = false;
      schedule();
    }, 450);
  }
  async function tick(_now, metadata) {
    callback = null;
    if (lifetime.signal.aborted) return;
    const time = performance.now();
    // Sampling and the decoder use the time we actually acquired the image.
    // Only verified pictures advance the sequence. Camera PTS can stick or reset.
    if (video.readyState < 2 || video.paused || !video.videoWidth || !video.videoHeight ||
        time + 2 < due) {
      schedule();
      return;
    }
    due = Number.isFinite(due) && time - due < INTERVAL_MS ? due + INTERVAL_MS : time + INTERVAL_MS;
    try {
      const media = metadata?.mediaTime;
      const count = metadata?.presentedFrames ?? video.getVideoPlaybackQuality?.()?.totalVideoFrames;
      const first = lastMedia === undefined && lastPresentedCount === undefined;
      const newPresentation = (Number.isFinite(media) && media > lastMedia) ||
        (Number.isFinite(count) && count > lastPresentedCount);
      lastMedia = Number.isFinite(media) ? media : -Infinity;
      lastPresentedCount = Number.isFinite(count) ? count : -Infinity;
      if (first || newPresentation) lastUncertainPicture = null;
      else {
        thumbnail ??= thumbnailReader();
        const current = thumbnail(video);
        const changed = lastUncertainPicture && picturesDiffer(lastUncertainPicture, current);
        lastUncertainPicture = current;
        if (!changed) {
          schedule();
          return;
        }
      }
      const frame = await processor.read(video, time);
      if (lifetime.signal.aborted) return;
      frame.capturedAt = time;
      frame.inferenceMs = performance.now() - time;
      if (frame.inferenceMs > MAX_RESULT_AGE_MS) {
        lateResults++;
        if (lateResults === 3) {
          onLag?.(frame.inferenceMs);
          if (usingWorker) throw Error('관절 계산이 연속으로 늦어져 영상 처리 방식을 바꿉니다.');
        }
      } else {
        lateResults = 0;
        onFrame(time, frame.features, frame);
      }
    } catch (error) {
      if (lifetime.signal.aborted) return;
      if (usingWorker) {
        // Some Safari versions expose OffscreenCanvas but cannot transfer or
        // infer on the first video bitmap. Retry subsequent fresh frames locally.
        usingWorker = false;
        lateResults = 0;
        processor.close();
        try { processor = await foregroundProcessor(lifetime.signal); }
        catch (fallbackError) {
          if (!lifetime.signal.aborted) { stop(); onError(fallbackError); }
          return;
        }
      } else { stop(); onError(error); return; }
    }
    schedule();
  }
  signal?.addEventListener('abort', stop, { once: true });
  try {
    if (typeof Worker === 'function' && typeof OffscreenCanvas === 'function') {
      try { processor = await backgroundProcessor(lifetime.signal); usingWorker = true; }
      catch (error) { if (lifetime.signal.aborted) throw error; }
    }
    if (!processor) processor = await foregroundProcessor(lifetime.signal);
    if (lifetime.signal.aborted) { processor.close(); throw abortError(); }
    schedule();
    return stop;
  } catch (error) { stop(); throw error; }
}
