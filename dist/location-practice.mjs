import { createLiveRecognizer } from './location-stream.mjs';
import { startLiveTracker } from './location-live-tracker.mjs';
import { createLiveOverlay } from './location-overlay.mjs';

const video = document.querySelector('#live-video');
const view = document.querySelector('#view');
const camera = document.querySelector('#camera-button');
const prediction = document.querySelector('#live-prediction');
const status = document.querySelector('#live-status');
const overlay = createLiveOverlay(document.querySelector('#live-overlay'), document.querySelector('#landmark-status'));
const sentences = { toilet: '화장실이 어디예요?', information: '안내소가 어디예요?' };
const initialResult = '아직 인식한 문장이 없어요.';
let session = null;
let weights = null;
const examples = [...document.querySelectorAll('[data-demo]')];
function exampleIsPlaying() {
  return examples.some(row => {
    const clip = row.querySelector('video');
    return clip && !clip.ended && !clip.paused;
  });
}
function pauseExamples(except) {
  for (const row of examples) {
    const clip = row.querySelector('video');
    if (clip && clip !== except) clip.pause();
  }
}
for (const row of examples) {
  const control = row.querySelector('.demo-play');
  const clip = row.querySelector('video');
  const note = row.querySelector('.video-message');
  if (!control || !clip) continue;
  function setPlayLabel(playing) {
    control.dataset.playing = String(playing);
    control.textContent = playing ? '시범 일시정지' : clip.ended ? '다시 보기 · 0.5배속' : '시범 보기 · 0.5배속';
  }
  function playbackError() {
    note.textContent = '영상을 불러올 수 없어요. 아래 출처를 열어 시범을 확인하세요.';
    note.hidden = false;
    clip.hidden = true;
    setPlayLabel(false);
  }
  control.addEventListener('click', async () => {
    if (!clip.paused && !clip.ended) { clip.pause(); return; }
    pauseExamples(clip);
    note.hidden = true;
    if (!control.dataset.src) { playbackError(); return; }
    if (!clip.hasAttribute('src')) clip.src = control.dataset.src;
    else if (clip.error) clip.load();
    else if (clip.ended) clip.currentTime = 0;
    clip.defaultPlaybackRate = clip.playbackRate = .5;
    clip.hidden = false;
    try { await clip.play(); } catch (error) { if (error.name !== 'AbortError') playbackError(); }
  });
  clip.addEventListener('error', playbackError);
  clip.addEventListener('play', () => {
    setPlayLabel(true);
    if (session) {
      session.collecting = false;
      session.recognizer?.reset({waitForLowered:true});
      say('시범이 끝나면 손을 올려 연습하세요.');
    }
  });
  for (const event of ['pause','ended']) clip.addEventListener(event, () => setPlayLabel(false));
}

function say(text) {
  if (status.textContent !== text) status.textContent = text;
}
function showResult(result) {
  // The classifier never receives the choice of reference material.
  const label = result?.label || '';
  prediction.dataset.label = label;
  prediction.textContent = result ? sentences[label] || '문장을 구분하기 어려워요.' : initialResult;
}
function stop(note, {finish = false} = {}) {
  const job = session;
  session = null;
  if (job) {
    if (finish && job.collecting) {
      const result = job.recognizer?.finishCurrent(performance.now());
      if (result) showResult(result);
    }
    clearInterval(job.timer);
    job.controller.abort();
    job.stream?.getTracks().forEach(track => track.stop());
  }
  video.pause();
  video.srcObject = null;
  video.hidden = true;
  overlay.clear();
  view.classList.remove('is-on');
  camera.querySelector('span').textContent = '카메라 켜기';
  say(note);
}
function cameraError(error) {
  if (['SecurityError', 'NotAllowedError'].includes(error?.name)) return '카메라 사용을 허용한 뒤 다시 켜주세요. 아이폰은 Safari 웹사이트 설정에서 권한을 바꿀 수 있어요.';
  if (error?.name === 'NotFoundError') return '연결된 카메라가 없어요. 카메라가 있는 기기에서 열어주세요.';
  if (error?.name === 'NotReadableError') return '카메라를 사용하는 다른 앱을 닫고 다시 켜주세요.';
  return '카메라를 시작할 수 없어요. 권한을 확인한 뒤 다시 켜주세요.';
}

function acceptFrame(job, time, features, observation) {
  const track = job.stream?.getVideoTracks()[0];
  if (job !== session || document.hidden || video.paused || !track || track.muted || track.readyState === 'ended') return;
  job.lastFrameAt = performance.now();
  job.stale = false;
  overlay.draw(observation);
  if (exampleIsPlaying()) return;
  const event = job.recognizer.update(time, features);
  job.collecting = event.state === 'tracking';
  if (event.result || event.interruptedGapMs) {
    showResult(event.result || {label:'other'});
    say(event.interruptedGapMs ? '영상이 잠시 끊겼어요. 손을 내린 뒤 다시 시도해 주세요.' : '다음 질문도 손을 올려 바로 시작할 수 있어요.');
    return;
  }
  if (event.state === 'tracking') say('질문을 읽고 있어요. 끝나면 손을 잠시 내려주세요.');
  else if (event.state === 'release' || event.state === 'slow') say('손을 잠시 내렸다가 다음 질문을 시작하세요.');
  else if (event.tracked) say('준비됐어요. 손을 올려 질문을 시작하세요.');
  else say('양손과 어깨가 화면 안에 들어오게 해주세요.');
}

function watchPreview(job) {
  if (session !== job || document.hidden || !job.stream) return;
  const now = performance.now();
  if (video.currentTime !== job.mediaTime) {
    job.mediaTime = video.currentTime;
    job.lastVideoAt = now;
    job.recovering = false;
  }
  if (job.lastFrameAt && !job.stale && now - job.lastFrameAt > 850) {
    job.stale = true;
    overlay.clear();
    say('새 관절 좌표를 기다리고 있어요.');
  }
  if (job.recovering || (!video.paused && now - job.lastVideoAt <= 6000)) return;
  job.recovering = true;
  if (job.collecting) showResult({label:'other'});
  job.collecting = false;
  job.recognizer?.reset({waitForLowered:true});
  overlay.clear();
  say('멈춘 카메라 영상을 다시 연결하고 있어요.');
  // WebKit may stop presenting frames even while the capture track stays live.
  if (!video.paused) {
    video.srcObject = null;
    video.srcObject = job.stream;
  }
  video.play().catch(() => {
    if (session === job) stop('카메라 영상이 멈췄어요. 카메라를 다시 켜주세요.');
  });
}

async function start() {
  if (session) return;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    say('카메라를 사용하려면 HTTPS 주소를 Safari 또는 Chrome에서 열어주세요.');
    return;
  }
  const job = {controller:new AbortController(), lastFrameAt:0, collecting:false, stale:false};
  const {signal} = job.controller;
  session = job;
  pauseExamples();
  showResult(null);
  view.classList.add('is-on');
  camera.querySelector('span').textContent = '카메라 끄기';
  say('전면 카메라 사용을 허용해 주세요.');
  let stage = 'camera';
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio:false, video:{facingMode:{ideal:'user'}, width:{ideal:960}, height:{ideal:540}, frameRate:{ideal:24}}
    });
    if (signal.aborted) { stream.getTracks().forEach(track => track.stop()); return; }
    job.stream = stream;
    const track = stream.getVideoTracks()[0];
    track.addEventListener('ended', () => {
      if (session === job) stop('카메라 연결이 끊겼어요. 카메라를 다시 켜주세요.');
    }, {once:true});
    track.addEventListener('mute', () => {
      if (session !== job) return;
      overlay.clear();
      job.recognizer?.reset({waitForLowered:true});
      job.collecting = false;
      say('카메라에서 새 영상을 기다리고 있어요.');
    });
    track.addEventListener('unmute', () => {
      if (session === job && !document.hidden) video.play().catch(() => {});
    });
    video.srcObject = stream;
    video.hidden = false;
    await video.play();
    if (signal.aborted) return;
    job.mediaTime = video.currentTime;
    job.lastVideoAt = performance.now();
    job.timer = setInterval(() => watchPreview(job), 450);
    stage = 'model';
    say('카메라가 켜졌어요. 이 기기에서 인식 모델을 준비하고 있어요.');
    if (!weights) {
      const response = await fetch('./location-weights.json', {signal});
      if (!response.ok) throw Error('weights');
      const parsed = await response.json();
      if (signal.aborted) return;
      weights = parsed;
    }
    job.recognizer = createLiveRecognizer(weights);
    await startLiveTracker(video, {
      signal,
      onFrame:(time, features, observation) => acceptFrame(job, time, features, observation),
      onLag:() => {
        if (session !== job) return;
        overlay.clear();
        say('관절 인식이 늦어 다시 추적하고 있어요.');
      },
      onError:() => {
        if (session === job) stop('관절 인식을 시작하지 못했어요. 카메라를 다시 켜주세요.');
      }
    });
    if (session === job && !job.lastFrameAt) say('양손과 어깨가 화면에 들어오게 해주세요.');
  } catch (error) {
    if (signal.aborted) return;
    stop(stage === 'camera' ? cameraError(error) : '인식 모델을 열지 못했어요. 인터넷 연결을 확인한 뒤 카메라를 다시 켜주세요.');
  }
}
camera.addEventListener('click', () => {
  if (session) stop('카메라를 껐어요.', {finish:true});
  else void start();
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden) pauseExamples();
  if (document.hidden && session) stop('다시 연습하려면 카메라를 켜주세요.');
});
window.addEventListener('pagehide', () => {
  if (session) stop('다시 연습하려면 카메라를 켜주세요.');
});
