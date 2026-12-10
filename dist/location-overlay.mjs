// Image-space points from the same Holistic result used by the classifier.
// Indices 0…5 are pose landmarks 11…16, and each hand contributes 21 points.
export function packLandmarks(result) {
  const points = new Float32Array(96).fill(NaN);
  const pose = result.poseLandmarks?.[0];
  function write(index, point) {
    if (Number.isFinite(point?.x) && Number.isFinite(point?.y)) {
      points[2 * index] = point.x;
      points[2 * index + 1] = point.y;
    }
  }
  for (let i = 0; i < 6; i++) {
    const point = pose?.[11 + i];
    if (point && (point.visibility == null || point.visibility >= 0.5)) write(i, point);
  }
  for (const [side, hand] of [result.leftHandLandmarks?.[0], result.rightHandLandmarks?.[0]].entries()) {
    if (hand?.length !== 21) continue;
    for (let i = 0; i < 21; i++) write(6 + side * 21 + i, hand[i]);
  }
  return points;
}

const arms = [[0,1], [0,2], [2,4], [1,3], [3,5]];
const fingers = [[0,1], [1,2], [2,3], [3,4], [0,5], [5,6], [6,7], [7,8],
  [5,9], [9,10], [10,11], [11,12], [9,13], [13,14], [14,15], [15,16],
  [13,17], [0,17], [17,18], [18,19], [19,20]];

export function createLiveOverlay(canvas, status) {
  const ctx = canvas.getContext('2d');
  function message(text) {
    if (status.textContent !== text) status.textContent = text;
    status.hidden = !text;
  }
  function clear(text = '') {
    ctx?.clearRect(0, 0, canvas.width, canvas.height);
    canvas.hidden = true;
    message(text);
  }
  function draw({ landmarks, width, height } = {}) {
    if (landmarks?.length !== 96 || !(width > 0 && height > 0)) {
      clear('관절 좌표를 기다리고 있어요.');
      return;
    }
    const scale = Math.min(1, 960 / Math.max(width, height));
    const w = Math.max(1, Math.round(width * scale));
    const h = Math.max(1, Math.round(height * scale));
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    canvas.hidden = false;
    ctx?.clearRect(0, 0, w, h);
    function visible(index) {
      const x = landmarks[2 * index], y = landmarks[2 * index + 1];
      return x >= 0 && x <= 1 && y >= 0 && y <= 1;
    }
    // Use screen-space line widths on both a portrait feed and a letterboxed one.
    const fit = Math.min(canvas.clientWidth / w, canvas.clientHeight / h) || 1;
    function drawPart(start, length, edges, color, radius) {
      const seen = [];
      for (let i = start; i < start + length; i++) if (visible(i)) seen.push(i);
      if (!ctx || seen.length === 0) return seen.length;
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (const [from, to] of edges) {
        const a = start + from, b = start + to;
        if (!visible(a) || !visible(b)) continue;
        ctx.moveTo(landmarks[a * 2] * w, landmarks[a * 2 + 1] * h);
        ctx.lineTo(landmarks[b * 2] * w, landmarks[b * 2 + 1] * h);
      }
      ctx.lineWidth = 3 / fit;
      ctx.strokeStyle = '#16372e';
      ctx.stroke();
      ctx.lineWidth = 1.4 / fit;
      ctx.strokeStyle = color;
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.beginPath();
      for (const i of seen) {
        const x = landmarks[i * 2] * w, y = landmarks[i * 2 + 1] * h;
        ctx.moveTo(x + radius / fit, y);
        ctx.arc(x, y, radius / fit, 0, 2 * Math.PI);
      }
      ctx.fill();
      ctx.strokeStyle = '#16372e';
      ctx.lineWidth = 0.8 / fit;
      ctx.stroke();
      return seen.length;
    }
    drawPart(0, 6, arms, '#ffe6a1', 2.7);
    const left = drawPart(6, 21, fingers, '#76ffe0', 1.9);
    const right = drawPart(27, 21, fingers, '#76ffe0', 1.9);
    const shoulders = Number(visible(0)) + Number(visible(1));
    const hands = Number(left > 0) + Number(right > 0);
    message(`어깨 ${shoulders}/2 · 손 ${hands}/2`);
  }
  return {draw, clear};
}
