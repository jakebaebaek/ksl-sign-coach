import assert from 'node:assert/strict';
import {createLiveOverlay, packLandmarks} from '../dist/location-overlay.mjs';

const pose = Array.from({length:33});
pose[11] = {x:.25, y:.25, visibility:1};
pose[12] = {x:.75, y:.25, visibility:.2};
const hand = Array.from({length:21}, (_, i) => ({x:.1 + i / 100, y:.7}));
const points = packLandmarks({poseLandmarks:[pose], rightHandLandmarks:[hand]});
assert.equal(points.length,96);
assert.equal(points[0],.25);
assert.ok(Number.isNaN(points[2]));
assert.ok(Math.abs(points[54] - .1) < 1e-6, 'Tracked hand survives a missing opposite shoulder');
const arcs = [];
let clears = 0;
const ctx = { clearRect() { clears++; }, beginPath(){}, moveTo(){}, lineTo(){}, stroke(){}, fill(){},
  arc(x,y) { arcs.push([x,y]); } };
const canvas = {clientWidth:324, clientHeight:300, getContext() { return ctx; }, hidden:true};
const status = {textContent:'',hidden:true};
const overlay = createLiveOverlay(canvas, status);
overlay.draw({landmarks:points,width:1280,height:720});
assert.equal(status.textContent,'어깨 1/2 · 손 1/2');
assert.deepEqual([canvas.width,canvas.height],[960,540]);
assert.deepEqual(arcs[0],[240,135]); // CSS applies the same mirror and contain to video and canvas.
assert.equal(arcs.length,22);
const before = clears;
overlay.draw({landmarks:packLandmarks({}),width:720,height:1280});
assert.deepEqual([canvas.width,canvas.height],[540,960]);
assert.equal(arcs.length,22);
assert.ok(clears > before);
assert.equal(status.textContent,'어깨 0/2 · 손 0/2');
overlay.clear();
assert.equal(canvas.hidden,true);
assert.equal(status.hidden,true);
console.log('PASS: overlay uses image coordinates, preserves independent detections, resizes and clears.');
