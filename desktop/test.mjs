import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  processPose,
  MotionInput,
  landmarkConfidence,
  DEFAULT_FRAME_REQUIREMENTS,
} from "./ui/controller.mjs";
import { DynamicTCN, ScaleAdapter, scaleMeasurements } from "./ui/predictor.mjs";

const model = JSON.parse(
  readFileSync(process.argv[2] || new URL("../local/model.json", import.meta.url)),
);
const pose = (x) =>
  Array.from({ length: 33 }, (_, i) => ({
    x: x + (i % 2 ? 0.04 : -0.04),
    y: i === 0 ? 0.1 : i <= 12 ? 0.2 : i <= 24 ? 0.5 : i <= 26 ? 0.7 : 0.9,
    z: 0,
    visibility: 1,
  }));

test("Dynamic ensemble warms up, emits probabilities and controls mirrored lanes", () => {
  const s = {
    predictor: new DynamicTCN(model),
    input: new MotionInput(DEFAULT_FRAME_REQUIREMENTS),
    confidence: landmarkConfidence,
    video: { videoWidth: 640, videoHeight: 480 },
  };
  const frame = (i, x = 0.5) => processPose(s, pose(x), i / 30, i / 30);
  for (let i = 0; i < 60; i++) assert.equal(frame(i).raw, null);
  assert.equal(frame(60).calibrated, true);
  for (let i = 61; i < 80; i++) frame(i);
  const f = frame(80);
  assert.equal(f.tracking, true);
  assert.equal(f.controller.lane, 1);
  for (const head of Object.values(f.raw)) {
    assert.equal(head.probabilities[head.label], head.confidence);
    assert.ok(Math.abs(Object.values(head.probabilities).reduce((a, b) => a + b) - 1) < 1e-5);
  }
  assert.equal(frame(81, 0.8).controller.lane, 0);
  assert.equal(frame(82, 0.2).controller.lane, 2);
  assert.deepEqual(processPose(s).controller, {
    lane: null,
    running: false,
    posture: "none",
    jumpStarted: false,
  });
  s.predictor.reset();
  s.input.reset();
  assert.equal(frame(83).progress, 0);
});

const samplePose = (factor = 1) =>
  Array.from({ length: 33 }, (_, i) => {
    const x = i === 11 || i === 23 ? 0.4 : 0.6;
    const y = i === 11 || i === 12 ? 0.2 : i === 23 || i === 24 ? 0.5 : 0.8;
    return [x * factor, y * factor, 0, 1];
  });

test("dynamic scale uses bounded causal EMA and holds on missing measurements", () => {
  const adapter = new ScaleAdapter([samplePose(), samplePose()], 640, 480);
  assert.deepEqual(scaleMeasurements(samplePose(), 640, 480), [144, 128, 128]);
  assert.ok(Math.abs(adapter.update(samplePose(0.1)) - 0.9875) < 1e-8);
  const missing = samplePose();
  missing[11][3] = 0;
  const before = adapter.ratio;
  assert.equal(adapter.update(missing), before);
});

test("dynamic predictor calibrates, samples and recalibrates", () => {
  const predictor = new DynamicTCN(model);
  for (let i = 0; i <= 60; i++) predictor.update(samplePose(), i / 30, 640, 480);
  assert.ok(predictor.adapter);
  predictor.update(samplePose(1.1), 61 / 30, 640, 480);
  assert.ok(predictor.adapter.ratio > 1);
  predictor.reset();
  assert.equal(predictor.update(samplePose(), 3, 640, 480).calibrated, false);
});

test("One continuous jump produces one take-off command", () => {
  const input = new MotionInput(DEFAULT_FRAME_REQUIREMENTS);
  const actions = { locomotion: { label: "idle" }, maneuver: { label: "jump" } };
  const pulses = Array.from(
    { length: 40 },
    (_, frame) => input.observe(pose(0.5), actions, frame, frame / 30).input[3],
  );
  assert.equal(pulses.filter(Boolean).length, 1);
  assert.equal(pulses.indexOf(true), DEFAULT_FRAME_REQUIREMENTS.jump - 1);
});
