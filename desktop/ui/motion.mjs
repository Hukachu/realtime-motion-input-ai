import { FilesetResolver, PoseLandmarker } from "/motion/vision/vision_bundle.mjs";

import { DynamicTCN } from "./predictor.mjs";
import {
  MotionInput,
  landmarkConfidence,
  DEFAULT_FRAME_REQUIREMENTS,
  processPose,
} from "./controller.mjs";

let session;

function draw(canvas, w, h, points) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  if (!points) return;
  const unit = Math.max(1, w / 640);
  const visible = points.map((p) => landmarkConfidence(p) >= 0.5);
  ctx.lineCap = "round";
  ctx.beginPath();
  for (const { start, end } of PoseLandmarker.POSE_CONNECTIONS) {
    if (!visible[start] || !visible[end]) continue;
    ctx.moveTo(points[start].x * w, points[start].y * h);
    ctx.lineTo(points[end].x * w, points[end].y * h);
  }
  ctx.lineWidth = 5 * unit;
  ctx.strokeStyle = "#052429ad";
  ctx.stroke();
  ctx.lineWidth = 2.5 * unit;
  ctx.strokeStyle = "#62fdda";
  ctx.stroke();
  ctx.fillStyle = "#ffed99";
  ctx.strokeStyle = "#13252f";
  ctx.lineWidth = 1.2 * unit;
  points.forEach((p, i) => {
    if (!visible[i]) return;
    ctx.beginPath();
    ctx.arc(p.x * w, p.y * h, (i < 11 ? 2 : 4) * unit, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  });
}

export function stopCamera() {
  const s = session;
  session = null;
  if (!s) return;
  clearInterval(s.timer);
  s.stream?.getTracks().forEach((t) => t.stop());
  s.video.srcObject = null;
  draw(s.canvas, s.canvas.width, s.canvas.height);
  s.tracker?.close();
}

export function recalibrate() {
  if (!session) return;
  session.readyAt = null;
  session.predictor?.reset();
  session.input.reset();
}

function run(s) {
  const { video, canvas, onFrame } = s;
  let lastTime = -1,
    lastFrame = performance.now(),
    since = lastFrame,
    count = 0,
    fps = 0;
  const schedule = () => {
    if (s !== session) return;
    if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(frame);
    else requestAnimationFrame(frame);
  };
  function frame(_, meta) {
    if (s !== session) return;
    const time = meta?.mediaTime ?? video.currentTime;
    if (video.readyState < 2 || time <= lastTime) return schedule();
    lastTime = time;
    const now = performance.now();
    try {
      const points = s.tracker.detectForVideo(video, now).landmarks?.[0];
      s.readyAt ??= now + 5000;
      const countdown = Math.max(0, Math.ceil((s.readyAt - now) / 1000));
      const full = [0, 11, 12, 23, 24, 25, 26, 27, 28, 31, 32].every((i) => {
        const p = points?.[i];
        return p && p.x > 0 && p.x < 1 && p.y > 0 && p.y < 1 && landmarkConfidence(p) >= 0.5;
      });
      const result = countdown
        ? { countdown, status: "Pripremite se za kalibraciju." }
        : processPose(s, full || s.predictor.extractor ? points : undefined, time, now / 1000);
      if (!countdown && !full && points && !s.predictor.extractor)
        result.status = "Move back until your full body is visible.";
      draw(canvas, video.videoWidth, video.videoHeight, points);
      lastFrame = performance.now();
      count++;
      if (lastFrame - since >= 1000) {
        fps = Math.round((count * 1000) / (lastFrame - since));
        count = 0;
        since = lastFrame;
      }
      onFrame({ ...result, fps });
    } catch (e) {
      s.fail(e.message);
      return;
    }
    schedule();
  }
  s.timer = setInterval(() => {
    if (session === s && performance.now() - lastFrame > 500) {
      draw(canvas, canvas.width, canvas.height);
      onFrame({ ...processPose(s), fps: 0, status: "Waiting for camera frames." });
    }
  }, 250);
  schedule();
}

export async function startCamera(video, canvas, onFrame) {
  stopCamera();
  const s = (session = {
    video,
    canvas,
    onFrame,
    confidence: landmarkConfidence,
    input: new MotionInput(DEFAULT_FRAME_REQUIREMENTS),
  });
  s.fail = (error) => {
    if (s !== session) return;
    stopCamera();
    onFrame({ ...processPose(s), calibrated: false, progress: 0, fps: 0, error });
  };
  try {
    const response = await fetch("/model.json");
    if (!response.ok) throw new Error("Motion model unavailable.");
    s.predictor = new DynamicTCN(await response.json());
    if (s !== session) return;
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    if (s !== session) return stream.getTracks().forEach((t) => t.stop());
    s.stream = stream;
    stream.getVideoTracks()[0].onended = () => s.fail("Camera disconnected.");
    video.srcObject = stream;
    await video.play();
    const vision = await FilesetResolver.forVisionTasks(
      new URL("/motion/vision/wasm", location.href).href,
    );
    if (s !== session) return;
    const make = (delegate) =>
      PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: "/motion/pose_landmarker_lite.task", delegate },
        runningMode: "VIDEO",
        numPoses: 1,
      });
    try {
      s.tracker = await make("GPU");
    } catch {
      if (s !== session) return;
      s.tracker = await make("CPU");
    }
    if (s !== session) return s.tracker.close();
    run(s);
  } catch (e) {
    if (s !== session) return;
    stopCamera();
    throw e;
  }
}

window.addEventListener("pagehide", stopCamera);
