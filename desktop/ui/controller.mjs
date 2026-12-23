// Brojimo samo različite kadrove. Promjena trake ima zaseban prag za povratak.
export const LANE_EDGES = Object.freeze([0, 0.38, 0.62, 1]);
export const LANE_HYSTERESIS = 0.035;
export const DEFAULT_FRAME_REQUIREMENTS = Object.freeze({ jump: 2, run: 3, crouch: 7 });
export const MAX_FRAME_REQUIREMENT = 15;
export function normalizeFrameRequirements(values = {}) {
  return Object.fromEntries(
    Object.entries(DEFAULT_FRAME_REQUIREMENTS).map(([action, fallback]) => {
      const value = values?.[action];
      return [
        action,
        Number.isInteger(value) && value >= 1 && value <= MAX_FRAME_REQUIREMENT ? value : fallback,
      ];
    }),
  );
}

export function landmarkConfidence(point) {
  if (!Number.isFinite(point?.visibility)) return 0;
  if (
    (Number.isFinite(point.x) && (point.x < 0 || point.x > 1)) ||
    (Number.isFinite(point.y) && (point.y < 0 || point.y > 1))
  )
    return 0;
  return point.visibility;
}

export class LaneTracker {
  constructor() {
    this.reset();
  }
  reset() {
    this.lane = null;
    this.x = null;
    this.y = null;
    this.pair = null;
  }
  observe(points, now = performance.now() / 1000) {
    const hips = [points?.[23], points?.[24]];
    const valid = (p) =>
      landmarkConfidence(p) >= 0.5 && Number.isFinite(p?.x) && Number.isFinite(p?.y);
    const shoulders = [points?.[11], points?.[12]];
    const span = shoulders.every(valid)
      ? Math.hypot(shoulders[0].x - shoulders[1].x, shoulders[0].y - shoulders[1].y)
      : null;
    let center;
    if (hips.every(valid)) {
      this.pair = {
        dx: hips[1].x - hips[0].x,
        dy: hips[1].y - hips[0].y,
        span: span && span > 0.01 ? span : null,
        time: now,
      };
      center = { x: (hips[0].x + hips[1].x) / 2, y: (hips[0].y + hips[1].y) / 2 };
    } else if (
      hips.some(valid) &&
      this.pair &&
      ((span && span > 0.01 && this.pair.span) || now - this.pair.time <= 0.35)
    ) {
      const ratio =
        span && this.pair.span ? Math.max(0.65, Math.min(1.5, span / this.pair.span)) : 1;
      const index = valid(hips[0]) ? 0 : 1,
        sign = index === 0 ? 1 : -1;
      center = {
        x: hips[index].x + (sign * this.pair.dx * ratio) / 2,
        y: hips[index].y + (sign * this.pair.dy * ratio) / 2,
      };
    } else {
      this.reset();
      return null;
    }
    // Landmarks use source coordinates, while the user sees the mirrored image.
    this.x = Math.max(0, Math.min(1, 1 - center.x));
    this.y = Math.max(0, Math.min(1, center.y));
    const proposed = this.x < LANE_EDGES[1] ? 0 : this.x < LANE_EDGES[2] ? 1 : 2;
    if (this.lane === null) this.lane = proposed;
    else if (proposed > this.lane && this.x >= LANE_EDGES[this.lane + 1] + LANE_HYSTERESIS)
      this.lane = proposed;
    else if (proposed < this.lane && this.x <= LANE_EDGES[this.lane] - LANE_HYSTERESIS)
      this.lane = proposed;
    return this.lane;
  }
}

// Count model labels on distinct camera frames. Geometry is used only for lanes.
export class PredictionStreaks {
  constructor(requirements = DEFAULT_FRAME_REQUIREMENTS) {
    this.requirements = normalizeFrameRequirements(requirements);
    this.reset();
  }
  reset() {
    this.lastFrame = null;
    this.run = 0;
    this.jump = 0;
    this.crouch = 0;
    this.jumpHeld = false;
    this.jumpAccepted = false;
  }
  clearStreaks() {
    this.run = 0;
    this.jump = 0;
    this.crouch = 0;
  }
  interrupt() {
    this.clearStreaks();
    this.lastFrame = null;
    this.jumpHeld = true;
    this.jumpAccepted = false;
  }
  observe(raw, frame) {
    if (!raw || !Number.isFinite(frame)) {
      this.interrupt();
      return null;
    }
    if (this.lastFrame !== null && frame <= this.lastFrame) return null;
    this.lastFrame = frame;
    this.run = raw.locomotion === "run" ? this.run + 1 : 0;
    this.jump = raw.maneuver === "jump" ? this.jump + 1 : 0;
    this.crouch = raw.maneuver === "crouch" ? this.crouch + 1 : 0;
    if (raw.maneuver !== "jump") {
      this.jumpHeld = false;
      this.jumpAccepted = false;
    }
    const jumpStarted = this.jump === this.requirements.jump && !this.jumpHeld;
    if (jumpStarted) {
      this.jumpHeld = true;
      this.jumpAccepted = true;
    }
    return {
      locomotion: this.run >= this.requirements.run ? "run" : "idle",
      maneuver: this.jumpAccepted
        ? "jump"
        : this.crouch >= this.requirements.crouch
          ? "crouch"
          : "none",
      jumpStarted,
    };
  }
}

export class MotionInput {
  constructor(requirements) {
    this.lanes = new LaneTracker();
    this.streaks = new PredictionStreaks(requirements);
    this.clearActions();
  }
  clearActions() {
    this.posture = "none";
    this.until = 0;
    this.slideStart = 0;
    this.crouchRelease = null;
    this.slideLocked = false;
    this.lastRun = -Infinity;
    this.runUntil = -Infinity;
    this.lastLane = null;
    this.positions = [];
    this.lastLateral = -Infinity;
    this.jumpBlocked = false;
    this.jumpRelease = null;
  }
  reset() {
    this.clearActions();
    this.lanes.reset();
    this.streaks.reset();
  }
  lost() {
    this.clearActions();
    this.lanes.reset();
    this.streaks.interrupt();
    return [0, false, false, false];
  }
  observe(points, actions, frame, now) {
    if (!Number.isFinite(now))
      return { input: this.lost(), applied: null, lane: null, posture: "none" };
    const lane = this.lanes.observe(points, now);
    const raw =
      actions?.locomotion && actions?.maneuver
        ? { locomotion: actions.locomotion.label, maneuver: actions.maneuver.label }
        : null;
    if (lane === null || !raw)
      return { input: this.lost(), applied: null, lane: null, posture: "none" };
    const applied = this.streaks.observe(raw, frame);
    if (!applied) return null;

    // Suppress jumps during a lane change or recent lateral movement.
    this.positions.push({ x: this.lanes.x, now });
    while (this.positions.length > 1 && now - this.positions[0].now > 0.25) this.positions.shift();
    const xs = this.positions.map((p) => p.x);
    if (
      (this.lastLane !== null && lane !== this.lastLane) ||
      Math.max(...xs) - Math.min(...xs) >= 0.06
    )
      this.lastLateral = now;
    this.lastLane = lane;
    const lateral = now - this.lastLateral < 0.35;
    // Bočni korak može nakratko podići kukove. Sačekaj prekid signala prije novog skoka.
    if (raw.maneuver === "jump" && lateral) {
      this.jumpBlocked = true;
      this.jumpRelease = null;
    } else if (raw.maneuver !== "jump") {
      if (this.jumpRelease === null) this.jumpRelease = now;
      if (now - this.jumpRelease >= 0.15) this.jumpBlocked = false;
    } else this.jumpRelease = null;

    if (this.posture === "jump" && now >= this.until) this.posture = "none";
    if (raw.maneuver === "crouch") this.crouchRelease = null;
    else if (this.crouchRelease === null) this.crouchRelease = now;
    const released = this.crouchRelease !== null && now - this.crouchRelease >= 0.15;
    if (released) this.slideLocked = false;
    if (this.posture === "crouch") {
      if (now >= this.slideStart + 2) {
        this.posture = "none";
        this.slideLocked = !released;
      } else if (now >= this.slideStart + 0.5 && released) this.posture = "none";
    }
    let jumpStarted = false;
    if (
      this.posture === "none" &&
      !this.slideLocked &&
      applied.jumpStarted &&
      !lateral &&
      !this.jumpBlocked
    ) {
      this.posture = "jump";
      this.until = now + 1;
      jumpStarted = true;
    } else if (this.posture === "none" && !this.slideLocked && applied.maneuver === "crouch") {
      this.posture = "crouch";
      this.slideStart = now;
    }
    // Extend only an already confirmed run across brief classifier flicker.
    if (applied.locomotion === "run" || (raw.locomotion === "run" && now < this.runUntil)) {
      this.lastRun = now;
      this.runUntil = now + 0.18;
    }
    // Start bridging as the hips move, before the lane boundary. Side steps alone
    // cannot keep renewing this window or start a run from rest.
    if (lateral && now - this.lastRun < 0.85)
      this.runUntil = Math.max(this.runUntil, this.lastRun + 0.85);
    if (this.posture !== "none" || this.slideLocked) this.lastRun = this.runUntil = -Infinity;
    return {
      input: [lane - 1, now < this.runUntil, this.posture === "crouch", jumpStarted],
      applied,
      lane,
      posture: this.posture,
    };
  }
}

// Match the phone's 17-joint mask and use camera time for causal resampling.
const joints = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];

export function processPose({ predictor, input, video, confidence }, points, time, now) {
  let data, result;
  if (points) {
    const rows = Array.from({ length: 33 }, () => [0, 0, 0, 0]);
    for (const i of joints) {
      const p = points[i];
      if (p && [p.x, p.y, p.z].every(Number.isFinite)) rows[i] = [p.x, p.y, p.z, confidence(p)];
    }
    data = predictor.update(rows, time, video.videoWidth, video.videoHeight);
    result = input.observe(points, data.tracking ? data.actions : null, time, now);
  } else {
    input.lost();
    if (!predictor.extractor) predictor.reset();
  }
  const calibrated = !!predictor.extractor;
  return {
    calibrated,
    tracking: result?.lane != null && !!data?.tracking,
    progress: calibrated
      ? 1
      : predictor.neutralStart == null
        ? 0
        : Math.min(0.99, (time - predictor.neutralStart) / 2),
    status: data?.status ?? "No person detected.",
    partial: !!data?.partial,
    raw: data?.actions ?? null,
    inferenceMs: data?.inference_ms ?? 0,
    controller: {
      lane: result?.lane ?? null,
      running: !!result?.input[1],
      posture: result?.posture ?? "none",
      jumpStarted: !!result?.input[3],
    },
  };
}
