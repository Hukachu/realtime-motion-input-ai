// Local, causal inference for the frozen reference ensemble.
const JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
const CRITICAL = [11, 12, 23, 24, 25, 26, 27, 28];
const ANGLES = [
  [23, 25, 27],
  [24, 26, 28],
  [11, 23, 25],
  [12, 24, 26],
];
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const confident = (point) =>
  point != null && point.length >= 4 && Array.from(point).every(Number.isFinite) && point[3] >= 0.5;
const visible = (frame) => CRITICAL.every((index) => confident(frame[index]));
const copyFrame = (frame) => frame.map((point) => Float32Array.from(point));

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function imagePoints(frame, width, height) {
  return frame.map((point) =>
    Float32Array.of(point[0] * width, point[1] * height, point[2] * width),
  );
}

function midpoint(a, b) {
  return Float32Array.from(a, (value, index) => (value + b[index]) / 2);
}

function calibrate(frames, width, height) {
  const roots = [],
    scales = [],
    floors = [];
  for (const frame of frames) {
    if (!visible(frame) || !frame.every((point) => Array.from(point).every(Number.isFinite)))
      continue;
    const points = imagePoints(frame, width, height);
    const root = midpoint(points[23], points[24]);
    const shoulder = midpoint(points[11], points[12]);
    roots.push(root);
    scales.push(Math.hypot(shoulder[0] - root[0], shoulder[1] - root[1]));
    floors.push((points[27][1] + points[28][1]) / 2);
  }
  if (roots.length < 10) throw new Error("Insufficient neutral calibration frames");
  const result = {
    rootX: median(roots.map((root) => root[0])),
    rootY: median(roots.map((root) => root[1])),
    scale: median(scales),
    ankleY: median(floors),
  };
  if (result.scale < 1) throw new Error("Calibration body scale is too small");
  return result;
}

class PartialFeatures {
  constructor(calibration, width, height) {
    this.calibration = calibration;
    this.width = width;
    this.height = height;
    this.previous = null;
    this.previousRoot = null;
    this.previousMask = null;
    this.previousTime = null;
    this.hipOffset = null;
    this.shoulderSpan = null;
    this.pairTime = null;
    this.lastMissing = null;
  }

  span(frame) {
    if (!confident(frame[11]) || !confident(frame[12])) return null;
    const length = Math.hypot(
      (frame[11][0] - frame[12][0]) * this.width,
      (frame[11][1] - frame[12][1]) * this.height,
    );
    return length >= 3 ? length : null;
  }

  canUse(frame, time) {
    const mask = frame.map(confident);
    if (!(mask[11] || mask[12]) || !(mask[23] || mask[24])) return false;
    if (
      [11, 12, 23, 24, 25, 26, 27, 28].filter((index) => mask[index]).length < 4 ||
      ![25, 26, 27, 28].some((index) => mask[index])
    )
      return false;
    if (mask[23] && mask[24]) return true;
    return (
      this.hipOffset !== null &&
      ((this.span(frame) !== null && this.shoulderSpan !== null) || time - this.pairTime <= 0.35)
    );
  }

  rememberPair(frame, time) {
    if (!confident(frame[23]) || !confident(frame[24])) return;
    this.hipOffset = Float32Array.from(
      frame[24].slice(0, 3),
      (value, index) => value - frame[23][index],
    );
    this.shoulderSpan = this.span(frame);
    this.pairTime = time;
  }

  clearTransitionVelocity(features) {
    features.fill(0, JOINTS.length * 4, JOINTS.length * 7);
    features.fill(0, JOINTS.length * 7 + 2, JOINTS.length * 7 + 4);
  }

  step(frame, time) {
    if (!this.canUse(frame, time)) throw new Error("Insufficient pose anchors");
    const bothHips = confident(frame[23]) && confident(frame[24]);
    let missing = null;
    if (bothHips) {
      this.rememberPair(frame, time);
    } else {
      missing = confident(frame[23]) ? 24 : 23;
      const span = this.span(frame);
      const ratio =
        span !== null && this.shoulderSpan !== null
          ? clamp(span / this.shoulderSpan, 0.65, 1.5)
          : 1;
      const reconstructed = copyFrame(frame);
      for (let axis = 0; axis < 3; axis++) {
        reconstructed[missing][axis] =
          missing === 24
            ? frame[23][axis] + this.hipOffset[axis] * ratio
            : frame[24][axis] - this.hipOffset[axis] * ratio;
      }
      reconstructed[missing][3] = 0.5;
      frame = reconstructed;
    }
    const features = this.geometry(frame, time);
    if (missing !== null) {
      const joint = JOINTS.indexOf(missing),
        count = JOINTS.length;
      features.fill(0, joint * 3, joint * 3 + 3);
      features[count * 3 + joint] = 0;
      features.fill(0, count * 4 + joint * 3, count * 4 + joint * 3 + 3);
      this.previousMask[joint] = false;
      [23, 24, 23, 24].forEach((hip, index) => {
        if (hip === missing) features[count * 7 + 6 + index] = 0;
      });
      features[features.length - 1] = 0;
      if (this.lastMissing !== missing) this.clearTransitionVelocity(features);
    } else if (this.lastMissing !== null) {
      this.clearTransitionVelocity(features);
    }
    this.lastMissing = missing;
    return features;
  }

  geometry(frame, time) {
    const dt = this.previousTime === null ? 0 : time - this.previousTime;
    if (this.previousTime !== null && dt <= 0) throw new Error("Timestamps must increase");
    if (dt > 0.15) this.previous = null;
    const points = imagePoints(frame, this.width, this.height);
    const mask = frame.map(confident);
    const root = midpoint(points[23], points[24]);
    const selected = JOINTS.map((index) => mask[index]);
    const scale = this.calibration.scale;
    const local = JOINTS.map((index, joint) =>
      Float32Array.from(points[index], (value, axis) =>
        selected[joint] ? (value - root[axis]) / scale : 0,
      ),
    );
    const count = JOINTS.length;
    const features = new Float32Array(count * 7 + 12);
    for (let joint = 0; joint < count; joint++) {
      features.set(local[joint], joint * 3);
      features[count * 3 + joint] = selected[joint] ? clamp(frame[JOINTS[joint]][3], 0, 1) : 0;
      if (this.previous && dt > 0 && selected[joint] && this.previousMask[joint]) {
        for (let axis = 0; axis < 3; axis++) {
          features[count * 4 + joint * 3 + axis] = clamp(
            (local[joint][axis] - this.previous[joint][axis]) / dt,
            -20,
            20,
          );
        }
      }
    }
    const global = count * 7;
    features[global] = (root[0] - this.calibration.rootX) / scale;
    features[global + 1] = (root[1] - this.calibration.rootY) / scale;
    if (this.previous && this.previousRoot && dt > 0) {
      for (let axis = 0; axis < 2; axis++) {
        features[global + 2 + axis] = (root[axis] - this.previousRoot[axis]) / (dt * scale);
      }
    }
    [27, 28].forEach((ankle, index) => {
      if (mask[ankle])
        features[global + 4 + index] = (this.calibration.ankleY - points[ankle][1]) / scale;
    });
    ANGLES.forEach(([a, b, c], index) => {
      if (!mask[a] || !mask[b] || !mask[c]) return;
      const ux = points[a][0] - points[b][0],
        uy = points[a][1] - points[b][1];
      const vx = points[c][0] - points[b][0],
        vy = points[c][1] - points[b][1];
      features[global + 6 + index] =
        (ux * vx + uy * vy) / Math.max(Math.hypot(ux, uy) * Math.hypot(vx, vy), 1e-6);
    });
    features[global + 10] = Math.min(dt, 1);
    features[global + 11] = CRITICAL.every((index) => mask[index]) ? 1 : 0;
    for (let i = 0; i < features.length; i++) features[i] = clamp(features[i], -20, 20);
    this.previous = local;
    this.previousRoot = root;
    this.previousMask = selected;
    this.previousTime = time;
    return features;
  }
}

class TemporalMember {
  constructor(member) {
    const { input_dim: inputDim, channels } = member.config;
    this.inputDim = inputDim;
    this.channels = channels;
    this.weights = Object.fromEntries(
      Object.entries(member.weights).map(([name, values]) => [name, Float32Array.from(values)]),
    );
  }

  encode(sequence) {
    const channels = this.channels,
      weights = this.weights;
    const projection = (input) => {
      const output = new Float32Array(channels);
      for (let out = 0; out < channels; out++) {
        let sum = weights["projection.bias"][out];
        for (let i = 0; i < this.inputDim; i++)
          sum += weights["projection.weight"][out * this.inputDim + i] * input[i];
        output[out] = Math.max(0, sum);
      }
      return output;
    };
    const cache = Array.from({ length: 4 }, () => new Map());
    const dilations = [1, 2, 4];
    const evaluate = (depth, time) => {
      if (time < 0) return null;
      if (cache[depth].has(time)) return cache[depth].get(time);
      if (depth === 0) {
        const output = projection(sequence[time]);
        cache[depth].set(time, output);
        return output;
      }
      const layer = depth - 1,
        dilation = dilations[layer];
      const kernel = weights["encoder." + layer + ".conv.weight"];
      const bias = weights["encoder." + layer + ".conv.bias"];
      const sources = [2, 1, 0].map((offset) => evaluate(depth - 1, time - offset * dilation));
      const output = new Float32Array(channels);
      for (let out = 0; out < channels; out++) {
        let sum = bias[out];
        for (let input = 0; input < channels; input++) {
          for (let k = 0; k < 3; k++) {
            if (sources[k]) sum += kernel[(out * channels + input) * 3 + k] * sources[k][input];
          }
        }
        output[out] = sources[2][out] + Math.max(0, Math.fround(sum));
      }
      cache[depth].set(time, output);
      return output;
    };
    return evaluate(3, sequence.length - 1);
  }

  logits(sequence, masked) {
    const full = this.encode(sequence),
      legs = this.encode(masked);
    const result = {};
    for (const [head, encoded] of [
      ["locomotion", legs],
      ["maneuver", full],
    ]) {
      const bias = this.weights[head + ".bias"],
        weight = this.weights[head + ".weight"];
      result[head] = Float32Array.from(bias, (value, out) => {
        let sum = value;
        for (let i = 0; i < this.channels; i++) sum += weight[out * this.channels + i] * encoded[i];
        return sum;
      });
    }
    return result;
  }
}

function softmax(logits, labels) {
  const maximum = Math.max(...logits);
  const exponentials = Array.from(logits, (value) => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  const probabilities = Object.fromEntries(
    labels.map((label, i) => [label, exponentials[i] / total]),
  );
  const label = labels.reduce((best, current) =>
    probabilities[current] > probabilities[best] ? current : best,
  );
  return { label, confidence: probabilities[label], probabilities };
}

// Coordinates are measured in image pixels, matching the reference calibration.
export function scaleMeasurements(frame, width, height) {
  const valid = (i) =>
    frame[i]?.length >= 4 && Array.from(frame[i]).every(Number.isFinite) && frame[i][3] >= 0.5;
  const midpoint = (a, b) =>
    valid(a) && valid(b)
      ? [((frame[a][0] + frame[b][0]) * width) / 2, ((frame[a][1] + frame[b][1]) * height) / 2]
      : null;
  const distance = (a, b) => (a && b ? Math.hypot(a[0] - b[0], a[1] - b[1]) : null);
  const point = (i) => (valid(i) ? [frame[i][0] * width, frame[i][1] * height] : null);
  const values = [distance(midpoint(11, 12), midpoint(23, 24))];
  values.push(distance(point(11), point(12)), distance(point(23), point(24)));
  return values.map((value) => (value !== null && value >= 1 ? value : null));
}

export class ScaleAdapter {
  constructor(frames, width, height) {
    this.width = width;
    this.height = height;
    const measurements = frames.map((frame) => scaleMeasurements(frame, width, height));
    this.reference = Array.from({ length: 3 }, (_, i) => {
      const valid = measurements.map((row) => row[i]).filter((value) => value !== null);
      if (!valid.length) throw new Error("Insufficient neutral scale measurements");
      return median(valid);
    });
    this.ratio = 1;
  }

  update(frame) {
    const measurements = scaleMeasurements(frame, this.width, this.height);
    if (measurements.some((value) => value === null)) return this.ratio;
    const raw = Math.max(
      0.75,
      Math.min(1.3, median(measurements.map((v, i) => v / this.reference[i]))),
    );
    this.ratio += 0.05 * (raw - this.ratio);
    return this.ratio;
  }
}

export class DynamicTCN {
  constructor(model) {
    if (
      model.format !== "motion-reference-tcn-js-v1" ||
      model.mean.length !== JOINTS.length * 7 + 12 ||
      model.window !== 16 ||
      model.sample_hz !== 30
    )
      throw new Error("Unsupported reference model");
    this.model = model;
    this.members = model.members.map((member) => new TemporalMember(member));
    this.mean = Float32Array.from(model.mean);
    this.scale = Float32Array.from(model.scale);
    this.reset();
  }

  reset() {
    this.neutral = [];
    this.neutralStart = null;
    this.extractor = null;
    this.adapter = null;
    this.history = [];
    this.previous = null;
    this.lastReceived = null;
  }

  result(status, full, actions = null, elapsed = null) {
    return {
      status,
      tracking: actions !== null,
      partial: !full,
      calibrated: this.extractor !== null,
      actions,
      inference_ms: elapsed,
      model: "reference-tcn-ensemble",
    };
  }

  update(landmarks, timestamp, width, height) {
    if (
      !Array.isArray(landmarks) ||
      landmarks.length !== 33 ||
      !Number.isFinite(timestamp) ||
      !(width > 0 && height > 0)
    )
      throw new Error("Invalid pose frame");
    if (this.lastReceived !== null && timestamp <= this.lastReceived) this.reset();
    this.lastReceived = timestamp;
    const frame = copyFrame(landmarks),
      full = visible(frame);
    if (this.extractor && (width !== this.extractor.width || height !== this.extractor.height))
      this.reset();
    if (!this.extractor) {
      if (!full) {
        this.neutral = [];
        this.neutralStart = null;
        return this.result("Move back until your full body is visible.", full);
      }
      if (this.neutralStart === null) this.neutralStart = timestamp;
      this.neutral.push(frame);
      if (timestamp - this.neutralStart < 2 || this.neutral.length < 10) {
        return this.result("Stand upright and still for two seconds.", full);
      }
      this.extractor = new PartialFeatures(calibrate(this.neutral, width, height), width, height);
      // Sačuvaj početnu skalu. Množenje već prilagođene skale bi nagomilavalo grešku.
      this.neutralScale = this.extractor.calibration.scale;
      this.adapter = new ScaleAdapter(this.neutral, width, height);
      this.extractor.rememberPair(frame, timestamp);
      this.neutral = [];
      this.sampleIndex = 0;
      this.sampleStart = timestamp;
      this.previous = [frame, timestamp];
      return this.result("Calibrated. Preparing the causal window.", full);
    }
    if (!this.extractor.canUse(frame, timestamp)) {
      this.history = [];
      this.previous = null;
      this.extractor = new PartialFeatures(this.extractor.calibration, width, height);
      return this.result("Tracking lost. Show a shoulder, hip and leg to resume.", full);
    }
    if (this.previous && timestamp - this.previous[1] > 0.15) {
      this.history = [];
      this.previous = null;
      this.extractor = new PartialFeatures(this.extractor.calibration, width, height);
      if (!this.extractor.canUse(frame, timestamp)) {
        return this.result("Tracking lost. Show both hips to reacquire.", full);
      }
    }
    if (!this.previous) {
      this.sampleIndex = 0;
      this.sampleStart = timestamp;
      this.previous = [frame, timestamp];
    }
    const period = 1 / this.model.sample_hz;
    while (this.sampleStart + this.sampleIndex * period <= timestamp) {
      const sampleTime = this.sampleStart + this.sampleIndex * period;
      const sample = sampleTime === timestamp ? frame : this.previous[0];
      this.extractor.calibration.scale = this.neutralScale * this.adapter.update(sample);
      this.history.push(this.extractor.step(sample, sampleTime));
      if (this.history.length > this.model.window) this.history.shift();
      this.sampleIndex++;
    }
    this.previous = [frame, timestamp];
    if (this.history.length < this.model.window)
      return this.result("Preparing the causal window.", full);
    const start = globalThis.performance ? performance.now() : Date.now();
    const sequence = this.history.map((features) =>
      Float32Array.from(features, (value, index) =>
        clamp(Math.fround(Math.fround(value - this.mean[index]) / this.scale[index]), -10, 10),
      ),
    );
    const masked = sequence.map((features) =>
      Float32Array.from(features, (value, index) => value * this.model.leg_mask[index]),
    );
    // Prosjek računamo prije softmaxa, kao u Python evaluaciji.
    const outputs = this.members.map((member) => member.logits(sequence, masked));
    const actions = {};
    for (const head of ["locomotion", "maneuver"]) {
      const labels = this.model.labels[head];
      const average = Float32Array.from(
        labels,
        (_, index) =>
          outputs.reduce((sum, output) => sum + output[head][index], 0) / outputs.length,
      );
      actions[head] = softmax(average, labels);
    }
    const elapsed = (globalThis.performance ? performance.now() : Date.now()) - start;
    return this.result(
      full ? "Live raw ensemble predictions." : "Live partial tracking.",
      full,
      actions,
      elapsed,
    );
  }
}
