"use strict";
const element = (id) => document.getElementById(id);
const video = document.querySelector("video");
const statusLine = document.querySelector("output");
let recorder;
let timer;

function closeCamera() {
  clearInterval(timer);
  video.srcObject?.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
  element("start").disabled = element("stop").disabled = true;
  element("preview").disabled = false;
}

function offerDownload(blob, name, label) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.textContent = label;
  element("files").append(link);
}

element("preview").onclick = async () => {
  element("preview").disabled = true;
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    await video.play();
    element("start").disabled = false;
    element("stop").disabled = false;
    statusLine.textContent = "Provjerite kadar i potvrdite pristanak.";
  } catch (error) {
    closeCamera();
    statusLine.textContent = error.message;
  }
};

function stopSession() {
  if (recorder?.state === "recording") recorder.stop();
  closeCamera();
  statusLine.textContent = "Kamera je isključena.";
}

function showGuide(start, steps, cues) {
  let index = 0;
  let deadline = 0;
  function tick() {
    const elapsed = (performance.now() - start) / 1000;
    if (elapsed >= deadline) {
      if (index === steps.length) return stopSession();
      const step = steps[index++];
      deadline += step.seconds;
      cues.push({ text: step.text, start: elapsed });
    }
    statusLine.textContent = steps[index - 1].text + " · " + Math.ceil(deadline - elapsed) + " s";
  }
  tick();
  timer = setInterval(tick, 100);
}

element("start").onclick = () => {
  if (!element("consent").checked) {
    statusLine.textContent = "Prvo potvrdite pristanak.";
    return;
  }
  const steps = MotionGuide.plan(element("size").value, "bs").flatMap((step) =>
    step.prepareSeconds ? [{ text: step.prepareText, seconds: step.prepareSeconds }, step] : [step],
  );
  const chunks = [],
    cues = [];
  try {
    recorder = new MediaRecorder(video.srcObject);
    const session = recorder;
    const name = "motion-" + Date.now();
    session.ondataavailable = (event) => chunks.push(event.data);
    session.onstop = () => {
      const extension = session.mimeType.includes("mp4") ? "mp4" : "webm";
      offerDownload(new Blob(chunks, { type: session.mimeType }), name + "." + extension, "Video");
      offerDownload(
        new Blob([JSON.stringify(cues)], { type: "application/json" }),
        name + ".json",
        "Upute",
      );
      element("files").append(document.createElement("br"));
      closeCamera();
    };
    session.start(1000);
    element("start").disabled = true;
    showGuide(performance.now(), steps, cues);
  } catch (error) {
    closeCamera();
    statusLine.textContent = error.message;
  }
};
element("stop").onclick = stopSession;
element("consent").onchange = () => {
  if (!element("consent").checked) stopSession();
};
window.addEventListener("pagehide", stopSession);
