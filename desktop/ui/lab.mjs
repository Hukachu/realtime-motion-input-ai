import { startCamera, stopCamera, recalibrate } from "./motion.mjs";
const $ = (selector) => document.querySelector(selector);
$("#help").onclick = () => $("#guide").showModal();
const heads = { locomotion: ["idle", "run"], maneuver: ["none", "jump", "crouch"] };
const lanes = ["Lijeva", "Srednja", "Desna"];
const names = {
  locomotion: "Kretanje",
  maneuver: "Radnja",
  idle: "Mirovanje",
  run: "Trčanje",
  none: "Bez radnje",
  jump: "Skok",
  crouch: "Čučanj",
};
const toggle = $("#toggle");
let pending,
  active = false,
  previous;
for (const [head, labels] of Object.entries(heads)) {
  $("#bars").insertAdjacentHTML("beforeend", '<div class="caption">' + names[head] + "</div>");
  for (const label of labels)
    $("#bars").insertAdjacentHTML(
      "beforeend",
      '<div class="meter" id="m-' +
        label +
        '">' +
        names[label] +
        "<div><i></i></div><span>—</span></div>",
    );
}
function log(action) {
  const events = $("#events");
  if (!events.children.length) events.replaceChildren();
  const line = document.createElement("div");
  line.textContent = new Date().toTimeString().slice(0, 8);
  const name = document.createElement("b");
  name.textContent = action;
  line.append(name);
  events.prepend(line);
  if (events.children.length > 30) events.lastChild.remove();
}
function render(data) {
  $("#status").textContent =
    {
      "Calibrated. Preparing the causal window.":
        "Kalibracija je završena. Prikupljaju se prvi kadrovi…",
      "Preparing the causal window.": "Prikupljaju se kadrovi za sljedeće predviđanje…",
      "Live raw ensemble predictions.": "Praćenje je aktivno.",
      "Live partial tracking.": "Vidljiv je samo dio tijela.",
      "Move back until your full body is visible.": "Odmaknite se dok se ne vidi cijelo tijelo.",
      "Stand upright and still for two seconds.": "Stanite uspravno i mirujte dvije sekunde.",
      "Tracking lost. Show a shoulder, hip and leg to resume.":
        "Praćenje je prekinuto. U kadru se moraju vidjeti rame, kuk i noga.",
      "Tracking lost. Show both hips to reacquire.":
        "Praćenje je prekinuto. Oba kuka moraju biti u kadru.",
      "No person detected.": "U kadru nema prepoznate osobe.",
      "Waiting for camera frames.": "Čeka se slika s kamere.",
    }[data.status] || data.status;
  $("progress").value = data.progress || 0;
  $("#stats").textContent = active
    ? (data.fps || 0) +
      " sl/s" +
      (data.raw ? " · TCN " + Number(data.inferenceMs).toFixed(1).replace(".", ",") + " ms" : "")
    : "Isključena";
  for (const [head, labels] of Object.entries(heads)) {
    for (const label of labels) {
      const row = $("#m-" + label);
      const p = data.raw?.[head]?.probabilities[label];
      row.querySelector("i").style.transform = "scaleX(" + (p || 0) + ")";
      row.querySelector("span").textContent = p == null ? "—" : Math.round(p * 100) + "%";
      row.classList.toggle("winner", data.raw?.[head]?.label === label);
    }
  }
  const c = data.tracking ? data.controller : null;
  $("#lane").textContent = lanes[c?.lane] || "—";
  $("#move").textContent = c ? (c.running ? names.run : names.idle) : "—";
  $("#pose").textContent = names[c?.posture] || "—";
  if (c) {
    if (previous?.lane !== c.lane) log("Staza · " + lanes[c.lane]);
    if (c.running !== !!previous?.running) log(c.running ? names.run : "Kraj trčanja");
    if (c.jumpStarted) log(names.jump);
    if (c.posture === "crouch" && previous?.posture !== "crouch") log(names.crouch);
  } else if (previous) log("Praćenje je pauzirano");
  previous = c;
}
function reset() {
  recalibrate();
  cue("");
  previous = null;
  $("#events").textContent = "Čeka se pokret";
  render({ status: "Stand upright and still for two seconds." });
}
function controls() {
  toggle.disabled = !!pending;

  toggle.textContent = pending ? "Pokretanje…" : active ? "Isključi kameru" : "Uključi kameru";
  toggle.classList.toggle("live", active);
  $("#reset").disabled = !active;
  $("#empty").hidden = active || !!pending;
}
function stop(status) {
  cue("");
  active = false;
  previous = null;
  stopCamera();
  controls();
  render({ status });
}
function ensureCamera() {
  if (pending || active) return pending;
  reset();
  $("#status").textContent = "Učitava se MediaPipe i uključuje kamera…";
  pending = startCamera($("video"), $("#overlay"), (data) => {
    if (data.error)
      stop(
        data.error === "Camera disconnected."
          ? "Veza s kamerom je prekinuta."
          : "Greška pri obradi pokreta. Ponovo uključite kameru.",
      );
    else {
      render(data);
      guide(data);
    }
  })
    .then(() => {
      active = true;
    })
    .catch((err) => {
      const message =
        err.name === "NotAllowedError"
          ? "U postavkama sistema Windows dozvolite aplikacijama pristup kameri."
          : err.name === "NotFoundError"
            ? "Kamera nije pronađena. Spojite kameru i pokušajte ponovo."
            : err.name === "NotReadableError"
              ? "Kamera nije dostupna. Zatvorite druge aplikacije koje je koriste."
              : "Pokretanje kamere ili modela nije uspjelo. Pokušajte ponovo.";
      stop(message);
      throw new Error(message);
    })
    .finally(() => {
      pending = null;
      controls();
    });
  controls();
  return pending;
}

toggle.onclick = () => {
  if (active) {
    stop("Kamera je isključena.");
  } else ensureCamera().catch(() => {});
};
$("#reset").onclick = reset;

function cue(text) {
  $("#cue").hidden = !text;
  $("#cue").textContent = text;
}
function guide(d) {
  if (d.countdown) return cue("Pripremite se · " + d.countdown);
  if (!d.calibrated) {
    return cue(
      d.progress || d.status === "Stand upright and still for two seconds."
        ? "Mirujte dvije sekunde"
        : "Stanite cijelim tijelom u kadar",
    );
  }
  cue("");
}
