(function (root) {
  "use strict";

  const TEXT = {
    bs: {
      consent: "Potvrdite pristanak prije snimanja. Zaustavite ili preskočite kad god želite.",
      calibration: "Stanite mirno, cijeli u kadru.",
      idle: "Stojte opušteno.",
      shift: "Lagano prenesite težinu.",
      runEasy: "Lagano trčite u mjestu.",
      runNatural: "Trčite prirodnim tempom.",
      runQuick: "Trčite malo brže, ugodno.",
      rest: "Odmorite stojeći.",
      crouchDown: "Polako u čučanj.",
      crouchHold: "Zadržite čučanj.",
      recover: "Ustanite i smirite se.",
      jumpPrepare: "Pripremite se za skok.",
      jump: "Mali skok i sigurno doskočite.",
      settle: "Ostanite mirno i oporavite se.",
      runStop: "Lagano trčite, zatim stanite.",
      runBrief: "Lagano trčite.",
      stopSettle: "Stanite i smirite se.",
      runJump: "Trčite, skočite jednom, pa oporavite se.",
      runCrouch: "Trčite, čučnite, zatim ustanite.",
      lateralLeft: "Dva mala koraka ulijevo pa stanite.",
      lateralRight: "Dva mala koraka udesno pa stanite.",
      lateralLeftCycle: "Dva koraka ulijevo, vratite se u centar.",
      lateralRightCycle: "Dva koraka udesno, vratite se u centar.",
      returnCenter: "Kontrolirano se vratite u centar.",
      stopStart: "Kratko mirujte, potrčite, pa stanite.",
      end: "Ostanite mirno do završetka.",
      readyRun: "Spremite se za lagani trk.",
      readyCrouch: "Spremite se za čučanj.",
      readyJump: "Spremite se za mali skok.",
      readyLateral: "Spremite se za korake u stranu.",
      readyRunStop: "Spremite se za trk pa zaustavljanje.",
      readyRunJump: "Spremite se za trk pa mali skok.",
      readyRunCrouch: "Spremite se za trk pa čučanj.",
      readyStopStart: "Spremite se za trk pa zaustavljanje.",
    },
    en: {
      consent: "Confirm consent before recording. Stop or skip any time.",
      calibration: "Stand still, full body in frame.",
      idle: "Stand relaxed.",
      shift: "Shift your weight gently.",
      runEasy: "Jog gently in place.",
      runNatural: "Run at your natural pace.",
      runQuick: "Run a little quicker, comfortably.",
      rest: "Rest standing.",
      crouchDown: "Lower into a crouch.",
      crouchHold: "Hold the crouch.",
      recover: "Stand and settle.",
      jumpPrepare: "Get ready to jump.",
      jump: "Make one small jump and land safely.",
      settle: "Stand still and recover.",
      runStop: "Jog gently, then stop.",
      runBrief: "Jog gently.",
      stopSettle: "Stop and settle.",
      runJump: "Run, jump once, then recover.",
      runCrouch: "Run, crouch, then stand.",
      lateralLeft: "Take two small steps left, then stop.",
      lateralRight: "Take two small steps right, then stop.",
      lateralLeftCycle: "Take two steps left, return to center.",
      lateralRightCycle: "Take two steps right, return to center.",
      returnCenter: "Return to center with small steps.",
      stopStart: "Stand briefly, jog, then stop.",
      end: "Stay still until recording ends.",
      readyRun: "Get ready to jog.",
      readyCrouch: "Get ready to crouch.",
      readyJump: "Get ready for a small jump.",
      readyLateral: "Get ready for side steps.",
      readyRunStop: "Get ready to jog, then stop.",
      readyRunJump: "Get ready to run, then jump.",
      readyRunCrouch: "Get ready to run, then crouch.",
      readyStopStart: "Get ready to jog, then stop.",
    },
  };

  function makePlan(language, includeLateral) {
    const words = TEXT[language];
    const steps = [];
    const add = (id, key, seconds, locomotion, maneuver, lane, phase) => {
      steps.push({ id, text: words[key], seconds, locomotion, maneuver, lane, phase });
    };
    const rest = (id, seconds) => add(id, "rest", seconds, "idle", "none", "center", "rest");
    const jump = (id, prefix) => {
      add(`${id}-jump`, "jump", 3, null, "jump", "center", `${prefix}takeoff_landing`);
      steps[steps.length - 1].prepareSeconds = 2;
      steps[steps.length - 1].prepareText = words.readyJump;
      steps[steps.length - 1].preparationAlreadyScheduled = true;
      add(`${id}-settle`, "settle", 5, "idle", "none", "center", `${prefix}recovery`);
    };
    const crouch = (id) => {
      add(`${id}-down`, "crouchDown", 3, "idle", "crouch", "center", "descent");
      add(`${id}-hold`, "crouchHold", 2, "idle", "crouch", "center", "hold");
      add(`${id}-recover`, "recover", 5, "idle", "none", "center", "crouch_recovery");
      add(`${id}-settle`, "settle", 3, "idle", "none", "center", "settled_neutral");
    };

    add("calibration", "calibration", 20, "idle", "none", "center", "calibration");
    add("idle-baseline", "idle", 12, "idle", "none", "center", "neutral");
    add("ordinary-shift", "shift", 8, "idle", "none", "center", "ordinary_movement");
    add("run-easy", "runEasy", 10, "run", "none", "center", "run_easy");
    rest("run-rest-1", 5);
    add("run-natural", "runNatural", 10, "run", "none", "center", "run_natural");
    rest("run-rest-2", 5);
    add("run-quick", "runQuick", 10, "run", "none", "center", "run_quicker");
    rest("rest-before-crouch", 10);
    crouch("crouch-1");
    rest("between-crouches", 10);
    crouch("crouch-2");
    rest("rest-before-jumps", 8);
    jump("jump-1", "jump_");
    rest("between-jumps-1", 3);
    jump("jump-2", "jump_");
    rest("between-jumps-2", 3);
    jump("jump-3", "jump_");
    rest("rest-before-transitions", 8);
    add("run-stop-run", "runBrief", 4, "run", "none", "center", "run_to_stop_run");
    add("run-stop-settle", "stopSettle", 6, "idle", "none", "center", "run_to_stop_settled");
    rest("transition-gap-1", 2);
    add("run-jump-run", "runBrief", 4, "run", "none", "center", "run_to_jump_run");
    add("run-jump-action", "jump", 3, null, "jump", "center", "run_to_jump");
    add("run-jump-recovery", "settle", 4, "idle", "none", "center", "run_to_jump_recovery");
    rest("transition-gap-2", 2);
    add("run-crouch-run", "runBrief", 4, "run", "none", "center", "run_to_crouch_run");
    add("run-crouch-action", "crouchDown", 3, "idle", "crouch", "center", "run_to_crouch_descent");
    add("run-crouch-recovery", "recover", 4, "idle", "none", "center", "run_to_crouch_recovery");
    add(
      "idle-movement",
      "shift",
      includeLateral ? 14 : 8,
      "idle",
      "none",
      "center",
      "ordinary_movement",
    );
    add("stop-start", "stopStart", 10, "run", "none", "center", "run_start_stop");
    add("end-neutral", "end", includeLateral ? 14 : 8, "idle", "none", "center", "neutral");

    if (includeLateral) {
      add("lateral-left", "lateralLeft", 4, "idle", "lateral", "transition", "lateral_left");
      add("settle-left", "settle", 2, "idle", "none", "left", "settled_neutral");
      add(
        "return-center-left",
        "returnCenter",
        4,
        "idle",
        "lateral",
        "transition",
        "lateral_left_return",
      );
      add("settle-center-1", "settle", 2, "idle", "none", "center", "settled_neutral");
      add("lateral-right", "lateralRight", 4, "idle", "lateral", "transition", "lateral_right");
      add("settle-right", "settle", 2, "idle", "none", "right", "settled_neutral");
      add(
        "return-center-right",
        "returnCenter",
        4,
        "idle",
        "lateral",
        "transition",
        "lateral_right_return",
      );
      add("settle-center-2", "settle", 2, "idle", "none", "center", "settled_neutral");
    }
    return steps;
  }

  function addBalancedExtension(steps, language, count) {
    const words = TEXT[language];
    const groups = [
      ["extra-run-easy", [["runEasy", 18, "run", "none", "center", "run_easy"]]],
      [
        "extra-lateral-left",
        [["lateralLeftCycle", 18, "idle", "lateral", "transition", "lateral_left_cycle"]],
      ],
      [
        "extra-crouch",
        [
          ["crouchDown", 6, "idle", "crouch", "center", "descent"],
          ["crouchHold", 4, "idle", "crouch", "center", "hold"],
          ["recover", 8, "idle", "none", "center", "crouch_recovery"],
        ],
      ],
      [
        "extra-lateral-right",
        [["lateralRightCycle", 18, "idle", "lateral", "transition", "lateral_right_cycle"]],
      ],
      [
        "extra-run-stop",
        [
          ["runBrief", 10, "run", "none", "center", "run_to_stop_run"],
          ["stopSettle", 8, "idle", "none", "center", "run_to_stop_settled"],
        ],
      ],
      [
        "extra-jump",
        [
          ["jump", 3, null, "jump", "center", "jump_takeoff_landing"],
          ["settle", 13, "idle", "none", "center", "jump_recovery"],
        ],
      ],
    ];
    for (let i = 0; i < count; i += 1) {
      const [id, group] = groups[i % groups.length];
      group.forEach(([key, seconds, locomotion, maneuver, lane, phase], cueIndex) => {
        const cue = {
          id: `${id}-${i + 1}-${cueIndex + 1}`,
          text: words[key],
          seconds,
          locomotion,
          maneuver,
          lane,
          phase,
        };
        if (id === "extra-jump" && phase === "jump_takeoff_landing") {
          cue.prepareSeconds = 2;
          cue.prepareText = words.readyJump;
          cue.preparationAlreadyScheduled = true;
        }
        steps.push(cue);
      });
      steps.push({
        id: `extra-rest-${i + 1}`,
        text: words.rest,
        seconds: 12,
        locomotion: "idle",
        maneuver: "none",
        lane: "center",
        phase: "rest",
      });
    }
  }

  function readyTextFor(cue, words) {
    if (cue.maneuver === "crouch") return words.readyCrouch;
    if (cue.maneuver === "lateral")
      return cue.phase.includes("right") ? words.readyLateral : words.readyLateral;
    if (cue.phase === "run_to_stop_run") return words.readyRunStop;
    if (cue.phase === "run_to_jump_run") return words.readyRunJump;
    if (cue.phase === "run_to_crouch_run") return words.readyRunCrouch;
    if (cue.phase === "run_start_stop") return words.readyStopStart;
    if (cue.maneuver === "jump") return words.readyJump;
    return words.readyRun;
  }

  function needsReadyPhase(cue) {
    return [
      "run_easy",
      "run_natural",
      "run_quicker",
      "descent",
      "jump_takeoff_landing",
      "run_to_stop_run",
      "run_to_jump_run",
      "run_to_jump",
      "run_to_crouch_run",
      "run_to_crouch_descent",
      "run_start_stop",
      "lateral_left",
      "lateral_right",
      "lateral_left_return",
      "lateral_right_return",
      "lateral_left_cycle",
      "lateral_right_cycle",
    ].includes(cue.phase);
  }

  function addReadyPhases(steps, language) {
    const words = TEXT[language];
    for (let cueIndex = 0; cueIndex < steps.length; cueIndex += 1) {
      const cue = steps[cueIndex];
      if (!needsReadyPhase(cue)) continue;
      cue.prepareSeconds = 2;
      cue.prepareText = readyTextFor(cue, words);
      if (cue.preparationAlreadyScheduled) continue;

      let secondsToAllocate = cue.prepareSeconds;
      for (
        let priorIndex = cueIndex - 1;
        priorIndex >= 0 && secondsToAllocate > 0;
        priorIndex -= 1
      ) {
        const priorCue = steps[priorIndex];
        if (priorCue.phase !== "rest" && priorCue.phase !== "neutral") continue;
        const takenSeconds = Math.min(priorCue.seconds, secondsToAllocate);
        priorCue.seconds -= takenSeconds;
        secondsToAllocate -= takenSeconds;
      }
      if (secondsToAllocate > 0) {
        throw new Error(`Not enough rest time available before ${cue.id}`);
      }
    }
    return steps.filter((cue) => cue.seconds > 0);
  }

  function plan(size, language) {
    const selectedLanguage = language === "en" ? "en" : "bs";
    const selectedSize = ["short", "medium", "long"].includes(size) ? size : "short";
    const includeLateral = selectedSize !== "short";
    const steps = makePlan(selectedLanguage, includeLateral);
    const target = { short: 240, medium: 420, long: 600 }[selectedSize];
    const current = steps.reduce(
      (total, step) => total + step.seconds + (step.prepareSeconds || 0),
      0,
    );
    if (selectedSize === "short") {
      steps[steps.length - 1].seconds += target - current;
    } else {
      const extensionSeconds = target - current;
      const repetitions = Math.floor(extensionSeconds / 30);
      addBalancedExtension(steps, selectedLanguage, repetitions);
      const remainder = extensionSeconds - repetitions * 30;
      if (remainder > 0) {
        steps.push({
          id: "extra-rest-final",
          text: TEXT[selectedLanguage].rest,
          seconds: remainder,
          locomotion: "idle",
          maneuver: "none",
          lane: "center",
          phase: "rest",
        });
      }
    }
    return addReadyPhases(steps, selectedLanguage);
  }

  root.MotionGuide = { plan, spokenLines: TEXT };
})(typeof globalThis !== "undefined" ? globalThis : window);
