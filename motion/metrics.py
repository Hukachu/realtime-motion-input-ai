"""Score fixed raw classifier OOF outputs without controller or threshold tuning."""

from collections import Counter
from dataclasses import dataclass
import numpy as np

HEADS = ("locomotion", "maneuver")
LABELS = {"locomotion": ("idle", "run"), "maneuver": ("none", "jump", "crouch")}
RATE = 30
ARRAYS = (
    "record_index",
    "person_index",
    "endpoint_index",
    "endpoint_time",
    "y",
    "logits_locomotion",
    "logits_maneuver",
)


@dataclass(frozen=True)
class Event:
    segment: tuple
    start: int
    end: int
    onset: float


def load_arrays(paths):
    parts = {key: [] for key in ARRAYS}
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            for key in ARRAYS:
                parts[key].append(archive[key])
    if not paths:
        raise ValueError("At least one OOF archive is required")
    return {key: np.concatenate(values, axis=0) for key, values in parts.items()}


def validate_arrays(data):
    count = len(data["record_index"])
    if not count:
        raise ValueError("OOF data must be nonempty")
    for key in ARRAYS[:4]:
        if data[key].shape != (count,):
            raise ValueError(f"Invalid shape for {key}")
    for key in ("record_index", "person_index", "endpoint_index", "y"):
        if not np.issubdtype(data[key].dtype, np.integer):
            raise ValueError(f"Expected integer {key}")
    if (data["record_index"] < 0).any() or (data["person_index"] < 0).any():
        raise ValueError("Negative record or person index")
    if data["y"].shape != (count, 2):
        raise ValueError("Expected two target heads")
    for head, names in LABELS.items():
        logits = data[f"logits_{head}"]
        if logits.shape != (count, len(names)) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid {head} logits")
    for i, head in enumerate(HEADS):
        if not np.isin(data["y"][:, i], np.arange(-1, len(LABELS[head]))).all():
            raise ValueError(f"Invalid {head} targets")
    if not np.isfinite(data["endpoint_time"]).all() or (data["endpoint_index"] < 0).any():
        raise ValueError("Invalid endpoints")
    pairs = list(zip(data["record_index"].tolist(), data["endpoint_index"].tolist()))
    if len(set(pairs)) != count:
        raise ValueError("Duplicate record endpoints")
    for record in np.unique(data["record_index"]):
        if len(np.unique(data["person_index"][data["record_index"] == record])) != 1:
            raise ValueError("A record belongs to multiple people")


def class_metrics(matrix, names):
    rows = []
    for i, name in enumerate(names):
        true_positive = int(matrix[i, i])
        support, predicted = int(matrix[i].sum()), int(matrix[:, i].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * true_positive / (support + predicted) if support + predicted else 0.0
        rows.append(
            dict(
                label=name,
                support=support,
                predicted=predicted,
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )
    included = [row["f1"] for row in rows if row["support"] or row["predicted"]]
    return dict(
        confusion_matrix=matrix.tolist(),
        per_class=rows,
        macro_f1=float(np.mean(included)) if included else 0.0,
    )


def extract_events(records, indices, times, values, valid, target):
    """Break runs at records, missing/masked endpoints and irregular time gaps."""
    events = []
    active = None
    segment = -1
    previous = None
    for record, index, timestamp, value, supported in zip(records, indices, times, values, valid):
        continuous = (
            previous is not None
            and record == previous[0]
            and index == previous[1] + 1
            and abs(timestamp - previous[2] - 1 / RATE) <= 1e-6
        )
        if not continuous or not supported:
            if active is not None:
                events.append(active)
                active = None
        if not continuous or not supported or previous is None:
            segment += 1
        if supported and value == target:
            if active is None:
                active = Event((int(record), segment), int(index), int(index) + 1, float(timestamp))
            else:
                active = Event(active.segment, active.start, int(index) + 1, active.onset)
        elif active is not None:
            events.append(active)
            active = None
        previous = (record, index, timestamp) if supported else None
    if active is not None:
        events.append(active)
    return events


def overlap(left, right):
    if left.segment != right.segment:
        return 0
    return max(0, min(left.end, right.end) - max(left.start, right.start))


def event_metrics(truth, predicted, labeled_minutes):
    """Svaki događaj može dobiti samo jedan par, počevši od najvećeg preklapanja."""
    candidates = []
    truth_overlaps = Counter()
    predicted_overlaps = Counter()
    for ti, target in enumerate(truth):
        for pi, candidate in enumerate(predicted):
            size = overlap(target, candidate)
            if size:
                candidates.append((-size, ti, pi))
                truth_overlaps[ti] += 1
                predicted_overlaps[pi] += 1
    matched_truth, matched_predicted, delays = set(), set(), []
    for _, ti, pi in sorted(candidates):
        if ti not in matched_truth and pi not in matched_predicted:
            matched_truth.add(ti)
            matched_predicted.add(pi)
            delays.append(predicted[pi].onset - truth[ti].onset)
    matched = len(delays)
    precision = matched / len(predicted) if predicted else 0.0
    recall = matched / len(truth) if truth else 0.0
    f1 = 2 * matched / (len(truth) + len(predicted)) if truth or predicted else 0.0
    false_lengths = [
        event.end - event.start for i, event in enumerate(predicted) if not predicted_overlaps[i]
    ]
    false = {
        "1": sum(n == 1 for n in false_lengths),
        "2-3": sum(2 <= n <= 3 for n in false_lengths),
        "4+": sum(n >= 4 for n in false_lengths),
    }
    false_frames = {
        "1": sum(n for n in false_lengths if n == 1),
        "2-3": sum(n for n in false_lengths if 2 <= n <= 3),
        "4+": sum(n for n in false_lengths if n >= 4),
    }
    rates = {
        size: count / labeled_minutes if labeled_minutes else None for size, count in false.items()
    }
    return dict(
        truth_events=len(truth),
        predicted_events=len(predicted),
        matched=matched,
        unmatched_truth=len(truth) - matched,
        unmatched_predictions=len(predicted) - matched,
        precision=precision,
        recall=recall,
        f1=f1,
        median_signed_onset_seconds=float(np.median(delays)) if delays else None,
        fragmented_truth_events=sum(n > 1 for n in truth_overlaps.values()),
        excess_fragments=sum(max(0, n - 1) for n in truth_overlaps.values()),
        pure_false_runs=false,
        pure_false_frames_by_length=false_frames,
        pure_false_seconds_at_30hz=sum(false_lengths) / RATE,
        pure_false_runs_per_labeled_minute=rates,
    )


def score_subset(data, selection):
    rows = np.flatnonzero(selection)
    order = np.lexsort((data["endpoint_index"][rows], data["record_index"][rows]))
    rows = rows[order]
    records, indices, times = (
        data[key][rows] for key in ("record_index", "endpoint_index", "endpoint_time")
    )
    targets = data["y"][rows]
    predictions = [data[f"logits_{head}"][rows].argmax(axis=1) for head in HEADS]
    result = {}
    for i, head in enumerate(HEADS):
        valid = targets[:, i] >= 0
        size = len(LABELS[head])
        matrix = np.zeros((size, size), dtype=np.int64)
        np.add.at(matrix, (targets[valid, i], predictions[i][valid]), 1)
        result[head] = class_metrics(matrix, LABELS[head])
        result[head]["labeled_minutes"] = float(valid.sum() / RATE / 60)
        if head != "maneuver":
            continue
        minutes = result[head]["labeled_minutes"]
        events = {}
        for target in (1, 2):
            truth = extract_events(records, indices, times, targets[:, i], valid, target)
            predicted = extract_events(records, indices, times, predictions[i], valid, target)
            events[LABELS[head][target]] = event_metrics(truth, predicted, minutes)
        result["events"] = events
        short = sum(
            event["pure_false_runs"]["1"] + event["pure_false_runs"]["2-3"]
            for event in events.values()
        )
        result["pure_false_1_3_per_labeled_minute"] = short / minutes if minutes else None
    result["q"] = (
        0.20 * result["locomotion"]["macro_f1"]
        + 0.30 * result["maneuver"]["macro_f1"]
        + 0.30 * result["events"]["jump"]["f1"]
        + 0.20 * result["events"]["crouch"]["f1"]
    )
    return result


def score(data):
    validate_arrays(data)
    people = {
        str(int(person)): score_subset(data, data["person_index"] == person)
        for person in np.unique(data["person_index"])
    }
    scores = [person["q"] for person in people.values() if person["q"] is not None]
    return dict(
        protocol=dict(
            rate_hz=RATE,
            macro="Omit classes with neither truth nor predictions",
            events="Same-class overlap, greedy greatest frame overlap, one-to-one; no tolerance",
            fragmentation="Truth events overlapping multiple predicted events",
            onset="Predicted minus truth first endpoint time, matched events only",
            exposure="Labeled endpoint count / 30 Hz; false runs split at masks and gaps",
            empty_event_f1="Zero when no truth or prediction",
            q="Mean per person: .20 locomotion, .30 maneuver, .30 jump, .20 crouch",
        ),
        people=people,
        pooled=score_subset(data, np.ones(len(data["record_index"]), dtype=bool)),
        mean_q=float(np.mean(scores)) if scores else None,
    )
