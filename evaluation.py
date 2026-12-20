"""Evaluation utilities for comparing subtitle segmentation algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import re

from subtitle_algorithms import SubtitleSegment


@dataclass(frozen=True)
class EvaluationConfig:
    boundary_tolerance: float = 0.35
    min_duration: float = 0.70
    max_duration: float = 3.00
    max_chars: int = 32
    max_cps: float = 18.0


def read_srt(path: str | Path) -> list[SubtitleSegment]:
    """Read a SubRip file without requiring third-party packages."""
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", raw.strip()) if raw.strip() else []
    segments: list[SubtitleSegment] = []
    timestamp_re = re.compile(
        r"(?P<sh>\d{2,}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{1,3})\s*-->\s*"
        r"(?P<eh>\d{2,}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{1,3})"
    )
    for block in blocks:
        lines = [line.strip("\ufeff") for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        match = next((timestamp_re.search(line) for line in lines if "-->" in line), None)
        if match is None:
            continue
        start = _timestamp_to_seconds(match, "s")
        end = _timestamp_to_seconds(match, "e")
        time_line_index = next(i for i, line in enumerate(lines) if "-->" in line)
        text = " ".join(lines[time_line_index + 1 :]).strip()
        if text and end >= start:
            segments.append(SubtitleSegment(start=start, end=end, text=text))
    return sorted(segments, key=lambda segment: (segment.start, segment.end))


def _timestamp_to_seconds(match: re.Match[str], prefix: str) -> float:
    hours = int(match.group(f"{prefix}h"))
    minutes = int(match.group(f"{prefix}m"))
    seconds = int(match.group(f"{prefix}s"))
    millis = int(match.group(f"{prefix}ms").ljust(3, "0")[:3])
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def evaluate_segments(
    predicted: Sequence[SubtitleSegment],
    reference: Sequence[SubtitleSegment],
    config: EvaluationConfig | None = None,
    processing_seconds: float | None = None,
) -> dict[str, float | int | None]:
    """Compute segmentation-boundary and readability metrics.

    Boundary events are cue transitions, represented by the midpoint between
    the previous cue's end and the next cue's start. Events are matched one-to-one
    within the configured tolerance.
    """
    cfg = config or EvaluationConfig()
    pred = sorted(predicted, key=lambda cue: cue.start)
    ref = sorted(reference, key=lambda cue: cue.start)

    pred_boundaries = _boundary_events(pred)
    ref_boundaries = _boundary_events(ref)
    matched = _match_events(pred_boundaries, ref_boundaries, cfg.boundary_tolerance)
    precision = matched / len(pred_boundaries) if pred_boundaries else (1.0 if not ref_boundaries else 0.0)
    recall = matched / len(ref_boundaries) if ref_boundaries else (1.0 if not pred_boundaries else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0

    aligned = _align_segments(pred, ref)
    start_errors = [abs(pred[i].start - ref[j].start) for i, j in aligned]
    end_errors = [abs(pred[i].end - ref[j].end) for i, j in aligned]
    mean_start_error = _mean(start_errors)
    mean_end_error = _mean(end_errors)

    durations = [max(0.0, cue.end - cue.start) for cue in pred]
    chars = [len(cue.text.strip()) for cue in pred]
    cps_values = [length / duration for length, duration in zip(chars, durations) if duration > 0]
    valid_duration = sum(cfg.min_duration <= value <= cfg.max_duration for value in durations)
    valid_length = sum(value <= cfg.max_chars for value in chars)
    valid_cps = sum(value <= cfg.max_cps for value in cps_values)

    overlaps = sum(
        1 for previous, current in zip(pred, pred[1:]) if current.start < previous.end
    )

    return {
        "predicted_cues": len(pred),
        "reference_cues": len(ref),
        "predicted_boundaries": len(pred_boundaries),
        "reference_boundaries": len(ref_boundaries),
        "matched_boundaries": matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_start_error_s": mean_start_error,
        "mean_end_error_s": mean_end_error,
        "duration_in_range_share": valid_duration / len(pred) if pred else 0.0,
        "line_length_in_range_share": valid_length / len(pred) if pred else 0.0,
        "mean_cps": _mean(cps_values),
        "cps_in_range_share": valid_cps / len(cps_values) if cps_values else 0.0,
        "temporal_overlaps": overlaps,
        "processing_seconds": processing_seconds,
        "aligned_cue_pairs": len(aligned),
    }


def _boundary_events(segments: Sequence[SubtitleSegment]) -> list[float]:
    return [
        (previous.end + current.start) / 2.0
        for previous, current in zip(segments, segments[1:])
    ]


def _match_events(predicted: Sequence[float], reference: Sequence[float], tolerance: float) -> int:
    """Maximum-cardinality one-to-one matching for sorted 1-D boundary events."""
    i = j = matched = 0
    pred = sorted(predicted)
    ref = sorted(reference)
    while i < len(pred) and j < len(ref):
        delta = pred[i] - ref[j]
        if abs(delta) <= tolerance:
            matched += 1
            i += 1
            j += 1
        elif delta < -tolerance:
            i += 1
        else:
            j += 1
    return matched


def _align_segments(
    predicted: Sequence[SubtitleSegment], reference: Sequence[SubtitleSegment]
) -> list[tuple[int, int]]:
    """Order-preserving maximum-overlap alignment of predicted and reference cues."""
    n, m = len(predicted), len(reference)
    if not n or not m:
        return []
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    move = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        move[i][0] = "up"
    for j in range(1, m + 1):
        move[0][j] = "left"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            overlap = _intersection(predicted[i - 1], reference[j - 1])
            union = max(predicted[i - 1].end, reference[j - 1].end) - min(
                predicted[i - 1].start, reference[j - 1].start
            )
            iou = overlap / union if union > 0 else 0.0
            options = (dp[i - 1][j - 1] + iou, dp[i - 1][j], dp[i][j - 1])
            best = max(options)
            dp[i][j] = best
            move[i][j] = "diag" if options[0] == best else ("up" if options[1] == best else "left")

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        direction = move[i][j]
        if direction == "diag":
            if _intersection(predicted[i - 1], reference[j - 1]) > 0:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif direction == "up":
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _intersection(a: SubtitleSegment, b: SubtitleSegment) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None
