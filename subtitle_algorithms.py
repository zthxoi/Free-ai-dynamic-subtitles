"""Algorithms for grouping word-level ASR timestamps into subtitle cues.

This module intentionally has no third-party dependencies so it can also be
used by the offline experiment runner and unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import math
import re


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class SubtitleSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class CombinedConfig:
    """Parameters of the combined readability-aware segmentation method."""

    max_words: int = 5
    max_chars: int = 32
    pause_threshold: float = 0.55
    min_duration: float = 0.70
    max_duration: float = 3.00
    max_cps: float = 18.0

    def validate(self) -> None:
        if self.max_words < 1:
            raise ValueError("max_words должен быть не меньше 1")
        if self.max_chars < 1:
            raise ValueError("max_chars должен быть не меньше 1")
        if self.pause_threshold < 0:
            raise ValueError("pause_threshold не может быть отрицательным")
        if self.min_duration <= 0:
            raise ValueError("min_duration должен быть больше 0")
        if self.max_duration < self.min_duration:
            raise ValueError("max_duration должен быть не меньше min_duration")
        if self.max_cps <= 0:
            raise ValueError("max_cps должен быть больше 0")


def normalize_words(raw_words: Iterable[Mapping[str, Any]]) -> list[Word]:
    """Convert Groq word objects or Whisper-like chunks to validated words."""
    words: list[Word] = []
    for number, item in enumerate(raw_words, start=1):
        text = str(item.get("word", item.get("text", ""))).strip()
        if not text:
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"У слова №{number} отсутствуют корректные start/end") from exc
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"У слова №{number} некорректные временные метки")
        if start < 0 or end < start:
            raise ValueError(f"У слова №{number} время окончания меньше времени начала")
        # Zero-duration ASR tokens occasionally occur. Keep them, but give the
        # exported cue a tiny positive duration later in _to_segments().
        words.append(Word(text=text, start=start, end=end))

    words.sort(key=lambda word: (word.start, word.end))
    return words


def _groups_to_segments(groups: Sequence[Sequence[Word]]) -> list[SubtitleSegment]:
    result: list[SubtitleSegment] = []
    for group in groups:
        if not group:
            continue
        start = group[0].start
        end = group[-1].end
        if end <= start:
            end = start + 0.10
        text = " ".join(word.text for word in group).strip()
        if text:
            result.append(SubtitleSegment(start=start, end=end, text=text))
    return result


def fixed_word_segmentation(
    raw_words: Iterable[Mapping[str, Any]] | Sequence[Word],
    max_words: int = 2,
) -> list[SubtitleSegment]:
    """Baseline method: split the ordered word sequence into equal-size groups."""
    if max_words < 1:
        raise ValueError("max_words должен быть не меньше 1")
    words = _coerce_words(raw_words)
    groups = [words[i : i + max_words] for i in range(0, len(words), max_words)]
    return _groups_to_segments(groups)


def combined_segmentation(
    raw_words: Iterable[Mapping[str, Any]] | Sequence[Word],
    config: CombinedConfig | None = None,
) -> list[SubtitleSegment]:
    """Greedy segmentation using pauses, punctuation, duration and readability.

    Strong boundaries:
      * sentence-ending punctuation;
      * a pause at least ``pause_threshold`` seconds;
      * hard constraints on number of words, line length and maximum duration.

    A readability boundary is also introduced when adding the next word would
    exceed ``max_cps``. To avoid producing extremely short cues, this soft rule
    is applied only once the current cue has reached ``min_duration``.
    """
    cfg = config or CombinedConfig()
    cfg.validate()
    words = _coerce_words(raw_words)
    if not words:
        return []

    groups: list[list[Word]] = []
    current: list[Word] = [words[0]]

    for next_word in words[1:]:
        previous = current[-1]
        current_text = " ".join(word.text for word in current)
        proposed_text = f"{current_text} {next_word.text}".strip()
        current_duration = max(0.0, current[-1].end - current[0].start)
        proposed_duration = max(0.0, next_word.end - current[0].start)
        pause = max(0.0, next_word.start - previous.end)
        proposed_cps = len(proposed_text) / max(proposed_duration, 0.05)

        sentence_boundary = _ends_sentence(previous.text)
        comma_boundary = _ends_clause(previous.text)
        pause_boundary = pause >= cfg.pause_threshold
        word_limit = len(current) >= cfg.max_words
        char_limit = len(proposed_text) > cfg.max_chars
        duration_limit = proposed_duration > cfg.max_duration
        speed_boundary = (
            proposed_cps > cfg.max_cps and current_duration >= cfg.min_duration
        )
        # Commas/semicolons are useful visual boundaries, but are softer than
        # sentence punctuation and do not split a very short cue by themselves.
        clause_boundary = comma_boundary and current_duration >= cfg.min_duration

        should_split = any(
            (
                sentence_boundary,
                pause_boundary,
                word_limit,
                char_limit,
                duration_limit,
                speed_boundary,
                clause_boundary,
            )
        )

        if should_split:
            groups.append(current)
            current = [next_word]
        else:
            current.append(next_word)

    groups.append(current)
    return _groups_to_segments(groups)


def _coerce_words(
    raw_words: Iterable[Mapping[str, Any]] | Sequence[Word],
) -> list[Word]:
    raw_list = list(raw_words)
    if not raw_list:
        return []
    if isinstance(raw_list[0], Word):
        words = [item for item in raw_list if isinstance(item, Word)]
        return sorted(words, key=lambda word: (word.start, word.end))
    return normalize_words(raw_list)  # type: ignore[arg-type]


def _ends_sentence(text: str) -> bool:
    return bool(re.search(r"[.!?…][\"'»”’)}\]]*$", text.strip()))


def _ends_clause(text: str) -> bool:
    return bool(re.search(r"[,;:][\"'»”’)}\]]*$", text.strip()))


def format_srt_time(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def write_srt(segments: Sequence[SubtitleSegment], output_path: str | Path) -> None:
    """Write valid UTF-8 SubRip subtitles."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="\n") as file:
        for index, segment in enumerate(segments, start=1):
            start = max(0.0, segment.start)
            end = max(start + 0.10, segment.end)
            file.write(f"{index}\n")
            file.write(f"{format_srt_time(start)} --> {format_srt_time(end)}\n")
            file.write(f"{segment.text.strip()}\n\n")


def groq_words_from_response(response: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract real word-level timestamps; never treat whole phrases as words."""
    words = response.get("words")
    if not isinstance(words, list) or not words:
        raise ValueError(
            "Groq не вернул пословные временные метки. "
            "Нужен ответ с полем words; группировка целых фраз вместо слов отключена, "
            "поскольку она исказила бы эксперимент."
        )
    validated = normalize_words(words)
    return [{"word": word.text, "start": word.start, "end": word.end} for word in validated]
