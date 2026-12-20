#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Оценка алгоритмов формирования субтитров относительно reference.srt (исправленная версия MAE).

Зависимости: только стандартная библиотека Python.

Пример запуска:
    python evaluation.py \
        --reference reference.srt \
        --baseline baseline.srt \
        --combined combined.srt \
        --out-dir experiment_results \
        --baseline-runtime 0.014 \
        --combined-runtime 0.021

Модуль оценивает сегментацию и синхронизацию, а не качество распознавания слов.
Для сравнения границ используется взаимно-однозначное сопоставление в пределах
заданного допуска. Сначала максимизируется число совпадений, затем минимальная
суммарная ошибка времени. Это не позволяет одной границе reference засчитать
несколько близких границ алгоритма.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Callable, Iterable, Optional, Sequence, TypeVar


TIME_RE = re.compile(
    r"(?P<start>\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
    r"(?P<end>\d{2}:\d{2}:\d{2}[,.]\d{3})"
)
T = TypeVar("T")


@dataclass(frozen=True)
class Cue:
    index: int
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def visible_text(self) -> str:
        return self.text.replace("\r", "").replace("\n", " ").strip()

    @property
    def char_count(self) -> int:
        # Пробелы и знаки пунктуации учитываются как отображаемые символы.
        return len(self.visible_text)


@dataclass(frozen=True)
class EvaluationConfig:
    boundary_tolerance: float = 0.5
    min_duration: float = 1.0
    max_duration: float = 7.0
    max_chars_per_line: int = 42
    max_cps: float = 20.0
    asr_boundary_tolerance: float = 0.25
    pause_threshold: float = 0.35

    def validate(self) -> None:
        if self.boundary_tolerance < 0:
            raise ValueError("Допуск границы не может быть отрицательным.")
        if self.min_duration < 0 or self.max_duration <= 0:
            raise ValueError("Порог длительности должен быть положительным.")
        if self.min_duration > self.max_duration:
            raise ValueError("Минимальная длительность больше максимальной.")
        if self.max_chars_per_line <= 0:
            raise ValueError("Максимум символов в строке должен быть больше нуля.")
        if self.max_cps <= 0:
            raise ValueError("Порог CPS должен быть больше нуля.")
        if self.asr_boundary_tolerance < 0:
            raise ValueError("Допуск сопоставления с ASR не может быть отрицательным.")
        if self.pause_threshold < 0:
            raise ValueError("Порог паузы не может быть отрицательным.")


@dataclass(frozen=True)
class SpeechWord:
    text: str
    start: float
    end: float


@dataclass
class NaturalBoundaryStats:
    boundary_count: int
    punctuation_matches: int
    pause_matches: int
    punctuation_pause_overlap_matches: int
    natural_matches: int

    @property
    def punctuation_pct(self) -> Optional[float]:
        return 100.0 * self.punctuation_matches / self.boundary_count if self.boundary_count else None

    @property
    def pause_pct(self) -> Optional[float]:
        return 100.0 * self.pause_matches / self.boundary_count if self.boundary_count else None

    @property
    def punctuation_pause_overlap_pct(self) -> Optional[float]:
        return (
            100.0 * self.punctuation_pause_overlap_matches / self.boundary_count
            if self.boundary_count else None
        )

    @property
    def natural_pct(self) -> Optional[float]:
        return 100.0 * self.natural_matches / self.boundary_count if self.boundary_count else None


@dataclass
class MatchResult:
    pairs: list[tuple[float, float]]
    candidate_count: int
    reference_count: int

    @property
    def tp(self) -> int:
        return len(self.pairs)

    @property
    def fp(self) -> int:
        return self.candidate_count - self.tp

    @property
    def fn(self) -> int:
        return self.reference_count - self.tp

    @property
    def precision(self) -> Optional[float]:
        denominator = self.candidate_count
        if denominator:
            return self.tp / denominator
        return None if self.reference_count == 0 else 0.0

    @property
    def recall(self) -> Optional[float]:
        denominator = self.reference_count
        if denominator:
            return self.tp / denominator
        return None if self.candidate_count == 0 else 0.0

    @property
    def f1(self) -> Optional[float]:
        p, r = self.precision, self.recall
        if p is None or r is None:
            return None
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)

    @property
    def mae(self) -> Optional[float]:
        if not self.pairs:
            return None
        return mean(abs(candidate - reference) for candidate, reference in self.pairs)


@dataclass
class DocumentProfile:
    cue_count: int
    duration_mean: Optional[float]
    duration_min: Optional[float]
    duration_max: Optional[float]
    cps_mean: Optional[float]
    cps_max: Optional[float]
    max_line_length: int
    duration_ok_pct: Optional[float]
    line_length_ok_pct: Optional[float]
    cps_ok_pct: Optional[float]
    overlap_count: int
    overlap_total_seconds: float


@dataclass
class AlgorithmResult:
    algorithm: str
    cue_count: int
    boundary_precision: Optional[float]
    boundary_recall: Optional[float]
    boundary_f1: Optional[float]
    start_precision: Optional[float]
    start_recall: Optional[float]
    start_f1: Optional[float]
    end_precision: Optional[float]
    end_recall: Optional[float]
    end_f1: Optional[float]
    start_mae_seconds: Optional[float]
    end_mae_seconds: Optional[float]
    timing_mae_seconds: Optional[float]
    matched_start_boundaries: int
    candidate_start_boundaries: int
    reference_start_boundaries: int
    matched_end_boundaries: int
    candidate_end_boundaries: int
    reference_end_boundaries: int
    matched_boundaries: int
    candidate_boundaries: int
    reference_boundaries: int
    duration_mean_seconds: Optional[float]
    duration_ok_pct: Optional[float]
    line_length_ok_pct: Optional[float]
    max_line_length: int
    cps_mean: Optional[float]
    cps_max: Optional[float]
    cps_ok_pct: Optional[float]
    overlap_count: int
    overlap_total_seconds: float
    runtime_seconds: Optional[float]
    punctuation_alignment_pct: Optional[float]
    pause_alignment_pct: Optional[float]
    punctuation_pause_overlap_pct: Optional[float]
    natural_boundary_alignment_pct: Optional[float]
    punctuation_boundary_matches: int
    pause_boundary_matches: int
    punctuation_pause_overlap_matches: int
    natural_boundary_matches: int
    natural_boundary_count: int


def _timestamp_to_seconds(value: str) -> float:
    normalized = value.replace(",", ".")
    hours, minutes, seconds = normalized.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def read_text_file(path: Path) -> str:
    """Читает SRT в UTF-8, а при необходимости пробует Windows-1251."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding="cp1251")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Не удалось прочитать файл {path}: ожидается UTF-8 или CP1251.") from exc


def parse_srt_text(source: str, source_name: str = "<строка>") -> list[Cue]:
    """Разбирает SRT, сохраняя переносы строк внутри текста cue."""
    normalized = source.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n\s*\n", normalized.strip()) if normalized.strip() else []
    cues: list[Cue] = []

    for block_number, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        time_line_index = None
        time_match = None
        for i, line in enumerate(lines):
            match = TIME_RE.search(line)
            if match:
                time_line_index = i
                time_match = match
                break
        if time_match is None or time_line_index is None:
            raise ValueError(
                f"{source_name}: блок {block_number} не содержит корректную строку тайминга."
            )

        start = _timestamp_to_seconds(time_match.group("start"))
        end = _timestamp_to_seconds(time_match.group("end"))
        if end <= start:
            raise ValueError(
                f"{source_name}: блок {block_number}: конец ({end:.3f}) "
                f"должен быть позже начала ({start:.3f})."
            )

        text_lines = lines[time_line_index + 1 :]
        cue_text = "\n".join(text_lines).strip()
        if not cue_text:
            raise ValueError(f"{source_name}: блок {block_number} содержит пустой субтитр.")

        # Если перед таймингом стоит числовой индекс SRT, используем его.
        cue_index = block_number
        if time_line_index > 0 and lines[time_line_index - 1].strip().isdigit():
            cue_index = int(lines[time_line_index - 1].strip())

        cues.append(Cue(cue_index, start, end, cue_text))

    if not cues:
        raise ValueError(f"{source_name}: SRT не содержит ни одного субтитра.")

    # Не пересортировываем автоматически: порядок SRT должен соответствовать времени.
    for previous, current in zip(cues, cues[1:]):
        if current.start < previous.start:
            raise ValueError(
                f"{source_name}: субтитры идут не по времени: №{previous.index} "
                f"начинается в {previous.start:.3f}, а №{current.index} — в {current.start:.3f}."
            )
    return cues


def load_srt(path: str | Path) -> list[Cue]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    return parse_srt_text(read_text_file(path), str(path))


def load_asr_words(path: str | Path) -> list[SpeechWord]:
    """Загружает пословные таймкоды из JSON-ответа Groq/Whisper."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ASR JSON не найден: {path}")
    try:
        payload = json.loads(read_text_file(path))
    except json.JSONDecodeError as exc:
        raise ValueError(f"ASR JSON повреждён или имеет неверный формат: {path}") from exc

    raw_words = payload.get("words") if isinstance(payload, dict) else None
    if not isinstance(raw_words, list) or not raw_words:
        raise ValueError(
            f"В {path} нет непустого массива 'words'. Нужен JSON ASR с пословными таймкодами."
        )

    words: list[SpeechWord] = []
    for index, item in enumerate(raw_words, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"ASR JSON: элемент words[{index - 1}] должен быть объектом.")
        try:
            text = str(item["word"]).strip()
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"ASR JSON: у слова №{index} должны быть поля word, start и end."
            ) from exc
        if not text or not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError(f"ASR JSON: некорректный текст или таймкоды у слова №{index}.")
        if words and start < words[-1].start:
            raise ValueError("ASR JSON: слова должны быть расположены по времени.")
        words.append(SpeechWord(text, start, end))
    return words


def _punctuation_at_word_end(word: str) -> bool:
    """Проверяет конечную пунктуацию токена ASR, включая кавычки/скобки после неё."""
    cleaned = word.strip().rstrip('"\'»”)]}')
    return bool(cleaned) and cleaned[-1] in ".,!?;:…"


def _boundary_distance_to_word_gap(time_value: float, left: SpeechWord, right: SpeechWord) -> float:
    """Расстояние от точки до промежутка между соседними словами ASR."""
    gap_start, gap_end = left.end, right.start
    if gap_end < gap_start:  # ASR-таймкоды немного перекрываются.
        midpoint = (gap_start + gap_end) / 2.0
        return abs(time_value - midpoint)
    if time_value < gap_start:
        return gap_start - time_value
    if time_value > gap_end:
        return time_value - gap_end
    return 0.0


def measure_natural_boundaries(
    cues: Sequence[Cue],
    words: Optional[Sequence[SpeechWord]],
    config: EvaluationConfig,
) -> NaturalBoundaryStats:
    """Измеряет, какая доля переходов между субтитрами попадает в паузу/пунктуацию.

    Время перехода между двумя cue берётся как середина между окончанием
    предыдущего и началом следующего субтитра. Затем оно сопоставляется
    с ближайшим промежутком между соседними словами ASR.
    """
    boundary_count = max(0, len(cues) - 1)
    if not words or len(words) < 2 or boundary_count == 0:
        return NaturalBoundaryStats(0, 0, 0, 0, 0)

    punctuation_matches = 0
    pause_matches = 0
    punctuation_pause_overlap_matches = 0
    natural_matches = 0

    for previous_cue, next_cue in zip(cues, cues[1:]):
        boundary_time = (previous_cue.end + next_cue.start) / 2.0
        nearest = min(
            [
                (
                    _boundary_distance_to_word_gap(boundary_time, left, right),
                    left,
                    right,
                )
                for left, right in zip(words, words[1:])
            ],
            key=lambda item: item[0],
        )
        distance, left_word, right_word = nearest

        if distance > config.asr_boundary_tolerance:
            continue

        is_punctuation = _punctuation_at_word_end(left_word.text)
        pause_duration = max(0.0, right_word.start - left_word.end)
        is_pause = pause_duration >= config.pause_threshold

        punctuation_matches += int(is_punctuation)
        pause_matches += int(is_pause)
        punctuation_pause_overlap_matches += int(is_punctuation and is_pause)
        natural_matches += int(is_punctuation or is_pause)

    return NaturalBoundaryStats(
        boundary_count=boundary_count,
        punctuation_matches=punctuation_matches,
        pause_matches=pause_matches,
        punctuation_pause_overlap_matches=punctuation_pause_overlap_matches,
        natural_matches=natural_matches,
    )


def _optimal_ordered_match(
    candidate_times: Sequence[float],
    reference_times: Sequence[float],
    tolerance: float,
) -> MatchResult:
    """Максимальное взаимно-однозначное сопоставление отсортированных границ.

    Оптимизация: максимум совпавших границ, затем минимум общей абсолютной ошибки.
    Порядок границ сохраняется; одна граница не может соответствовать двум другим.
    """
    n, m = len(candidate_times), len(reference_times)
    if n == 0 or m == 0:
        return MatchResult([], n, m)

    # dp_matches / dp_cost: оптимум для первых i candidate и j reference.
    dp_matches = [[0] * (m + 1) for _ in range(n + 1)]
    dp_cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    # 1 = пропустить candidate, 2 = пропустить reference, 3 = сопоставить.
    action = [bytearray(m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        action[i][0] = 1
    for j in range(1, m + 1):
        action[0][j] = 2

    eps = 1e-12
    for i in range(1, n + 1):
        c_time = candidate_times[i - 1]
        for j in range(1, m + 1):
            # Начальный вариант — пропустить текущую границу алгоритма.
            best_matches = dp_matches[i - 1][j]
            best_cost = dp_cost[i - 1][j]
            best_action = 1

            # Или пропустить текущую эталонную границу.
            left_matches = dp_matches[i][j - 1]
            left_cost = dp_cost[i][j - 1]
            if left_matches > best_matches or (
                left_matches == best_matches and left_cost < best_cost - eps
            ):
                best_matches, best_cost, best_action = left_matches, left_cost, 2

            # Или сопоставить две границы, если они попадают в допуск.
            r_time = reference_times[j - 1]
            difference = abs(c_time - r_time)
            if difference <= tolerance + eps:
                match_count = dp_matches[i - 1][j - 1] + 1
                match_cost = dp_cost[i - 1][j - 1] + difference
                if match_count > best_matches or (
                    match_count == best_matches and match_cost < best_cost - eps
                ):
                    best_matches, best_cost, best_action = match_count, match_cost, 3

            dp_matches[i][j] = best_matches
            dp_cost[i][j] = best_cost
            action[i][j] = best_action

    pairs: list[tuple[float, float]] = []
    i, j = n, m
    while i > 0 or j > 0:
        step = action[i][j]
        if step == 3:
            pairs.append((candidate_times[i - 1], reference_times[j - 1]))
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        elif step == 2:
            j -= 1
        else:
            # Достигается только в нулевой строке/колонке.
            if i > 0:
                i -= 1
            elif j > 0:
                j -= 1
    pairs.reverse()
    return MatchResult(pairs, n, m)


def _profile(cues: Sequence[Cue], config: EvaluationConfig) -> DocumentProfile:
    durations = [cue.duration for cue in cues]
    cps_values = [cue.char_count / cue.duration for cue in cues]
    all_line_lengths = [
        len(line.strip())
        for cue in cues
        for line in cue.text.replace("\r", "").split("\n")
        if line.strip()
    ]

    duration_ok = sum(
        config.min_duration <= duration <= config.max_duration for duration in durations
    )
    # Один cue считается подходящим, только если каждая его непустая строка
    # укладывается в лимит. Так процент не может превысить 100% при двух строках.
    line_ok = sum(
        bool([line for line in cue.text.splitlines() if line.strip()])
        and all(
            len(line.strip()) <= config.max_chars_per_line
            for line in cue.text.splitlines()
            if line.strip()
        )
        for cue in cues
    )
    cps_ok = sum(value <= config.max_cps for value in cps_values)

    overlap_count = 0
    overlap_total = 0.0
    # Считаем все пары перекрывающихся субтитров, а не только соседние.
    for i, current in enumerate(cues):
        for later in cues[i + 1 :]:
            if later.start >= current.end:
                break
            overlap = min(current.end, later.end) - max(current.start, later.start)
            if overlap > 0:
                overlap_count += 1
                overlap_total += overlap

    count = len(cues)
    return DocumentProfile(
        cue_count=count,
        duration_mean=mean(durations) if durations else None,
        duration_min=min(durations) if durations else None,
        duration_max=max(durations) if durations else None,
        cps_mean=mean(cps_values) if cps_values else None,
        cps_max=max(cps_values) if cps_values else None,
        max_line_length=max(all_line_lengths, default=0),
        duration_ok_pct=100.0 * duration_ok / count if count else None,
        line_length_ok_pct=100.0 * line_ok / count if count else None,
        cps_ok_pct=100.0 * cps_ok / count if count else None,
        overlap_count=overlap_count,
        overlap_total_seconds=overlap_total,
    )


def evaluate_algorithm(
    algorithm_name: str,
    candidate: Sequence[Cue],
    reference: Sequence[Cue],
    config: EvaluationConfig,
    runtime_seconds: Optional[float] = None,
    asr_words: Optional[Sequence[SpeechWord]] = None,
) -> AlgorithmResult:
    config.validate()
    if runtime_seconds is not None and runtime_seconds < 0:
        raise ValueError(f"Время выполнения {algorithm_name} не может быть отрицательным.")

    # Внутренние границы: старты всех субтитров, кроме первого;
    # окончания всех субтитров, кроме последнего.
    candidate_starts = [cue.start for cue in candidate[1:]]
    reference_starts = [cue.start for cue in reference[1:]]
    candidate_ends = [cue.end for cue in candidate[:-1]]
    reference_ends = [cue.end for cue in reference[:-1]]

    start_matches = _optimal_ordered_match(
        candidate_starts, reference_starts, config.boundary_tolerance
    )
    end_matches = _optimal_ordered_match(
        candidate_ends, reference_ends, config.boundary_tolerance
    )

    total_tp = start_matches.tp + end_matches.tp
    total_candidate = start_matches.candidate_count + end_matches.candidate_count
    total_reference = start_matches.reference_count + end_matches.reference_count
    total_fp = total_candidate - total_tp
    total_fn = total_reference - total_tp
    total_precision = (
        total_tp / total_candidate if total_candidate else (None if total_reference == 0 else 0.0)
    )
    total_recall = (
        total_tp / total_reference if total_reference else (None if total_candidate == 0 else 0.0)
    )
    if total_precision is None or total_recall is None:
        total_f1 = None
    elif total_precision + total_recall == 0:
        total_f1 = 0.0
    else:
        total_f1 = 2 * total_precision * total_recall / (total_precision + total_recall)

    # Timing MAE считаем только по тем внутренним границам, которые были
    # сопоставлены в пределах заданного допуска. Несовпавшие и лишние границы
    # уже учитываются через Precision/Recall/F1, а не скрываются в выравнивании
    # списков разной длины. Это делает смысл MAE однозначным: точность времени
    # у успешно найденных границ.
    timing_errors = [
        abs(candidate_time - reference_time)
        for candidate_time, reference_time in start_matches.pairs + end_matches.pairs
    ]
    profile = _profile(candidate, config)
    natural_stats = measure_natural_boundaries(candidate, asr_words, config)

    return AlgorithmResult(
        algorithm=algorithm_name,
        cue_count=len(candidate),
        boundary_precision=total_precision,
        boundary_recall=total_recall,
        boundary_f1=total_f1,
        start_precision=start_matches.precision,
        start_recall=start_matches.recall,
        start_f1=start_matches.f1,
        end_precision=end_matches.precision,
        end_recall=end_matches.recall,
        end_f1=end_matches.f1,
        start_mae_seconds=start_matches.mae,
        end_mae_seconds=end_matches.mae,
        timing_mae_seconds=mean(timing_errors) if timing_errors else None,
        matched_start_boundaries=start_matches.tp,
        candidate_start_boundaries=start_matches.candidate_count,
        reference_start_boundaries=start_matches.reference_count,
        matched_end_boundaries=end_matches.tp,
        candidate_end_boundaries=end_matches.candidate_count,
        reference_end_boundaries=end_matches.reference_count,
        matched_boundaries=total_tp,
        candidate_boundaries=total_candidate,
        reference_boundaries=total_reference,
        duration_mean_seconds=profile.duration_mean,
        duration_ok_pct=profile.duration_ok_pct,
        line_length_ok_pct=profile.line_length_ok_pct,
        max_line_length=profile.max_line_length,
        cps_mean=profile.cps_mean,
        cps_max=profile.cps_max,
        cps_ok_pct=profile.cps_ok_pct,
        overlap_count=profile.overlap_count,
        overlap_total_seconds=profile.overlap_total_seconds,
        runtime_seconds=runtime_seconds,
        punctuation_alignment_pct=natural_stats.punctuation_pct,
        pause_alignment_pct=natural_stats.pause_pct,
        punctuation_pause_overlap_pct=natural_stats.punctuation_pause_overlap_pct,
        natural_boundary_alignment_pct=natural_stats.natural_pct,
        punctuation_boundary_matches=natural_stats.punctuation_matches,
        pause_boundary_matches=natural_stats.pause_matches,
        punctuation_pause_overlap_matches=natural_stats.punctuation_pause_overlap_matches,
        natural_boundary_matches=natural_stats.natural_matches,
        natural_boundary_count=natural_stats.boundary_count,
    )


def _round_floats(value):
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _round_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_floats(item) for item in value]
    return value


def _format_pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _format_seconds(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.3f} с"


def print_console_report(
    reference_profile: DocumentProfile,
    results: Sequence[AlgorithmResult],
    config: EvaluationConfig,
) -> None:
    print("\nОЦЕНКА АЛГОРИТМОВ ФОРМИРОВАНИЯ СУБТИТРОВ")
    print("=" * 96)
    print(f"Субтитров в эталоне: {reference_profile.cue_count}")
    print(f"Допуск сопоставления границ: ±{config.boundary_tolerance:.3f} с")
    print(
        "Рабочие пороги читаемости: "
        f"длительность {config.min_duration:g}–{config.max_duration:g} с; "
        f"строка ≤ {config.max_chars_per_line} символов; CPS ≤ {config.max_cps:g}."
    )
    print(
        "Естественные границы (при подключённом ASR JSON): "
        f"допуск ±{config.asr_boundary_tolerance:.2f} с; "
        f"пауза ≥ {config.pause_threshold:.2f} с."
    )
    print("\nМетрика                                           Базовый          Комбинированный")
    print("-" * 96)

    by_name = {result.algorithm: result for result in results}
    columns = [by_name.get("Базовый"), by_name.get("Комбинированный")]
    rows = [
        ("Субтитров", lambda r: str(r.cue_count)),
        ("Boundary Precision", lambda r: _format_pct(r.boundary_precision)),
        ("Boundary Recall", lambda r: _format_pct(r.boundary_recall)),
        ("Boundary F1", lambda r: _format_pct(r.boundary_f1)),
        ("Совпало / найдено / эталон", lambda r: f"{r.matched_boundaries} / {r.candidate_boundaries} / {r.reference_boundaries}"),
        ("MAE совпавших начальных границ", lambda r: _format_seconds(r.start_mae_seconds)),
        ("MAE совпавших конечных границ", lambda r: _format_seconds(r.end_mae_seconds)),
        ("Timing MAE совпавших границ", lambda r: _format_seconds(r.timing_mae_seconds)),
        ("Допустимая длительность", lambda r: _format_pct(r.duration_ok_pct / 100 if r.duration_ok_pct is not None else None)),
        ("Допустимая длина строк", lambda r: _format_pct(r.line_length_ok_pct / 100 if r.line_length_ok_pct is not None else None)),
        ("Средний CPS", lambda r: "—" if r.cps_mean is None else f"{r.cps_mean:.2f}"),
        ("Максимальный CPS", lambda r: "—" if r.cps_max is None else f"{r.cps_max:.2f}"),
        ("CPS в пределах порога", lambda r: _format_pct(r.cps_ok_pct / 100 if r.cps_ok_pct is not None else None)),
        ("Наложения", lambda r: str(r.overlap_count)),
        ("Границы после пунктуации", lambda r: (
            f"{r.punctuation_alignment_pct:.1f}% ({r.punctuation_boundary_matches}/{r.natural_boundary_count})"
            if r.punctuation_alignment_pct is not None else "—"
        )),
        ("Границы в паузах", lambda r: (
            f"{r.pause_alignment_pct:.1f}% ({r.pause_boundary_matches}/{r.natural_boundary_count})"
            if r.pause_alignment_pct is not None else "—"
        )),
        ("Одновременно в паузе и после пунктуации", lambda r: (
            f"{r.punctuation_pause_overlap_pct:.1f}% "
            f"({r.punctuation_pause_overlap_matches}/{r.natural_boundary_count})"
            if r.punctuation_pause_overlap_pct is not None else "—"
        )),
        ("Естественные границы", lambda r: (
            f"{r.natural_boundary_alignment_pct:.1f}% ({r.natural_boundary_matches}/{r.natural_boundary_count})"
            if r.natural_boundary_alignment_pct is not None else "—"
        )),
        ("Время алгоритма", lambda r: _format_seconds(r.runtime_seconds)),
    ]
    for title, getter in rows:
        values = [getter(column) if column is not None else "—" for column in columns]
        print(f"{title:<50}{values[0]:<17}{values[1]}")
    print("\nПримечание: MAE рассчитан только по внутренним границам, сопоставленным в пределах допуска; "
          "лишние и пропущенные границы учитываются через Precision/Recall/F1.")
    print("Текст субтитров намеренно не сравнивается: модуль изолирует сегментацию "
          "и синхронизацию от ошибок ASR и ручных исправлений текста.")


def _svg_bar_chart(
    title: str,
    results: Sequence[AlgorithmResult],
    attr: str,
    percent: bool = False,
    values_are_percent: bool = False,
) -> str:
    width, height = 620, 190
    left, top, chart_width = 190, 42, 390
    values = [getattr(result, attr) for result in results]
    finite_values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite_values:
        return f"<section class='chart'><h3>{html.escape(title)}</h3><p>Нет данных для построения.</p></section>"
    maximum = max(finite_values)
    if maximum <= 0:
        maximum = 1.0
    rows = []
    for index, result in enumerate(results):
        value = getattr(result, attr)
        y = 55 + index * 58
        if value is None:
            width_value = 0
            label = "нет данных"
        else:
            width_value = max(0.0, min(chart_width, float(value) / maximum * chart_width))
            if percent:
                shown_percent = float(value) if values_are_percent else float(value) * 100
                label = f"{shown_percent:.1f}%"
            else:
                label = f"{float(value):.3f} с"
        rows.append(
            f"<text x='12' y='{y + 17}' class='axis-label'>{html.escape(result.algorithm)}</text>"
            f"<rect x='{left}' y='{y}' width='{chart_width}' height='25' rx='5' class='bar-bg'/>"
            f"<rect x='{left}' y='{y}' width='{width_value:.1f}' height='25' rx='5' class='bar'/>"
            f"<text x='{min(left + width_value + 8, 570):.1f}' y='{y + 17}' class='value'>{label}</text>"
        )
    return (
        f"<section class='chart'><h3>{html.escape(title)}</h3>"
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='{html.escape(title)}'>"
        + "".join(rows)
        + "</svg></section>"
    )


def write_html_report(
    output_path: Path,
    reference_profile: DocumentProfile,
    results: Sequence[AlgorithmResult],
    config: EvaluationConfig,
) -> None:
    metric_rows = [
        ("Субтитров", "cue_count", "int"),
        ("Precision границ", "boundary_precision", "pct"),
        ("Recall границ", "boundary_recall", "pct"),
        ("F1 границ", "boundary_f1", "pct"),
        ("Совпало / найдено / эталон границ", "boundary_counts", "counts"),
        ("MAE совпавших начальных границ, с", "start_mae_seconds", "sec"),
        ("MAE совпавших конечных границ, с", "end_mae_seconds", "sec"),
        ("Timing MAE совпавших границ, с", "timing_mae_seconds", "sec"),
        ("Субтитры с допустимой длительностью", "duration_ok_pct", "plain_pct"),
        ("Субтитры с допустимой длиной строк", "line_length_ok_pct", "plain_pct"),
        ("Средний CPS", "cps_mean", "float"),
        ("Максимальный CPS", "cps_max", "float"),
        ("Субтитры с допустимым CPS", "cps_ok_pct", "plain_pct"),
        ("Максимальная длина строки", "max_line_length", "int"),
        ("Количество наложений", "overlap_count", "int"),
        ("Суммарная длительность наложений, с", "overlap_total_seconds", "sec"),
        ("Границы после знаков препинания, %", "punctuation_alignment_pct", "plain_pct"),
        ("Границы в паузах, %", "pause_alignment_pct", "plain_pct"),
        ("Одновременно в паузе и после пунктуации, %", "punctuation_pause_overlap_pct", "plain_pct"),
        ("Одновременно в паузе и после пунктуации: совпало / всего", "punctuation_pause_overlap_counts", "overlap_counts"),
        ("Естественные границы (пауза или пунктуация), %", "natural_boundary_alignment_pct", "plain_pct"),
        ("Естественные границы: совпало / всего", "natural_boundary_counts", "natural_counts"),
        ("Время выполнения алгоритма, с", "runtime_seconds", "sec"),
    ]

    def cell(value, kind):
        if value is None:
            return "—"
        if kind == "pct":
            return f"{value * 100:.1f}%"
        if kind == "counts":
            return f"{value.matched_boundaries} / {value.candidate_boundaries} / {value.reference_boundaries}"
        if kind == "natural_counts":
            return f"{value.natural_boundary_matches} / {value.natural_boundary_count}"
        if kind == "overlap_counts":
            return f"{value.punctuation_pause_overlap_matches} / {value.natural_boundary_count}"
        if kind == "plain_pct":
            return f"{value:.1f}%"
        if kind == "sec":
            return f"{value:.3f}"
        if kind == "float":
            return f"{value:.2f}"
        return str(value)

    headers = "<th>Метрика</th>" + "".join(
        f"<th>{html.escape(result.algorithm)}</th>" for result in results
    )
    body_rows = []
    for label, attr, kind in metric_rows:
        cells = "".join(
            f"<td>{cell(result if kind in ('counts', 'natural_counts', 'overlap_counts') else getattr(result, attr), kind)}</td>"
            for result in results
        )
        body_rows.append(f"<tr><th scope='row'>{html.escape(label)}</th>{cells}</tr>")

    reference_summary = (
        f"{reference_profile.cue_count} субтитров; средняя длительность "
        f"{reference_profile.duration_mean:.3f} с; средний CPS {reference_profile.cps_mean:.2f}."
        if reference_profile.duration_mean is not None and reference_profile.cps_mean is not None
        else f"{reference_profile.cue_count} субтитров."
    )
    charts = "".join([
        _svg_bar_chart("F1 по границам (выше — лучше)", results, "boundary_f1", percent=True),
        _svg_bar_chart(
            "Естественные границы (выше — лучше)",
            results,
            "natural_boundary_alignment_pct",
            percent=True,
            values_are_percent=True,
        ),
        _svg_bar_chart("Средний CPS (ниже — легче читать)", results, "cps_mean"),
        _svg_bar_chart("Timing MAE (ниже — точнее)", results, "timing_mae_seconds"),
    ])

    document = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Отчёт оценки субтитров</title>
<style>
:root {{ color-scheme: light; --ink:#192230; --muted:#607080; --line:#dce3eb; --panel:#f6f8fb; --accent:#2864dc; }}
* {{ box-sizing:border-box; }} body {{ margin:0; padding:32px 18px; font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; color:var(--ink); background:#eef2f6; }}
main {{ max-width:1100px; margin:auto; }} h1 {{ margin:0 0 8px; font-size:28px; }} h2 {{ margin:28px 0 12px; font-size:20px; }} h3 {{ margin:0 0 10px; font-size:16px; }} .muted {{ color:var(--muted); }} .panel {{ background:white; border:1px solid var(--line); border-radius:14px; padding:20px; margin:16px 0; }}
table {{ width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }} th,td {{ padding:10px 12px; text-align:left; border-bottom:1px solid var(--line); }} thead th {{ background:var(--panel); }} tbody th {{ font-weight:550; }} .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:14px; }} .chart {{ min-width:0; background:white; border:1px solid var(--line); border-radius:14px; padding:16px; }} svg {{ width:100%; height:auto; overflow:visible; }} .axis-label {{ font:13px system-ui; fill:var(--ink); }} .value {{ font:12px system-ui; fill:var(--muted); }} .bar-bg {{ fill:#e9eef5; }} .bar {{ fill:var(--accent); }} .note {{ padding:13px 15px; background:var(--panel); border-radius:10px; color:var(--muted); }}
@media(max-width:650px) {{ body {{ padding:18px 8px; }} .panel {{ padding:12px; overflow-x:auto; }} table {{ min-width:620px; }} h1 {{ font-size:23px; }} }}
</style></head><body><main>
<h1>Сравнение алгоритмов формирования субтитров</h1>
<p class="muted">Автоматический отчёт модуля evaluation.py</p>
<section class="panel"><h2>Параметры эксперимента</h2>
<p><b>Эталон:</b> {html.escape(reference_summary)}</p>
<p><b>Допуск границы:</b> ±{config.boundary_tolerance:.3f} с.</p>
<p><b>Пороги читаемости:</b> длительность {config.min_duration:g}–{config.max_duration:g} с; максимум {config.max_chars_per_line} символов в строке; CPS ≤ {config.max_cps:g}.</p>
<p><b>Анализ естественных границ:</b> допуск к границе между словами ASR ±{config.asr_boundary_tolerance:.3f} с; пауза от {config.pause_threshold:.2f} с.</p>
</section>
<section class="panel"><h2>Сводная таблица</h2><table><thead><tr>{headers}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></section>
<h2>Графики</h2><div class="charts">{charts}</div>
<section class="panel"><h2>Как читать результаты</h2>
<p>Precision показывает долю найденных алгоритмом границ, совпавших с эталоном; Recall — долю эталонных границ, найденных алгоритмом; F1 объединяет эти показатели.</p>
<p>MAE рассчитан по внутренним начальным и конечным границам, которые удалось взаимно-однозначно сопоставить с эталоном в пределах допуска ±{config.boundary_tolerance:.3f} с. Это показывает временную точность успешно найденных границ. Лишние и пропущенные границы учитываются отдельно через Precision, Recall и F1. В строке «Совпало / найдено / эталон» показаны число совпавших границ, общее число границ алгоритма и число эталонных границ.</p>
<p>Показатель «Естественные границы» — доля внутренних границ субтитров, которые с учётом допуска ±{config.asr_boundary_tolerance:.3f} с приходятся на границу между соседними словами ASR и при этом находятся после знака препинания либо в паузе не короче {config.pause_threshold:.2f} с. Пунктуация и паузы также показаны отдельно. Чем выше доля, тем чаще алгоритм завершает субтитр в месте, которое поддерживается структурой распознанной речи.</p>
<p>Показатель «Одновременно в паузе и после пунктуации» — число и доля границ, которые одновременно удовлетворяют обоим условиям. Он показывает пересечение двух предыдущих категорий. Поэтому для проверки расчёта должно выполняться: естественные границы = пунктуация + паузы − пересечение.</p>
<p class="note">Пороги длительности, длины строки и CPS — настраиваемые рабочие значения для пилотного эксперимента. Их нужно окончательно обосновать и зафиксировать в методике до обработки всей выборки.</p>
<p class="note">Оценка естественных границ использует тот же ASR JSON с пословными таймкодами, который был входом для обоих алгоритмов. Она не доказывает смысловую правильность разбиения: пауза и пунктуация служат автоматическими приближёнными признаками естественной границы. Текст субтитров по словам не сравнивается.</p>
</section></main></body></html>"""
    output_path.write_text(document, encoding="utf-8")


def write_outputs(
    out_dir: Path,
    reference_cues: Sequence[Cue],
    reference_profile: DocumentProfile,
    results: Sequence[AlgorithmResult],
    config: EvaluationConfig,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "config": asdict(config),
        "reference_profile": asdict(reference_profile),
        "results": [asdict(result) for result in results],
        "notes": [
            "Оцениваются сегментация и синхронизация, текстовое совпадение не оценивается.",
            "Boundary metrics use internal cue starts and ends, excluding the first start and final end.",
            "Timing MAE is calculated only for internal starts/ends successfully matched within boundary_tolerance; unmatched boundaries are reflected in Precision/Recall/F1.",
            "Readability thresholds are configurable working values and require methodological justification.",
        ],
    }
    (out_dir / "evaluation.json").write_text(
        json.dumps(_round_floats(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    csv_fields = list(asdict(results[0]).keys()) if results else []
    with (out_dir / "evaluation.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, delimiter=";")
        if csv_fields:
            writer.writeheader()
            for result in results:
                writer.writerow(_round_floats(asdict(result)))

    write_html_report(out_dir / "evaluation_report.html", reference_profile, results, config)


def measure_callable(function: Callable[..., T], *args, **kwargs) -> tuple[T, float]:
    """Утилита для будущей интеграции: возвращает результат и время выполнения функции."""
    start = perf_counter()
    result = function(*args, **kwargs)
    elapsed = perf_counter() - start
    return result, elapsed


def run_self_tests() -> None:
    # Парсер должен поддерживать запятые, точки, многострочный текст и BOM.
    sample = "\ufeff1\n00:00:00,000 --> 00:00:01,000\nПервая строка\nВторая строка\n\n2\n00:00:01.100 --> 00:00:02.500\nВторой субтитр\n"
    parsed = parse_srt_text(sample, "self-test")
    assert len(parsed) == 2
    assert parsed[0].text == "Первая строка\nВторая строка"
    assert abs(parsed[1].start - 1.1) < 1e-9

    # Матчинг должен быть one-to-one и не использовать границу дважды.
    matched = _optimal_ordered_match([1.0, 1.2, 4.0], [1.1, 4.1], 0.2)
    assert matched.tp == 2, matched
    assert matched.fp == 1 and matched.fn == 0

    # Естественная граница распознаётся по пунктуации и/или паузе.
    natural_words = [
        SpeechWord("Привет.", 0.0, 0.5),
        SpeechWord("Как", 0.9, 1.1),
        SpeechWord("дела", 1.1, 1.4),
    ]
    natural_cues = [
        Cue(1, 0.0, 0.6, "Привет."),
        Cue(2, 0.8, 1.4, "Как дела"),
    ]
    natural = measure_natural_boundaries(natural_cues, natural_words, EvaluationConfig())
    assert natural.boundary_count == 1
    assert natural.punctuation_matches == 1
    assert natural.pause_matches == 1
    assert natural.punctuation_pause_overlap_matches == 1
    assert natural.natural_matches == 1

    # Проверяем формулу объединения: P(A ∪ B) = P(A) + P(B) - P(A ∩ B).
    mixed_words = [
        SpeechWord("Да.", 0.0, 0.2),
        SpeechWord("Нет", 0.25, 0.45),
        SpeechWord("Ладно", 1.0, 1.3),
    ]
    mixed_cues = [
        Cue(1, 0.0, 0.2, "Да."),
        Cue(2, 0.25, 0.45, "Нет"),
        Cue(3, 0.8, 1.3, "Ладно"),
    ]
    mixed = measure_natural_boundaries(mixed_cues, mixed_words, EvaluationConfig())
    assert mixed.punctuation_matches == 1
    assert mixed.pause_matches == 1
    assert mixed.punctuation_pause_overlap_matches == 0
    assert mixed.natural_matches == 2
    assert mixed.natural_matches == (
        mixed.punctuation_matches + mixed.pause_matches
        - mixed.punctuation_pause_overlap_matches
    )

    # Совпадающие алгоритм и эталон должны давать идеальный F1 и нулевой MAE.
    config = EvaluationConfig(boundary_tolerance=0.5)
    reference = parse_srt_text(
        "1\n00:00:00,000 --> 00:00:01,000\nA\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nB\n"
    )
    result = evaluate_algorithm("Тест", reference, reference, config)
    assert result.boundary_f1 == 1.0
    assert result.timing_mae_seconds == 0.0
    assert result.overlap_count == 0

    # Проверка наложения и показателей длительности/строк/CPS.
    overlapping = parse_srt_text(
        "1\n00:00:00,000 --> 00:00:01,500\n" + ("A" * 50) + "\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nB\n"
    )
    profile = _profile(overlapping, EvaluationConfig())
    assert profile.overlap_count == 1
    assert profile.max_line_length == 50
    print("Все встроенные тесты пройдены.")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Сравнение baseline и combined SRT с эталонным reference.srt."
    )
    parser.add_argument("--reference", help="Путь к эталонному reference.srt")
    parser.add_argument("--baseline", help="Путь к baseline.srt")
    parser.add_argument("--combined", help="Путь к combined.srt")
    parser.add_argument("--out-dir", default="experiment_results", help="Папка для отчётов")
    parser.add_argument("--boundary-tolerance", type=float, default=0.5, help="Допуск сопоставления границ в секундах (по умолчанию 0.5)")
    parser.add_argument("--min-duration", type=float, default=1.0, help="Минимальная допустимая длительность субтитра в секундах")
    parser.add_argument("--max-duration", type=float, default=7.0, help="Максимальная допустимая длительность субтитра в секундах")
    parser.add_argument("--max-line-chars", type=int, default=42, help="Максимальное число символов в одной явно заданной строке")
    parser.add_argument("--max-cps", type=float, default=20.0, help="Максимальная скорость чтения в символах/сек")
    parser.add_argument("--asr-json", help="JSON ASR с массивом words и пословными start/end (для оценки естественных границ)")
    parser.add_argument("--asr-boundary-tolerance", type=float, default=0.25, help="Допуск сопоставления границы субтитра с промежутком между словами ASR")
    parser.add_argument("--pause-threshold", type=float, default=0.35, help="Минимальная пауза между словами, считающаяся естественной границей")
    parser.add_argument("--baseline-runtime", type=float, help="Измеренное время работы базового алгоритма в секундах")
    parser.add_argument("--combined-runtime", type=float, help="Измеренное время работы комбинированного алгоритма в секундах")
    parser.add_argument("--self-test", action="store_true", help="Запустить встроенные проверки и выйти")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_tests()
        return 0

    missing = [name for name in ("reference", "baseline", "combined") if not getattr(args, name)]
    if missing:
        parser.error("Для оценки укажи все три файла: --reference, --baseline и --combined.")

    config = EvaluationConfig(
        boundary_tolerance=args.boundary_tolerance,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        max_chars_per_line=args.max_line_chars,
        max_cps=args.max_cps,
        asr_boundary_tolerance=args.asr_boundary_tolerance,
        pause_threshold=args.pause_threshold,
    )
    try:
        config.validate()
        reference = load_srt(args.reference)
        baseline = load_srt(args.baseline)
        combined = load_srt(args.combined)
        asr_words = load_asr_words(args.asr_json) if args.asr_json else None

        reference_profile = _profile(reference, config)
        results = [
            evaluate_algorithm(
                "Базовый", baseline, reference, config, args.baseline_runtime, asr_words
            ),
            evaluate_algorithm(
                "Комбинированный", combined, reference, config, args.combined_runtime, asr_words
            ),
        ]
        print_console_report(reference_profile, results, config)
        out_dir = Path(args.out_dir)
        write_outputs(out_dir, reference, reference_profile, results, config)
        print(f"\nОтчёты сохранены в: {out_dir.resolve()}")
        print("Файлы: evaluation.csv, evaluation.json, evaluation_report.html")
        return 0
    except (OSError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
