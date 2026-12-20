"""Run both segmentation methods over saved ASR JSON files and score them.

Expected directory layout:
  experiment/asr_results/clip_01.json
  experiment/reference_srt/clip_01.srt

The same ASR JSON is passed to both algorithms, so the comparison isolates
subtitle segmentation rather than differences in speech recognition.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from evaluation import EvaluationConfig, evaluate_segments, read_srt
from subtitle_algorithms import (
    CombinedConfig,
    combined_segmentation,
    fixed_word_segmentation,
    groq_words_from_response,
    write_srt,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнение алгоритмов сегментации субтитров")
    parser.add_argument("--asr-dir", default="experiment/asr_results")
    parser.add_argument("--reference-dir", default="experiment/reference_srt")
    parser.add_argument("--output-dir", default="experiment/predictions")
    parser.add_argument("--report", default="experiment/results.csv")
    parser.add_argument("--baseline-words", type=int, default=2)
    parser.add_argument("--max-words", type=int, default=5)
    parser.add_argument("--max-chars", type=int, default=32)
    parser.add_argument("--pause", type=float, default=0.55)
    parser.add_argument("--min-duration", type=float, default=0.70)
    parser.add_argument("--max-duration", type=float, default=3.0)
    parser.add_argument("--max-cps", type=float, default=18.0)
    parser.add_argument("--boundary-tolerance", type=float, default=0.35)
    args = parser.parse_args()

    asr_dir = Path(args.asr_dir)
    reference_dir = Path(args.reference_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    asr_files = sorted(asr_dir.glob("*.json"))
    if not asr_files:
        parser.error(f"В {asr_dir} нет JSON-файлов с результатами распознавания")

    combined_config = CombinedConfig(
        max_words=args.max_words,
        max_chars=args.max_chars,
        pause_threshold=args.pause,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        max_cps=args.max_cps,
    )
    evaluation_config = EvaluationConfig(
        boundary_tolerance=args.boundary_tolerance,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        max_chars=args.max_chars,
        max_cps=args.max_cps,
    )

    rows: list[dict] = []
    for asr_file in asr_files:
        reference_file = reference_dir / f"{asr_file.stem}.srt"
        if not reference_file.exists():
            print(f"[ПРОПУСК] Не найден эталон: {reference_file}")
            continue

        response = json.loads(asr_file.read_text(encoding="utf-8"))
        words = groq_words_from_response(response)
        reference = read_srt(reference_file)
        if not reference:
            print(f"[ПРОПУСК] Эталонный SRT пуст или повреждён: {reference_file}")
            continue

        algorithms = {
            "baseline": lambda: fixed_word_segmentation(words, args.baseline_words),
            "combined": lambda: combined_segmentation(words, combined_config),
        }
        for algorithm_name, algorithm in algorithms.items():
            started = time.perf_counter()
            segments = algorithm()
            elapsed = time.perf_counter() - started
            prediction_file = output_dir / f"{asr_file.stem}.{algorithm_name}.srt"
            write_srt(segments, prediction_file)
            metrics = evaluate_segments(
                segments,
                reference,
                config=evaluation_config,
                processing_seconds=elapsed,
            )
            rows.append({
                "video": asr_file.stem,
                "algorithm": algorithm_name,
                "baseline_words": args.baseline_words,
                "combined_max_words": args.max_words,
                "combined_max_chars": args.max_chars,
                "pause_threshold_s": args.pause,
                "min_duration_s": args.min_duration,
                "max_duration_s": args.max_duration,
                "max_cps": args.max_cps,
                "boundary_tolerance_s": args.boundary_tolerance,
                **metrics,
            })
            print(
                f"{asr_file.stem} | {algorithm_name}: "
                f"F1={metrics['f1']:.3f}, "
                f"mean CPS={metrics['mean_cps']}, "
                f"time={elapsed:.4f}s"
            )

    if not rows:
        parser.error("Не удалось обработать ни одного видео: проверьте пары ASR JSON и reference SRT")

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with report_path.open("w", newline="", encoding="utf-8-sig") as report:
        writer = csv.DictWriter(report, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nГотово. Предсказания: {output_dir}; таблица метрик: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
