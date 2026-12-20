# -*- coding: utf-8 -*-
"""Запуск обновлённого evaluation.py из IDLE без аргументов командной строки.

Положите этот файл рядом с evaluation.py, тремя SRT-файлами и Groq JSON.
В IDLE откройте его и нажмите F5 (Run Module).
"""
from pathlib import Path
from evaluation import main

# Имена файлов в этой же папке. При необходимости измените только эти строки.
BASE_DIR = Path(__file__).resolve().parent
REFERENCE = BASE_DIR / "reference.srt"
BASELINE = BASE_DIR / "baseline.srt"
COMBINED = BASE_DIR / "combined.srt"
ASR_JSON = BASE_DIR / "asr.json"  # Переименуйте сюда JSON Groq или укажите его имя ниже.
OUTPUT_DIR = BASE_DIR / "experiment_results"


def run():
    arguments = [
        "--reference", str(REFERENCE),
        "--baseline", str(BASELINE),
        "--combined", str(COMBINED),
        "--out-dir", str(OUTPUT_DIR),
        "--asr-json", str(ASR_JSON),
    ]
    return main(arguments)


if __name__ == "__main__":
    raise SystemExit(run())
