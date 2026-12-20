import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import requests
import streamlit as st

from subtitle_algorithms import (
    CombinedConfig,
    combined_segmentation,
    fixed_word_segmentation,
    groq_words_from_response,
    write_srt,
)


# API key is stored in Streamlit Cloud -> App settings -> Secrets.
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    st.error('Добавьте GROQ_API_KEY в Secrets приложения Streamlit Cloud.')
    st.stop()

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_MODEL = "whisper-large-v3"


def run_ffmpeg(command: list[str]) -> None:
    """Run FFmpeg and surface its actual error instead of hiding failures."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg не найден. Установите FFmpeg и добавьте его в PATH.") from exc
    if result.returncode != 0:
        details = (result.stderr or result.stdout or "Неизвестная ошибка FFmpeg").strip()
        raise RuntimeError(f"Ошибка FFmpeg: {details[-2500:]}")


def extract_audio(video_path: str, audio_path: str) -> None:
    command = [
        "ffmpeg", "-y", "-i", video_path, "-vn",
        "-ar", "16000", "-ac", "1", "-b:a", "64k", audio_path,
    ]
    run_ffmpeg(command)
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        raise RuntimeError("FFmpeg не создал аудиофайл. Проверьте исходное видео.")


def query_groq_whisper(audio_path: str) -> dict:
    """Send audio to Groq and request word-level timestamps."""
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    data = {
        "model": GROQ_MODEL,
        "response_format": "verbose_json",
        "timestamp_granularities[]": "word",
        "temperature": "0.0",
    }
    with open(audio_path, "rb") as audio_file:
        files = {"file": (Path(audio_path).name, audio_file, "audio/mpeg")}
        try:
            response = requests.post(
                GROQ_TRANSCRIPTION_URL,
                headers=headers,
                files=files,
                data=data,
                timeout=(15, 300),
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Не удалось связаться с Groq API: {exc}") from exc

    if response.status_code != 200:
        raise RuntimeError(f"Groq API вернул ошибку {response.status_code}: {response.text[:1500]}")
    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError("Groq API вернул ответ, который не удалось прочитать как JSON.") from exc


def burn_subtitles(video_in: str, srt_file: str, video_out: str) -> None:
    style = (
        "FontName=Arial,FontSize=26,Bold=1,PrimaryColour=&H00FFFF,"
        "OutlineColour=&H000000,BorderStyle=1,Outline=3,Alignment=2"
    )
    # Escape characters interpreted by FFmpeg's filter parser.
    escaped_srt = srt_file.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    video_filter = f"subtitles=filename='{escaped_srt}':force_style='{style}'"
    run_ffmpeg([
        "ffmpeg", "-y", "-i", video_in,
        "-vf", video_filter,
        "-c:a", "copy", video_out,
    ])
    if not os.path.exists(video_out) or os.path.getsize(video_out) == 0:
        raise RuntimeError("FFmpeg не создал итоговое видео.")


# -------------------------- Streamlit interface --------------------------
st.set_page_config(page_title="AI Dynamic Subtitles", layout="centered")
st.title("Автоматический генератор динамических субтитров")
st.caption("Распознавание речи: Groq API / Whisper large-v3")

st.sidebar.header("Алгоритм формирования субтитров")
algorithm = st.sidebar.radio(
    "Режим обработки",
    [
        "Базовый — фиксированное количество слов",
        "Комбинированный — с учётом читаемости",
        "Сравнить оба алгоритма",
    ],
)

if algorithm in ("Базовый — фиксированное количество слов", "Сравнить оба алгоритма"):
    baseline_max_words = st.sidebar.slider(
        "Слов в одном блоке (базовый)", min_value=1, max_value=5, value=2
    )
else:
    baseline_max_words = 2

if algorithm in ("Комбинированный — с учётом читаемости", "Сравнить оба алгоритма"):
    st.sidebar.subheader("Параметры комбинированного алгоритма")
    combined_max_words = st.sidebar.slider("Максимум слов", 1, 5, 5)
    combined_max_chars = st.sidebar.slider("Максимум символов в строке", 15, 60, 32)
    pause_threshold = st.sidebar.slider("Порог паузы (сек.)", 0.20, 1.50, 0.55, 0.05)
    min_duration = st.sidebar.slider("Минимальная длительность (сек.)", 0.30, 1.40, 0.70, 0.05)
    max_duration = st.sidebar.slider("Максимальная длительность (сек.)", 1.50, 6.00, 3.00, 0.10)
    max_cps = st.sidebar.slider("Максимальная скорость чтения (симв./сек.)", 8.0, 30.0, 18.0, 0.5)
else:
    combined_max_words = 5
    combined_max_chars = 32
    pause_threshold = 0.55
    min_duration = 0.70
    max_duration = 3.00
    max_cps = 18.0

uploaded_file = st.file_uploader(
    "Загрузите видео",
    type=["mp4", "mov", "avi", "mkv"],
    help="Видео будет обработано на сервере приложения.",
)

if uploaded_file is not None:
    st.video(uploaded_file)
    if st.button("Обработать видео", type="primary", use_container_width=True):
        processing_started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="dynamic_subtitles_") as work_dir:
            input_path = os.path.join(work_dir, "input_video")
            audio_path = os.path.join(work_dir, "audio.mp3")
            with open(input_path, "wb") as target:
                target.write(uploaded_file.getbuffer())

            try:
                with st.spinner("Извлекаем аудио, распознаём речь и формируем субтитры..."):
                    extract_audio(input_path, audio_path)
                    api_result = query_groq_whisper(audio_path)
                    words = groq_words_from_response(api_result)

                    st.info(f"Распознано слов с временными метками: {len(words)}")
                    outputs = []

                    if algorithm in (
                        "Базовый — фиксированное количество слов",
                        "Сравнить оба алгоритма",
                    ):
                        baseline_segments = fixed_word_segmentation(words, baseline_max_words)
                        baseline_srt = os.path.join(work_dir, "baseline.srt")
                        baseline_video = os.path.join(work_dir, "baseline.mp4")
                        write_srt(baseline_segments, baseline_srt)
                        burn_subtitles(input_path, baseline_srt, baseline_video)
                        outputs.append(("Базовый алгоритм", baseline_video, baseline_srt))

                    if algorithm in (
                        "Комбинированный — с учётом читаемости",
                        "Сравнить оба алгоритма",
                    ):
                        config = CombinedConfig(
                            max_words=combined_max_words,
                            max_chars=combined_max_chars,
                            pause_threshold=pause_threshold,
                            min_duration=min_duration,
                            max_duration=max_duration,
                            max_cps=max_cps,
                        )
                        combined_segments = combined_segmentation(words, config)
                        combined_srt = os.path.join(work_dir, "combined.srt")
                        combined_video = os.path.join(work_dir, "combined.mp4")
                        write_srt(combined_segments, combined_srt)
                        burn_subtitles(input_path, combined_srt, combined_video)
                        outputs.append(("Комбинированный алгоритм", combined_video, combined_srt))

                total_seconds = time.perf_counter() - processing_started
                st.success(f"Обработка завершена за {total_seconds:.2f} с.")
                for label, video_path, srt_path in outputs:
                    st.subheader(label)
                    st.video(video_path)
                    with open(video_path, "rb") as video_file:
                        st.download_button(
                            f"Скачать видео — {label}",
                            data=video_file.read(),
                            file_name=f"{Path(uploaded_file.name).stem}_{'baseline' if 'Базовый' in label else 'combined'}.mp4",
                            mime="video/mp4",
                            key=f"download_video_{label}",
                        )
                    with open(srt_path, "rb") as srt_file:
                        st.download_button(
                            f"Скачать SRT — {label}",
                            data=srt_file.read(),
                            file_name=f"{Path(uploaded_file.name).stem}_{'baseline' if 'Базовый' in label else 'combined'}.srt",
                            mime="application/x-subrip",
                            key=f"download_srt_{label}",
                        )
                with st.expander("Параметры распознавания"):
                    st.write({
                        "model": GROQ_MODEL,
                        "recognized_words": len(words),
                        "algorithm_mode": algorithm,
                        "processing_seconds": round(total_seconds, 3),
                    })
                    st.download_button(
                        "Скачать результат распознавания (JSON)",
                        data=json.dumps(api_result, ensure_ascii=False, indent=2).encode("utf-8"),
                        file_name=f"{Path(uploaded_file.name).stem}_asr.json",
                        mime="application/json",
                    )
            except Exception as error:
                st.error(f"Не удалось обработать видео: {error}")
