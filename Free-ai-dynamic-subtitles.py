import hashlib
import json
import os
import shutil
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
    key="video_uploader",
)


def cleanup_result(result: dict | None) -> None:
    """Remove files belonging to an old result, if they still exist."""
    if not result:
        return
    work_dir = result.get("work_dir")
    if work_dir and os.path.isdir(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)


# Streamlit reruns the script after widget interactions, including downloads.
# Keep generated files in a per-session temporary directory and remember its
# path in session_state so the preview/download controls survive those reruns.
if "active_upload_fingerprint" not in st.session_state:
    st.session_state.active_upload_fingerprint = None
if "processing_result" not in st.session_state:
    st.session_state.processing_result = None
if "processing_error" not in st.session_state:
    st.session_state.processing_error = None

if uploaded_file is not None:
    uploaded_bytes = uploaded_file.getvalue()
    upload_fingerprint = hashlib.sha256(uploaded_bytes).hexdigest()

    # A different source video invalidates the previous result. Downloading
    # files does not change this fingerprint, so the result remains visible.
    if upload_fingerprint != st.session_state.active_upload_fingerprint:
        cleanup_result(st.session_state.processing_result)
        st.session_state.processing_result = None
        st.session_state.processing_error = None
        st.session_state.active_upload_fingerprint = upload_fingerprint

    st.subheader("Исходное видео")
    st.video(uploaded_bytes)

    if st.button("Обработать видео", type="primary", use_container_width=True):
        processing_started = time.perf_counter()
        work_dir = tempfile.mkdtemp(prefix="dynamic_subtitles_")
        source_suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
        input_path = os.path.join(work_dir, f"input_video{source_suffix}")
        audio_path = os.path.join(work_dir, "audio.mp3")
        source_stem = Path(uploaded_file.name).stem or "video"

        try:
            with open(input_path, "wb") as target:
                target.write(uploaded_bytes)

            with st.spinner("Извлекаем аудио, распознаём речь и формируем субтитры..."):
                extract_audio(input_path, audio_path)
                api_result = query_groq_whisper(audio_path)
                words = groq_words_from_response(api_result)
                if not words:
                    raise RuntimeError("Groq не вернул слова с временными метками для этого видео.")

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
                    outputs.append({
                        "key": "baseline",
                        "label": "Базовый алгоритм",
                        "video_path": baseline_video,
                        "srt_path": baseline_srt,
                        "video_name": f"{source_stem}_baseline.mp4",
                        "srt_name": f"{source_stem}_baseline.srt",
                        "segments_count": len(baseline_segments),
                    })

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
                    outputs.append({
                        "key": "combined",
                        "label": "Комбинированный алгоритм",
                        "video_path": combined_video,
                        "srt_path": combined_srt,
                        "video_name": f"{source_stem}_combined.mp4",
                        "srt_name": f"{source_stem}_combined.srt",
                        "segments_count": len(combined_segments),
                    })

            total_seconds = time.perf_counter() - processing_started
            json_path = os.path.join(work_dir, f"{source_stem}_asr.json")
            with open(json_path, "w", encoding="utf-8") as json_file:
                json.dump(api_result, json_file, ensure_ascii=False, indent=2)

            # Store only paths and metadata in session state. The files remain
            # available after TemporaryDirectory would have been deleted.
            previous_result = st.session_state.processing_result
            st.session_state.processing_result = {
                "work_dir": work_dir,
                "upload_fingerprint": upload_fingerprint,
                "source_name": uploaded_file.name,
                "algorithm_mode": algorithm,
                "recognized_words": len(words),
                "processing_seconds": round(total_seconds, 3),
                "outputs": outputs,
                "json_path": json_path,
            }
            st.session_state.processing_error = None
            cleanup_result(previous_result)

        except Exception as error:
            cleanup_result({"work_dir": work_dir})
            st.session_state.processing_error = str(error)

    if st.session_state.processing_error:
        st.error(f"Не удалось обработать видео: {st.session_state.processing_error}")

    result = st.session_state.processing_result
    if result and result.get("upload_fingerprint") == upload_fingerprint:
        st.success(
            "Обработка завершена за "
            f"{result['processing_seconds']:.2f} с. "
            "Файлы останутся доступны, даже если скачать один из них."
        )
        st.caption(
            f"Результат для файла «{result['source_name']}» · "
            f"Распознано слов: {result['recognized_words']} · "
            f"Режим: {result['algorithm_mode']}"
        )

        for output in result["outputs"]:
            st.subheader(output["label"])
            if os.path.isfile(output["video_path"]):
                st.video(output["video_path"])
                with open(output["video_path"], "rb") as video_file:
                    st.download_button(
                        f"Скачать видео — {output['label']}",
                        data=video_file.read(),
                        file_name=output["video_name"],
                        mime="video/mp4",
                        key=f"download_video_{output['key']}",
                    )
            else:
                st.warning("Файл итогового видео больше не найден на сервере. Запустите обработку повторно.")

            if os.path.isfile(output["srt_path"]):
                with open(output["srt_path"], "rb") as srt_file:
                    st.download_button(
                        f"Скачать SRT — {output['label']}",
                        data=srt_file.read(),
                        file_name=output["srt_name"],
                        mime="application/x-subrip",
                        key=f"download_srt_{output['key']}",
                    )
            st.caption(f"Количество блоков субтитров: {output['segments_count']}")

        with st.expander("Параметры распознавания"):
            st.write({
                "model": GROQ_MODEL,
                "recognized_words": result["recognized_words"],
                "algorithm_mode": result["algorithm_mode"],
                "processing_seconds": result["processing_seconds"],
            })
            if os.path.isfile(result["json_path"]):
                with open(result["json_path"], "rb") as json_file:
                    st.download_button(
                        "Скачать результат распознавания (JSON)",
                        data=json_file.read(),
                        file_name=Path(result["json_path"]).name,
                        mime="application/json",
                        key="download_asr_json",
                    )
else:
    # The user removed the uploaded source file: clear the previous result.
    cleanup_result(st.session_state.processing_result)
    st.session_state.processing_result = None
    st.session_state.processing_error = None
    st.session_state.active_upload_fingerprint = None

