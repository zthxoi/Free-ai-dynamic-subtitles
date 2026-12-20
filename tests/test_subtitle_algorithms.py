from pathlib import Path

from evaluation import EvaluationConfig, evaluate_segments, read_srt
from subtitle_algorithms import (
    CombinedConfig,
    Word,
    combined_segmentation,
    fixed_word_segmentation,
    write_srt,
    groq_words_from_response,
)


def sample_words():
    return [
        {"word": "Сегодня", "start": 0.0, "end": 0.42},
        {"word": "мы", "start": 0.44, "end": 0.56},
        {"word": "поговорим", "start": 0.60, "end": 1.18},
        {"word": "о", "start": 1.22, "end": 1.28},
        {"word": "субтитрах.", "start": 1.30, "end": 2.05},
        {"word": "Затем", "start": 2.90, "end": 3.30},
        {"word": "проверим", "start": 3.32, "end": 3.80},
        {"word": "алгоритм.", "start": 3.84, "end": 4.50},
    ]


def test_fixed_segmentation_groups_words_by_limit():
    result = fixed_word_segmentation(sample_words(), max_words=2)
    assert [segment.text for segment in result] == [
        "Сегодня мы", "поговорим о", "субтитрах. Затем", "проверим алгоритм."
    ]


def test_combined_segmentation_splits_after_sentence_and_pause():
    result = combined_segmentation(
        sample_words(),
        CombinedConfig(max_words=5, max_chars=60, pause_threshold=0.5,
                       min_duration=0.4, max_duration=4.0, max_cps=40),
    )
    texts = [segment.text for segment in result]
    assert texts[0] == "Сегодня мы поговорим о субтитрах."
    assert texts[1] == "Затем проверим алгоритм."


def test_combined_segmentation_obeys_line_length():
    result = combined_segmentation(
        sample_words(),
        CombinedConfig(max_words=5, max_chars=12, pause_threshold=5,
                       min_duration=0.4, max_duration=4.0, max_cps=100),
    )
    assert all(len(segment.text) <= 12 or len(segment.text.split()) == 1 for segment in result)


def test_write_and_read_srt_roundtrip(tmp_path: Path):
    segments = fixed_word_segmentation(sample_words(), max_words=3)
    output = tmp_path / "sample.srt"
    write_srt(segments, output)
    loaded = read_srt(output)
    assert len(loaded) == len(segments)
    assert loaded[0].text == segments[0].text
    assert abs(loaded[0].start - segments[0].start) <= 0.001


def test_evaluation_perfect_reference_has_perfect_boundary_scores():
    reference = fixed_word_segmentation(sample_words(), max_words=2)
    metrics = evaluate_segments(reference, reference, EvaluationConfig())
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["mean_start_error_s"] == 0.0
    assert metrics["mean_end_error_s"] == 0.0
    assert metrics["temporal_overlaps"] == 0


def test_groq_word_extractor_rejects_phrase_only_response():
    try:
        groq_words_from_response({"segments": [{"text": "целиком фраза", "start": 0, "end": 1}]})
    except ValueError as error:
        assert "пословные" in str(error)
    else:
        raise AssertionError("Ожидалась ошибка для ответа без пословных тайм-кодов")
