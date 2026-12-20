# Free AI Dynamic Subtitles

Веб-приложение на Streamlit для распознавания речи через Groq Whisper и автоматического
формирования динамических субтитров с последующим вшиванием в видео через FFmpeg.

## Возможности

- Загрузка видео MP4, MOV, AVI и MKV.
- Извлечение аудиодорожки FFmpeg.
- Распознавание речи через Groq API (`whisper-large-v3`) с пословными временными метками.
- Базовый алгоритм: объединение фиксированного количества слов.
- Комбинированный алгоритм: учёт пауз, пунктуации, длины строки, длительности и CPS.
- Режим сравнения обоих алгоритмов на одном результате распознавания.
- Экспорт SRT и MP4.
- Отдельный скрипт для воспроизводимого экспериментального сравнения.

## Облачный запуск (Groq API)

1. Склонируйте репозиторий:

   ```bash
   git clone https://github.com/zthxoi/Free-ai-dynamic-subtitles.git
   cd Free-ai-dynamic-subtitles
   ```

2. Создайте и активируйте виртуальное окружение (необязательно для Streamlit Cloud):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\\Scripts\\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. Установите Python-зависимости:

   ```bash
   pip install -r requirements.txt
   ```

4. Установите FFmpeg. В Streamlit Community Cloud системная зависимость задаётся
   в `packages.txt`; локально FFmpeg должен быть доступен в PATH.

5. Добавьте API-ключ в Streamlit Secrets (`Settings -> Secrets`):

   ```toml
   GROQ_API_KEY = "gsk_..."
   ```

6. Запустите облачную версию локально для проверки:

   ```bash
   streamlit run Free-ai-dynamic-subtitles.py
   ```

   В репозитории имя главного файла именно `Free-ai-dynamic-subtitles.py`, а не `app.py`.

## Локальная версия Whisper

Дополнительный скрипт `Free-ai-dynamic-subtitles-for-users.py` использует локальную
модель Hugging Face / PyTorch. Для него предназначен отдельный набор зависимостей:

```bash
pip install -r requirements-local.txt
streamlit run Free-ai-dynamic-subtitles-for-users.py
```

Для комфортной работы локальной модели желательно наличие совместимого GPU. Облачный
вариант Groq не требует локального скачивания весов Whisper.

## Эксперимент

Подробная инструкция, структура данных и описание метрик находятся в `experiment/README.md`.
Для запуска сравнения алгоритмов на подготовленных JSON-файлах распознавания:

```bash
python run_experiment.py
```

## Безопасность

Не добавляйте API-ключи в исходный код, README или GitHub. Храните их в Streamlit Secrets
или в локальном переменном окружении, исключённом из Git.

> Примечание: текущая реализация двух алгоритмов и экспериментальный режим
> подключены к облачному приложению `Free-ai-dynamic-subtitles.py`. Локальный
> скрипт `Free-ai-dynamic-subtitles-for-users.py` сохранён как прежняя отдельная
> реализация Whisper и пока не синхронизирован с новым интерфейсом алгоритмов.
