# koax

**`koax`** — детерминированный Python-пайплайн и CLI-инструмент для воспроизводимого синтеза немецких аудиокниг (*zero-shot* клонирование голоса на базе **F5-TTS**) с автоматической верификацией качества (ОТК) через **Faster-Whisper**.

* **Документация и аудио-демо:** [ec0blanco.github.io/koax](https://ec0blanco.github.io/koax/)
* **Исходный код:** [github.com/ec0blancO/koax](https://github.com/ec0blancO/koax)
* **Сборка витрины:** 
* `docs/build_demos.py` — скрипт автоматической предсборки: вытягивает тексты с Archive.org, выполняет DSP-очистку голосового эталона и подставляет данные в шаблоны сайта.
* `docs/index.qmd`, `docs/architecture.qmd`, `docs/_quarto.yml` — исходники интерактивной документации Quarto с аудиоплеерами.
* `.github/workflows/publish.yml` — CI/CD пайплайн GitHub Actions для рендера сайта и деплоя на GitHub Pages.

---

## Ключевые особенности

* **Композиционный конвейер (`|`):** узлы обработки объединяются в декларативную цепочку через перегруженный оператор `|`, а аудиофрагменты склеиваются с регулируемыми паузами (`+`) и фейдами (`~`).
* **Сетевой захват (`RemoteArchiveLoader`):** принимает только прямые HTTPS-ссылки из белого списка открытых архивов (`archive.org`, `gutenberg.org`, `zeno.org`, `wikimedia.org`), блокирует локальные пути и отсекает HTML-заглушки.
* **Фонетическая нормализация (`GermanProseNormalizer`):** очистка OCR-артефактов, раскрытие немецких сокращений (`z.B.`, `usw.`, `d.h.`, `bzw.`) и перевод дат и числительных в словесную форму (`num2words`, `de`).
* **Встроенный ASR-контроль качества (`@quality_gate`):** каждый синтезированный фрагмент проходит обратную транскрибацию через `Faster-Whisper` с расчётом нормализованного **WER** и автоматическим перезапуском при превышении порога ошибок или обнаружении заиканий.
* **Безопасность по умолчанию:** канонизация путей (`resolve_safe_path`), защита от SSRF, белый список репозиториев Hugging Face и загрузка весов исключительно в формате `.safetensors`.

---

## Структура пакета (`src/koax/`)

* `domain.py` — доменные модели (`TextBatch`, `SpeechChunk`), перегрузка операторов (`|`, `+`, `~`) и иерархия исключений безопасности.
* `fetcher.py` — валидация HTTPS-источников из белого списка открытых архивов и защита от HTML-заглушек.
* `extractor.py`, `dataset.py` — нарезка эталонного вокала по таймкодам, фильтрация инфразвука (фильтр Баттерворта 4-го порядка) и датасет эталонов.
* `normalizer.py`, `chunker.py` — немецкая текстовая нормализация, защита LLM-промптов (`<source_text>`) и семантическое батчирование.
* `loader.py`, `quality_gate.py`, `f5_engine.py` — безопасная загрузка `.safetensors` с проверкой SHA-256, движок синтеза `F5-TTS` и декоратор ОТК на базе `Faster-Whisper`.
* `cleaner.py`, `assembler.py` — обрезка краевой тишины, удаление повторов по таймкодам слов и мастеринг финальной дорожки по RMS.
* `__main__.py` — интерфейс командной строки (`koax`).

---

## Установка и запуск

### Установка из исходников

```bash
git clone https://github.com/ec0blancO/koax.git
cd koax
pip install -e ".[dev]"
```

### Запуск через CLI

```
koax \
  --workspace ./workspace \
  --audio-url "[https://archive.org](https://dn710108.ca.archive.org/0/items/11.-rammstein-nebel-halleluja/07.%20Rammstein%20-%20Spieluhr.mp3)" \
  --ref-start 0.2 \
  --ref-end 8.5 \
  --text-url "https://dn710306.ca.archive.org/0/items/ernst-junger-der-arbeiter_202602/Ernst%20J%C3%BCnger%20-%20Der%20Arbeiter_djvu.txt" \
  --lang de \
  --output "data/audio_demo/junger_arbeiter_demo.wav"
```

### Запуск автотестов

```bash
pytest -v
```

---

## Демонстрация работы

На [сайте документации](https://ec0blanco.github.io/koax/) доступны аудио-примеры работы конвейера на немецкой философской и художественной прозе доступны аудио-примеры работы конвейера на немецкой философской и художественной прозе (чекпоинт `aihpi/F5-TTS-German`, `nfe_step=64`, `speed=1.12`, полосовой фильтр 110–7200 Гц):

1. **Ernst Jünger — *Der Arbeiter* (1932)** — фрагмент предисловия (56.2 с).
2. **Brüder Grimm — *Der Froschkönig oder der eiserne Heinrich* (KHM 1)** — первый абзац сказки (64.3 с).
