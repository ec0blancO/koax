from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from koax.domain import (
    ComputeDevice,
    InvalidSourcePayloadError,
    PipelineStage,
    SecurityValidationError,
    SpeechChunk,
    TextBatch,
)
from koax.quality_gate import AsrVerifier, quality_gate

# Белый список официальных моделей Faster-Whisper в безопасном формате CTranslate2
ALLOWED_WHISPER_MODELS: frozenset[str] = frozenset({
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "large-v3-turbo",
})

# Белый список доверенных немецких репозиториев моделей F5-TTS на Hugging Face
ALLOWED_TTS_REPOS: frozenset[str] = frozenset({
    "aihpi/F5-TTS-German",
    "SWivid/F5-TTS",
})

ALLOWED_LANGUAGES: frozenset[str] = frozenset({"de"})

@dataclass(frozen=True, slots=True, kw_only=True)
class VoiceReference:
    profile_name: str
    audio: SpeechChunk
    transcript: str
    language: str = "de"

    def __post_init__(self) -> None:
        if self.language not in ALLOWED_LANGUAGES:
            raise SecurityValidationError(
                f"Язык '{self.language}' заблокирован: поддерживается только немецкий ('de')."
            )

class FasterWhisperVerifier:
    def __init__(
        self,
        model_size: str = "small",
        language: str = "de",
        device: ComputeDevice | None = None,
    ) -> None:
        # Проверка модели и языка по белому списку перед загрузкой весов
        if model_size not in ALLOWED_WHISPER_MODELS:
            raise SecurityValidationError(
                f"Модель '{model_size}' запрещена: отсутствует в белом списке ASR-моделей."
            )
        if language not in ALLOWED_LANGUAGES:
            raise SecurityValidationError(
                f"Язык ASR '{language}' заблокирован: поддерживается только немецкий ('de')."
            )
        self.model_size = model_size
        self.language = language
        self.device = device or ComputeDevice.detect_optimal()
        self._model = None

    def _lazy_load(self) -> None:
        # Ленивая загрузка весов CTranslate2 без использования небезопасного pickle
        if self._model is None:
            from faster_whisper import WhisperModel
            hw_device = "cuda" if self.device == ComputeDevice.CUDA else "cpu"
            compute_type = "float16" if hw_device == "cuda" else "int8"
            self._model = WhisperModel(
                self.model_size,
                device=hw_device,
                compute_type=compute_type,
                local_files_only=False,
            )

    def transcribe(self, chunk: SpeechChunk) -> str:
        self._lazy_load()
        assert self._model is not None
        segments, _ = self._model.transcribe(chunk.samples, language=self.language)
        return " ".join(seg.text.strip() for seg in segments).strip()

class F5SpeechSynthesizer(PipelineStage[list[TextBatch], list[SpeechChunk]]):
    def __init__(
        self,
        reference: VoiceReference,
        verifier: AsrVerifier,
        *,
        repo_id: str = "aihpi/F5-TTS-German",
        infer_fn: Callable[[VoiceReference, TextBatch], np.ndarray] | None = None,
        device: ComputeDevice | None = None,
        max_wer: float = 0.35,
        max_retries: int = 1,
        strict_quality: bool = False,
    ) -> None:
        # Блокировка недоверенных репозиториев и неподдерживаемых языков на этапе инициализации
        if repo_id not in ALLOWED_TTS_REPOS:
            raise SecurityValidationError(
                f"Репозиторий '{repo_id}' отсутствует в белом списке доверенных источников."
            )
        if reference.language not in ALLOWED_LANGUAGES:
            raise SecurityValidationError(
                f"Референс с языком '{reference.language}' заблокирован: разрешён только 'de'."
            )
        self.repo_id = repo_id
        self.reference = reference
        self.device = device or ComputeDevice.detect_optimal()
        self._infer_fn = infer_fn

        # Оборачиваем метод генерации батча в собственный декоратор @quality_gate
        self._synthesize_checked = quality_gate(
            verifier,
            max_wer=max_wer,
            max_retries=max_retries,
            reject_stutter=True,
            strict=strict_quality,
        )(self._synthesize_single)

    def _synthesize_single(self, batch: TextBatch) -> SpeechChunk:
        # Страховочная проверка на HTML-разметку перед отправкой текста в нейросеть
        lowered = batch.normalized_text.lower()
        if "<!doctype html" in lowered or "<html" in lowered or "<head>" in lowered:
            raise InvalidSourcePayloadError(
                f"Батч #{batch.index} содержит HTML-разметку вместо текста для синтеза."
            )

        # Вызов внешнего инференса F5-TTS или безопасной заглушки для отладки без весов
        if self._infer_fn is not None:
            samples = self._infer_fn(self.reference, batch)
        else:
            duration_sec = max(1.0, len(batch.normalized_text) * 0.06)
            samples = np.zeros(
                int(self.reference.audio.sample_rate * duration_sec),
                dtype=np.float32,
            )

        return SpeechChunk(
            samples=samples,
            sample_rate=self.reference.audio.sample_rate,
            text=batch.normalized_text,
            boundary=batch.boundary,
        )

    def process(self, data: list[TextBatch]) -> list[SpeechChunk]:
        from tqdm.auto import tqdm

        total_chars = sum(len(b.normalized_text) for b in data)
        results: list[SpeechChunk] = []

        with tqdm(total=total_chars, unit="симв", desc="Синтез koax (DE)") as pbar:
            for idx, batch in enumerate(data, start=1):
                pbar.set_postfix(batch=f"{idx}/{len(data)}")
                chunk = self._synthesize_checked(batch)
                results.append(chunk)
                pbar.update(len(batch.normalized_text))

        return results
