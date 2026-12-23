from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import NDArray

# Жёсткий лимит длительности одного чанка для защиты RAM от переполнения
MAX_AUDIO_SECONDS: float = 600.0


class KoaxError(Exception):
    # Базовое исключение всей библиотеки koax
    ...


class SecurityValidationError(KoaxError):
    # Нарушение политик безопасности при проверке путей, весов или входных данных
    ...


class InvalidSourcePayloadError(SecurityValidationError):
    # Входной ресурс содержит HTML-заглушку, JS-редирект или повреждённую разметку вместо данных
    ...


class UnsafeModelFormatError(SecurityValidationError):
    # Попытка загрузить небезопасный формат весов с сериализацией pickle
    ...


class PathTraversalError(SecurityValidationError):
    # Попытка доступа к файлу за пределами разрешённой рабочей директории
    ...


class AudioValidationError(KoaxError):
    # Ошибка параметров аудиосэмпла по длительности, частоте или уровню сигнала
    ...


class SynthesisQualityError(KoaxError):
    # Модель допустила критическое число ошибок или пропусков слов
    ...


class BoundaryType(StrEnum):
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    CHAPTER = "chapter"

    @property
    def pause_sec(self) -> float:
        # Длительность паузы в секундах для каждой смысловой границы
        match self:
            case BoundaryType.SENTENCE:
                return 0.35
            case BoundaryType.PARAGRAPH:
                return 0.85
            case BoundaryType.CHAPTER:
                return 1.50


class ComputeDevice(StrEnum):
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"

    @classmethod
    def detect_optimal(cls) -> ComputeDevice:
        # Безопасное автоопределение ускорителя с приоритетом CUDA для Colab
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch
            if torch.cuda.is_available():
                return cls.CUDA
            if torch.backends.mps.is_available():
                return cls.MPS
        except ImportError:
            pass
        return cls.CPU


def resolve_safe_path(target: str | Path, base_dir: Path | None = None) -> Path:
    # Защита от Path Traversal через канонизацию пути и проверку вложенности в base_dir
    resolved = Path(target).expanduser().resolve()
    if base_dir is not None:
        root = base_dir.expanduser().resolve()
        if not resolved.is_relative_to(root):
            raise PathTraversalError(
                f"Доступ запрещён: путь '{resolved}' выходит за пределы '{root}'."
            )
    return resolved


@dataclass(frozen=True, slots=True, kw_only=True)
class TextBatch:
    index: int
    raw_text: str
    normalized_text: str
    boundary: BoundaryType = BoundaryType.SENTENCE


@dataclass(slots=True)
class SpeechChunk:
    samples: NDArray[np.float32]
    sample_rate: int = 24000
    text: str = ""
    boundary: BoundaryType = BoundaryType.SENTENCE
    wer_score: float | None = None

    def __post_init__(self) -> None:
        # Валидация размерности, частоты, лимита длительности и защиты от NaN/Inf
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim != 1:
            raise AudioValidationError("Ожидается моно-сигнал (1D массив семплов).")
        if self.sample_rate <= 0:
            raise AudioValidationError("Частота дискретизации должна быть > 0.")
        if not np.all(np.isfinite(arr)):
            raise AudioValidationError("Обнаружены некорректные значения NaN или Inf в аудиосигнале.")

        duration = len(arr) / self.sample_rate
        if duration > MAX_AUDIO_SECONDS:
            raise AudioValidationError(
                f"Превышен безопасный лимит длительности чанка: {duration:.1f}с > {MAX_AUDIO_SECONDS}с."
            )
        self.samples = arr

    @property
    def duration_sec(self) -> float:
        return len(self.samples) / self.sample_rate

    def with_fade(self, fade_ms: float = 15.0) -> Self:
        # Наложение плавного нарастания и затухания на края для устранения щелчков
        fade_len = int(self.sample_rate * (fade_ms / 1000.0))
        if fade_len == 0 or len(self.samples) < fade_len * 2:
            return self
        out = self.samples.copy()
        out[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        out[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        return type(self)(
            samples=out,
            sample_rate=self.sample_rate,
            text=self.text,
            boundary=self.boundary,
            wer_score=self.wer_score,
        )

    def __invert__(self) -> Self:
        # Перегрузка унарного оператора '~' для быстрого сглаживания краёв чанка
        return self.with_fade(15.0)

    def __add__(self, other: SpeechChunk) -> SpeechChunk:
        # Перегрузка оператора '+' для склейки двух фрагментов с затуханием и паузой
        if not isinstance(other, SpeechChunk):
            return NotImplemented
        if self.sample_rate != other.sample_rate:
            raise AudioValidationError(
                f"Несовпадение sample_rate: {self.sample_rate} != {other.sample_rate}"
            )

        left = ~self
        right = ~other
        silence = np.zeros(int(self.sample_rate * self.boundary.pause_sec), dtype=np.float32)

        merged = np.concatenate([left.samples, silence, right.samples])
        combined_text = f"{self.text} {other.text}".strip()

        return SpeechChunk(
            samples=merged,
            sample_rate=self.sample_rate,
            text=combined_text,
            boundary=other.boundary,
        )


class PipelineStage[InT, OutT](ABC):
    @abstractmethod
    def process(self, data: InT) -> OutT:
        # Выполнение преобразования данных на текущем узле конвейера
        ...

    def __or__[NextOutT](
        self, next_stage: PipelineStage[OutT, NextOutT]
    ) -> _ComposedStage[InT, OutT, NextOutT]:
        # Перегрузка побитового ИЛИ для объединения узлов конвейера в цепочку
        if not isinstance(next_stage, PipelineStage):
            return NotImplemented
        return _ComposedStage(self, next_stage)


@dataclass(frozen=True, slots=True)
class _ComposedStage[InT, MidT, OutT](PipelineStage[InT, OutT]):
    first: PipelineStage[InT, MidT]
    second: PipelineStage[MidT, OutT]

    def process(self, data: InT) -> OutT:
        return self.second.process(self.first.process(data))
