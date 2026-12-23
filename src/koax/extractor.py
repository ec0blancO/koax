from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from koax.domain import (
    AudioValidationError,
    BoundaryType,
    PipelineStage,
    SpeechChunk,
    resolve_safe_path,
)


@dataclass(slots=True, kw_only=True)
class TimecodeSlice:
    start_sec: float
    end_sec: float
    transcript: str = ""
    boundary: BoundaryType = BoundaryType.SENTENCE


def highpass_filter(
    samples: np.ndarray,
    sample_rate: int,
    cutoff_hz: float = 120.0,
    order: int = 4,
) -> np.ndarray:
    # Подавление низкочастотных ударных и гула до начала речевого диапазона
    nyquist = sample_rate * 0.5
    if not (0.0 < cutoff_hz < nyquist):
        raise AudioValidationError(
            f"Некорректная частота среза {cutoff_hz} Hz для sample_rate={sample_rate}."
        )
    sos = butter(order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sos, samples.astype(np.float64))
    return np.clip(filtered, -1.0, 1.0).astype(np.float32)


class VocalSliceExtractor(PipelineStage[Path, list[SpeechChunk]]):
    def __init__(
        self,
        slices: list[TimecodeSlice],
        *,
        workspace_dir: Path | None = None,
        target_sr: int = 24000,
        cutoff_hz: float = 120.0,
        min_duration_sec: float = 2.0,
        max_duration_sec: float = 20.0,
    ) -> None:
        self.slices = slices
        self.workspace_dir = workspace_dir
        self.target_sr = target_sr
        self.cutoff_hz = cutoff_hz
        self.min_duration_sec = min_duration_sec
        self.max_duration_sec = max_duration_sec

    def _to_mono_float32(self, audio: np.ndarray) -> np.ndarray:
        # Приведение стереосигнала к моно в формате float32
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        return np.asarray(audio, dtype=np.float32)

    def _resample_if_needed(self, mono: np.ndarray, sr: int) -> np.ndarray:
        # Приведение частоты дискретизации исходного файла к target_sr (24000 Гц)
        if sr == self.target_sr:
            return mono
        if sr <= 0:
            raise AudioValidationError(f"Некорректная частота дискретизации: {sr}.")
        divisor = math.gcd(sr, self.target_sr)
        resampled = resample_poly(mono, self.target_sr // divisor, sr // divisor)
        return np.asarray(resampled, dtype=np.float32)

    def process(self, data: Path) -> list[SpeechChunk]:
        # Валидация пути для предотвращения Path Traversal перед чтением файла
        safe_path = resolve_safe_path(data, base_dir=self.workspace_dir)
        if not safe_path.is_file():
            raise AudioValidationError(f"Аудиофайл не найден: {safe_path}")

        audio, sr = sf.read(safe_path, always_2d=False)
        mono = self._to_mono_float32(audio)
        mono = self._resample_if_needed(mono, sr)
        cleaned_full = highpass_filter(mono, self.target_sr, cutoff_hz=self.cutoff_hz)

        chunks: list[SpeechChunk] = []
        for item in self.slices:
            # Проверка корректности таймкодов и разрешённого окна длительности
            if item.end_sec <= item.start_sec or item.start_sec < 0:
                raise AudioValidationError(
                    f"Некорректный интервал таймкодов: [{item.start_sec}, {item.end_sec}]."
                )
            duration = item.end_sec - item.start_sec
            if not (self.min_duration_sec <= duration <= self.max_duration_sec):
                raise AudioValidationError(
                    f"Фрагмент [{item.start_sec}, {item.end_sec}] вне разрешённого окна длительности."
                )

            start_idx = int(item.start_sec * self.target_sr)
            end_idx = min(len(cleaned_full), int(item.end_sec * self.target_sr))
            segment = cleaned_full[start_idx:end_idx]

            # Отсев пустых или слишком тихих отрезков по пиковой амплитуде
            peak = float(np.max(np.abs(segment))) if segment.size else 0.0
            if peak < 1e-4:
                raise AudioValidationError(
                    f"Фрагмент [{item.start_sec}, {item.end_sec}] пустой или ниже порога громкости."
                )

            chunks.append(
                SpeechChunk(
                    samples=segment,
                    sample_rate=self.target_sr,
                    text=item.transcript.strip(),
                    boundary=item.boundary,
                )
            )
        return chunks
