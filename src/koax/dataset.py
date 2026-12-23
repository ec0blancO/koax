from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from torch.utils.data import Dataset

from koax.domain import AudioValidationError, InvalidSourcePayloadError, SpeechChunk


@dataclass(frozen=True, slots=True)
class TrainingPair:
    audio: np.ndarray
    sample_rate: int
    text: str


class KoaxSampleDataset(Dataset[TrainingPair]):
    def __init__(
        self,
        chunks: list[SpeechChunk],
        *,
        require_transcript: bool = True,
        min_rms: float = 0.01,
    ) -> None:
        self.samples: list[TrainingPair] = []

        for idx, chunk in enumerate(chunks):
            clean_text = chunk.text.strip()

            # Проверка наличия расшифровки для обучения
            if require_transcript and not clean_text:
                raise AudioValidationError(f"У сэмпла #{idx} отсутствует расшифровка.")

            # Защита от попадания HTML-заглушек в расшифровки датасета
            lowered = clean_text.lower()
            if "<!doctype html" in lowered or "<html" in lowered or "<head>" in lowered:
                raise InvalidSourcePayloadError(
                    f"В расшифровке сэмпла #{idx} обнаружена HTML-разметка вместо текста."
                )

            # Проверка энергии сигнала по RMS для отсева тихого брака
            rms = float(np.sqrt(np.mean(np.square(chunk.samples)))) if chunk.samples.size else 0.0
            if rms < min_rms:
                raise AudioValidationError(
                    f"Сэмпл #{idx} слишком тихий (RMS={rms:.5f} < {min_rms})."
                )

            self.samples.append(
                TrainingPair(
                    audio=chunk.samples.astype(np.float32),
                    sample_rate=chunk.sample_rate,
                    text=clean_text,
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.samples[index]
        return {
            "audio": item.audio,
            "sample_rate": item.sample_rate,
            "text": item.text,
        }
