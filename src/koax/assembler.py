from __future__ import annotations

from functools import reduce
from pathlib import Path

import numpy as np
import soundfile as sf

from koax.domain import AudioValidationError, PipelineStage, SpeechChunk, resolve_safe_path

class MasterTrackAssembler(PipelineStage[list[SpeechChunk], SpeechChunk]):
    def __init__(self, target_rms: float = 0.08) -> None:
        # Валидация целевого уровня громкости для защиты от перегруза и клиппинга
        if not (0.01 <= target_rms <= 0.3):
            raise AudioValidationError("target_rms должен быть в диапазоне [0.01, 0.3].")
        self.target_rms = target_rms

    def _normalize_loudness(self, chunk: SpeechChunk) -> SpeechChunk:
        # Выравнивание общей громкости итоговой дорожки по RMS с защитой от клиппинга
        rms = float(np.sqrt(np.mean(np.square(chunk.samples)))) if chunk.samples.size else 0.0
        if rms < 1e-6:
            return chunk
        gain = self.target_rms / rms
        normalized = np.clip(chunk.samples * gain, -0.98, 0.98).astype(np.float32)
        return SpeechChunk(
            samples=normalized,
            sample_rate=chunk.sample_rate,
            text=chunk.text,
            boundary=chunk.boundary,
            wer_score=chunk.wer_score,
        )

    def process(self, data: list[SpeechChunk]) -> SpeechChunk:
        if not data:
            raise AudioValidationError("Список аудиочанков пуст — нечего собирать.")
        # Последовательная склейка всех чанков через перегруженный оператор '+'
        merged: SpeechChunk = reduce(lambda acc, nxt: acc + nxt, data)
        return self._normalize_loudness(merged)

def export_wav(
    chunk: SpeechChunk,
    output_path: Path,
    workspace_dir: Path | None = None,
) -> Path:
    # Безопасное сохранение итогового аудиофайла с проверкой Path Traversal
    safe_out = resolve_safe_path(output_path, base_dir=workspace_dir)
    safe_out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(safe_out, chunk.samples, chunk.sample_rate, subtype="PCM_16")
    return safe_out
