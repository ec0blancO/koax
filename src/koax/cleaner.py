from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from koax.domain import AudioValidationError, PipelineStage, SpeechChunk

@dataclass(frozen=True, slots=True, kw_only=True)
class WordTimestamp:
    word: str
    start_sec: float
    end_sec: float

class SilenceTrimmer(PipelineStage[list[SpeechChunk], list[SpeechChunk]]):
    def __init__(self, threshold_db: float = -42.0, pad_ms: float = 30.0) -> None:
        self.threshold_amp = 10.0 ** (threshold_db / 20.0)
        self.pad_ms = pad_ms

    def _trim_one(self, chunk: SpeechChunk) -> SpeechChunk:
        # Обрезка пустых хвостов тишины в начале и конце фразы с сохранением мягкого отступа
        active = np.where(np.abs(chunk.samples) > self.threshold_amp)[0]
        if active.size == 0:
            return chunk

        pad_samples = int(chunk.sample_rate * (self.pad_ms / 1000.0))
        start = max(0, int(active[0]) - pad_samples)
        end = min(len(chunk.samples), int(active[-1]) + pad_samples)

        return SpeechChunk(
            samples=chunk.samples[start:end],
            sample_rate=chunk.sample_rate,
            text=chunk.text,
            boundary=chunk.boundary,
            wer_score=chunk.wer_score,
        )

    def process(self, data: list[SpeechChunk]) -> list[SpeechChunk]:
        return [self._trim_one(chunk) for chunk in data]

class TimestampStutterCleaner:
    def __init__(self, min_word_len: int = 3) -> None:
        self.min_word_len = min_word_len

    def excise_duplicates(
        self,
        chunk: SpeechChunk,
        timestamps: list[WordTimestamp],
    ) -> SpeechChunk:
        # Вырезание повторяющихся подряд слов по их таймкодам со сглаживанием стыка
        if len(timestamps) < 2:
            return chunk

        keep_segments: list[np.ndarray] = []
        cursor_idx = 0
        sr = chunk.sample_rate
        total_len = len(chunk.samples)

        prev_norm = ""
        for wt in timestamps:
            if wt.start_sec < 0 or wt.end_sec < wt.start_sec:
                raise AudioValidationError(
                    f"Некорректные таймкоды слова '{wt.word}': [{wt.start_sec}, {wt.end_sec}]."
                )

            norm = re.sub(r"\W+", "", wt.word.lower())
            is_duplicate = len(norm) >= self.min_word_len and norm == prev_norm

            if is_duplicate:
                # Сохраняем сигнал до начала дубля и перепрыгиваем через повторяющееся слово
                cut_start = min(total_len, int(wt.start_sec * sr))
                cut_end = min(total_len, int(wt.end_sec * sr))
                if cut_start > cursor_idx:
                    part = SpeechChunk(samples=chunk.samples[cursor_idx:cut_start], sample_rate=sr)
                    keep_segments.append((~part).samples)
                cursor_idx = max(cursor_idx, cut_end)
            else:
                prev_norm = norm

        if cursor_idx < total_len:
            tail = SpeechChunk(samples=chunk.samples[cursor_idx:total_len], sample_rate=sr)
            keep_segments.append((~tail).samples)

        cleaned_samples = (
            np.concatenate(keep_segments) if keep_segments else np.zeros(0, dtype=np.float32)
        )
        return SpeechChunk(
            samples=cleaned_samples,
            sample_rate=sr,
            text=chunk.text,
            boundary=chunk.boundary,
            wer_score=chunk.wer_score,
        )
