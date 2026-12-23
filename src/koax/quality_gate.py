from __future__ import annotations

import functools
import re
from typing import Callable, ParamSpec, Protocol

from koax.domain import SpeechChunk, SynthesisQualityError, TextBatch

P = ParamSpec("P")

class AsrVerifier(Protocol):
    def transcribe(self, chunk: SpeechChunk) -> str:
        # Преобразование синтезированного аудиочанка в текст для контроля качества
        ...

def compute_normalized_wer(reference: str, hypothesis: str) -> float:
    # Расчёт пословной частоты ошибок WER без учёта регистра и знаков препинания
    ref_words = re.findall(r"\w+", reference.lower())
    hyp_words = re.findall(r"\w+", hypothesis.lower())
    if not ref_words:
        return 0.0

    dp = list(range(len(hyp_words) + 1))
    for i, r_word in enumerate(ref_words, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h_word in enumerate(hyp_words, start=1):
            temp = dp[j]
            cost = 0 if r_word == h_word else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[-1] / len(ref_words)

def has_consecutive_stutter(hypothesis: str, min_word_len: int = 3) -> bool:
    # Обнаружение случайного дублирования слов подряд при сбое стыковки нейросети
    words = re.findall(r"\w+", hypothesis.lower())
    for prev_w, curr_w in zip(words, words[1:]):
        if len(curr_w) >= min_word_len and prev_w == curr_w:
            return True
    return False

def quality_gate(
    verifier: AsrVerifier,
    *,
    max_wer: float = 0.18,
    max_retries: int = 2,
    reject_stutter: bool = True,
    strict: bool = False,
) -> Callable[[Callable[P, SpeechChunk]], Callable[P, SpeechChunk]]:
    # Собственный декоратор ОТК для верификации озвучки через ASR и перезапуска брака
    def decorator(func: Callable[P, SpeechChunk]) -> Callable[P, SpeechChunk]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> SpeechChunk:
            best_chunk: SpeechChunk | None = None
            best_wer = float("inf")

            expected_text = ""
            for arg in list(args) + list(kwargs.values()):
                if isinstance(arg, TextBatch):
                    expected_text = arg.normalized_text
                    break

            for _attempt in range(max_retries + 1):
                chunk = func(*args, **kwargs)
                target = expected_text or chunk.text
                recognized = verifier.transcribe(chunk)
                wer = compute_normalized_wer(target, recognized)
                stuttered = reject_stutter and has_consecutive_stutter(recognized)
                chunk.wer_score = round(wer, 4)

                if wer < best_wer:
                    best_wer = wer
                    best_chunk = chunk

                if wer <= max_wer and not stuttered:
                    return chunk

            # Если после всех попыток качество ниже порога, в строгом режиме выбрасывается исключение
            if strict or best_chunk is None:
                raise SynthesisQualityError(
                    f"Батч не прошёл контроль качества после {max_retries + 1} попыток "
                    f"(лучший WER={best_wer:.2%} > {max_wer:.2%})."
                )
            return best_chunk

        return wrapper
    return decorator
