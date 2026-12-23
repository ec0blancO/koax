from __future__ import annotations

import re

from koax.domain import BoundaryType, PipelineStage, TextBatch


class SentenceBatcher(PipelineStage[str, list[TextBatch]]):
    _SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")

    def __init__(self, max_chars: int = 220) -> None:
        if max_chars < 40:
            raise ValueError("max_chars должен быть не меньше 40 символов.")
        self.max_chars = max_chars

    def _split_long_sentence(self, sentence: str) -> list[str]:
        # Разбиение длинного предложения по знакам препинания или словам без разрыва слов
        if len(sentence) <= self.max_chars:
            return [sentence]

        parts: list[str] = []
        current = ""
        for clause in re.split(r"(?<=[,;:])\s+", sentence):
            if len(current) + len(clause) + 1 <= self.max_chars:
                current = f"{current} {clause}".strip()
            else:
                if current:
                    parts.append(current)
                if len(clause) > self.max_chars:
                    buf = ""
                    for word in clause.split():
                        if len(buf) + len(word) + 1 <= self.max_chars:
                            buf = f"{buf} {word}".strip()
                        else:
                            if buf:
                                parts.append(buf)
                            buf = word
                    current = buf
                else:
                    current = clause
        if current:
            parts.append(current)
        return parts

    def process(self, data: str) -> list[TextBatch]:
        # Нарезка текста на батчи с сохранением типа паузы после предложения или абзаца
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", data) if p.strip()]
        batches: list[TextBatch] = []
        idx = 0

        for para in paragraphs:
            sentences = [s.strip() for s in self._SENTENCE_SPLIT_RE.split(para) if s.strip()]
            flattened: list[str] = []
            for sent in sentences:
                flattened.extend(self._split_long_sentence(sent))

            for i, fragment in enumerate(flattened):
                is_last_in_para = i == len(flattened) - 1
                boundary = BoundaryType.PARAGRAPH if is_last_in_para else BoundaryType.SENTENCE
                batches.append(
                    TextBatch(
                        index=idx,
                        raw_text=fragment,
                        normalized_text=fragment,
                        boundary=boundary,
                    )
                )
                idx += 1

        return batches
