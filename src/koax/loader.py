from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from koax.domain import SecurityValidationError, UnsafeModelFormatError, resolve_safe_path

ALLOWED_WEIGHT_EXTENSIONS: frozenset[str] = frozenset({".safetensors"})
ALLOWED_MODEL_REPOS: frozenset[str] = frozenset({
    "aihpi/F5-TTS-German",
    "SWivid/F5-TTS",
})


class ModelIntegrityError(SecurityValidationError):
    # Контрольная сумма SHA-256 скачанных весов не совпадает с эталонной
    ...


@dataclass(frozen=True, slots=True, kw_only=True)
class VerifiedModelSpec:
    repo_id: str
    filename: str
    revision: str
    expected_sha256: str | None = None

    def validate(self) -> None:
        # Проверка белого списка репозиториев, фиксации ревизии и расширения весов
        if self.repo_id not in ALLOWED_MODEL_REPOS:
            raise SecurityValidationError(
                f"Репозиторий '{self.repo_id}' заблокирован: разрешены только {sorted(ALLOWED_MODEL_REPOS)}."
            )
        if not self.revision or len(self.revision.strip()) < 7:
            raise SecurityValidationError(
                "Необходимо указать точный хэш коммита (revision) для фиксации версии модели."
            )
        ext = Path(self.filename).suffix.lower()
        if ext not in ALLOWED_WEIGHT_EXTENSIONS:
            raise UnsafeModelFormatError(
                f"Заблокирован небезопасный формат весов '{ext}' в файле '{self.filename}'. "
                f"Разрешены только: {sorted(ALLOWED_WEIGHT_EXTENSIONS)}."
            )


class SafeModelLoader:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = resolve_safe_path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        # Потоковый расчёт SHA-256 без загрузки всего файла весов в оперативную память
        hasher = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _verify_safetensors_header(self, file_path: Path) -> list[str]:
        # Проверка валидности заголовка safetensors без десериализации pickle
        if file_path.suffix.lower() != ".safetensors":
            return []
        try:
            with safe_open(str(file_path), framework="pt", device="cpu") as f:
                return list(f.keys())
        except Exception as exc:
            raise UnsafeModelFormatError(
                f"Файл '{file_path.name}' повреждён или не является валидным safetensors."
            ) from exc

    def fetch_weights(self, spec: VerifiedModelSpec) -> Path:
        spec.validate()

        downloaded = hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.filename,
            revision=spec.revision,
            cache_dir=str(self.cache_dir),
            local_files_only=False,
        )
        safe_file = resolve_safe_path(downloaded, base_dir=self.cache_dir)

        # Сверка контрольной суммы SHA-256 с эталонным значением
        if spec.expected_sha256 is not None:
            actual_hash = self.compute_sha256(safe_file)
            if not hmac.compare_digest(actual_hash.lower(), spec.expected_sha256.lower()):
                raise ModelIntegrityError(
                    f"Нарушение целостности файла '{spec.filename}'! "
                    f"Ожидался SHA-256: {spec.expected_sha256}, получен: {actual_hash}."
                )

        # Структурная валидация заголовка safetensors
        self._verify_safetensors_header(safe_file)
        return safe_file
