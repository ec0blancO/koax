from __future__ import annotations

import ipaddress
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

from koax.domain import (
    InvalidSourcePayloadError,
    SecurityValidationError,
    resolve_safe_path,
)

MAX_DOWNLOAD_BYTES: int = 25 * 1024 * 1024

# Белый список открытых архивов (загрузка файлов с локального диска пользователя запрещена)
ALLOWED_ARCHIVE_DOMAINS: tuple[str, ...] = (
    "archive.org",
    "gutenberg.org",
    "zeno.org",
    "wikimedia.org",
)

_HTML_STUB_MARKERS: tuple[str, ...] = (
    "<!doctype html",
    "<html",
    "<head>",
    "javascript is required for this site",
    "athena.archive.org",
    "wayback machine</title>",
)

def validate_remote_url(source: str) -> str:
    # Запрет локальных путей, file://, http://, IP-адресов и недоверенных доменов
    if not isinstance(source, str) or not source.strip():
        raise SecurityValidationError("Источник не может быть пустым: ожидается прямая HTTPS-ссылка.")

    url = source.strip()
    parsed = urllib.parse.urlparse(url)

    if not parsed.scheme or not parsed.netloc:
        raise SecurityValidationError(
            f"Локальные пути и загрузка файлов с диска запрещены ('{url}'): передайте прямую HTTPS-ссылку."
        )

    if parsed.scheme != "https":
        raise SecurityValidationError(
            f"Разрешены только защищённые HTTPS-ссылки, получено: '{parsed.scheme}'."
        )

    host = (parsed.hostname or "").lower()
    try:
        ipaddress.ip_address(host)
        raise SecurityValidationError(f"Прямые IP-адреса заблокированы (защита от SSRF): '{host}'.")
    except ValueError:
        pass

    if not any(host == dom or host.endswith(f".{dom}") for dom in ALLOWED_ARCHIVE_DOMAINS):
        raise SecurityValidationError(
            f"Домен '{host}' отсутствует в белом списке открытых архивов: {ALLOWED_ARCHIVE_DOMAINS}."
        )

    return url

def validate_text_payload(raw_text: str, source_label: str = "") -> str:
    if not raw_text or not raw_text.strip():
        raise InvalidSourcePayloadError(f"Источник '{source_label}' пуст.")

    sample = raw_text[:4000].lower()
    for marker in _HTML_STUB_MARKERS:
        if marker in sample:
            raise InvalidSourcePayloadError(
                f"Источник '{source_label}' вернул HTML-заглушку вместо текста (маркер: {marker!r})."
            )
    return raw_text

def _download_bytes(url: str, max_bytes: int = MAX_DOWNLOAD_BYTES, timeout: int = 30) -> tuple[bytes, str]:
    clean_url = validate_remote_url(url)

    req = urllib.request.Request(
        clean_url,
        headers={"User-Agent": "koax-audiobook-pipeline/0.1 (Python urllib)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        validate_remote_url(resp.geturl())
        content_type = resp.headers.get("Content-Type", "").lower()
        data = resp.read(max_bytes + 1)

    if len(data) > max_bytes:
        raise SecurityValidationError(
            f"Размер файла по ссылке '{clean_url}' превышает безопасный лимит ({max_bytes} байт)."
        )

    if "text/html" in content_type or data[:300].lstrip().lower().startswith((b"<!doctype", b"<html")):
        raise InvalidSourcePayloadError(
            f"Сервер вернул HTML-заглушку вместо файла (Content-Type={content_type!r}): {clean_url}"
        )

    return data, content_type

class RemoteArchiveLoader:
    # Сетевой загрузчик: принимает только прямые HTTPS-ссылки из белого списка открытых архивов

    def __init__(self, workspace_dir: Path, target_sr: int = 24000) -> None:
        self.workspace_dir = resolve_safe_path(workspace_dir)
        self.raw_dir = self.workspace_dir / "raw_audio"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.target_sr = target_sr

    def load_text(self, url: str) -> str:
        clean_url = validate_remote_url(url)
        raw_bytes, _ = _download_bytes(clean_url)
        text = raw_bytes.decode("utf-8", errors="replace")
        return validate_text_payload(text, source_label=clean_url)

    def prepare_audio_wav(
        self,
        url: str,
        output_name: str = "reference_24k.wav",
        max_duration_sec: float | None = 30.0,
    ) -> Path:
        clean_url = validate_remote_url(url)
        out_wav = resolve_safe_path(self.raw_dir / output_name, base_dir=self.workspace_dir)
        suffix = Path(urllib.parse.urlparse(clean_url).path).suffix or ".audio"
        temp_download = self.raw_dir / f"_tmp_src{suffix}"

        try:
            raw_bytes, _ = _download_bytes(clean_url)
            temp_download.write_bytes(raw_bytes)

            cmd = ["ffmpeg", "-y"]
            if max_duration_sec is not None:
                cmd.extend(["-t", str(max_duration_sec)])
            cmd.extend([
                "-i", str(temp_download),
                "-ar", str(self.target_sr),
                "-ac", "1",
                str(out_wav),
            ])
            subprocess.run(cmd, check=True, capture_output=True)
            return out_wav
        finally:
            temp_download.unlink(missing_ok=True)
