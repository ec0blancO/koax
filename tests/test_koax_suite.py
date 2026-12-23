from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from koax.__main__ import main as cli_main
from koax.assembler import MasterTrackAssembler
from koax.chunker import SentenceBatcher
from koax.cleaner import SilenceTrimmer, TimestampStutterCleaner, WordTimestamp
from koax.dataset import KoaxSampleDataset
from koax.domain import (
    InvalidSourcePayloadError,
    PathTraversalError,
    SecurityValidationError,
    SpeechChunk,
    SynthesisQualityError,
    TextBatch,
    UnsafeModelFormatError,
    resolve_safe_path,
)
from koax.extractor import TimecodeSlice, VocalSliceExtractor
from koax.f5_engine import (
    F5SpeechSynthesizer,
    FasterWhisperVerifier,
    VoiceReference,
)
from koax.fetcher import RemoteArchiveLoader, validate_remote_url, validate_text_payload
from koax.loader import SafeModelLoader, VerifiedModelSpec
from koax.normalizer import GermanProseNormalizer, LlmSafeNormalizer
from koax.quality_gate import compute_normalized_wer, has_consecutive_stutter

def test_path_traversal_blocked(tmp_path: Path) -> None:
    with pytest.raises(PathTraversalError):
        resolve_safe_path(tmp_path / "../../etc/passwd", base_dir=tmp_path)

def test_remote_url_policy_blocks_local_files_ip_and_untrusted_domains(tmp_path: Path) -> None:
    # Разрешённые открытые архивы по HTTPS
    assert validate_remote_url("https://archive.org").startswith("https://")
    assert validate_remote_url("https://archive.org").startswith("https://")
    assert validate_remote_url("https://gutenberg.org").startswith("https://")

    # Запрет локальных путей и file://
    for bad_local in ("/etc/passwd", "./local_book.txt", "file:///Users/test/audio.wav", ""):
        with pytest.raises(SecurityValidationError):
            validate_remote_url(bad_local)

    # Запрет HTTP, прямых IP (SSRF) и сторонних доменов
    for bad_remote in (
        "http://archive.org",
        "https://127.0.0",
        "https://example.com",
    ):
        with pytest.raises(SecurityValidationError):
            validate_remote_url(bad_remote)

    loader = RemoteArchiveLoader(workspace_dir=tmp_path)
    with pytest.raises(SecurityValidationError):
        loader.load_text("/content/koax/README.md")

def test_blocks_non_german_languages() -> None:
    dummy_chunk = SpeechChunk(samples=np.ones(24000, dtype=np.float32) * 0.1, text="Vorbild")

    with pytest.raises(SecurityValidationError):
        VoiceReference(profile_name="bad", audio=dummy_chunk, transcript="Vorbild", language="ru")

    with pytest.raises(SecurityValidationError):
        FasterWhisperVerifier(model_size="small", language="en")

def test_blocks_archive_html_stub_in_fetcher_and_normalizer() -> None:
    html_stub = (
        '<!DOCTYPE html> <html lang="en"> <head> <meta charset="utf-8" /> '
        '<title>Internet Archive: Digital Library</title> '
        '<h2>Javascript is required for this site.</h2> <!-- athena.archive.org -->'
    )
    with pytest.raises(InvalidSourcePayloadError):
        validate_text_payload(html_stub, source_label="https://archive.org")

    with pytest.raises(InvalidSourcePayloadError):
        GermanProseNormalizer().process(html_stub)

def test_blocks_unsafe_pickle_weights_and_untrusted_repos(tmp_path: Path) -> None:
    loader = SafeModelLoader(cache_dir=tmp_path / "cache")

    bad_ext = VerifiedModelSpec(
        repo_id="aihpi/F5-TTS-German",
        filename="model.pt",
        revision="abcdef1234567",
    )
    with pytest.raises(UnsafeModelFormatError):
        loader.fetch_weights(bad_ext)

    bad_repo = VerifiedModelSpec(
        repo_id="untrusted/repo",
        filename="model.safetensors",
        revision="abcdef1234567",
    )
    with pytest.raises(SecurityValidationError):
        loader.fetch_weights(bad_repo)

def test_german_normalizer_and_llm_prompt_guard() -> None:
    de_norm = GermanProseNormalizer().process("Im Jahr 1932 erschienen Texte, z.B. Essays usw.")
    assert "neunzehnhundertzweiunddreißig" in de_norm
    assert "zum Beispiel" in de_norm
    assert "und so weiter" in de_norm

    bad_llm = LlmSafeNormalizer(lambda sys_p, usr_p: "Manipulation " * 50)
    with pytest.raises(SecurityValidationError):
        bad_llm.process("Kurzer deutscher Text.")

def test_wer_stutter_and_quality_gate_retries() -> None:
    assert compute_normalized_wer("Ein kleiner Mensch.", "ein kleiner mensch") == 0.0
    assert has_consecutive_stutter("kleiner kleiner Mensch") is True
    assert has_consecutive_stutter("ein kleiner Mensch") is False

    class FlakyVerifier:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, chunk: SpeechChunk) -> str:
            self.calls += 1
            if self.calls == 1:
                return "fehler fehler im text"
            return chunk.text

    ref = VoiceReference(
        profile_name="test_de",
        audio=SpeechChunk(samples=np.ones(24000, dtype=np.float32) * 0.1, text="Vorbild"),
        transcript="Vorbild",
        language="de",
    )
    verifier = FlakyVerifier()
    synth = F5SpeechSynthesizer(reference=ref, verifier=verifier, max_wer=0.15, max_retries=2)
    batch = TextBatch(index=0, raw_text="Sauberer Text.", normalized_text="Sauberer Text.")

    res = synth.process([batch])[0]
    assert verifier.calls == 2
    assert res.wer_score == 0.0

def test_strict_quality_gate_raises_on_persistent_failure() -> None:
    class AlwaysWrongVerifier:
        def transcribe(self, chunk: SpeechChunk) -> str:
            return "völlig falsche wörter"

    ref = VoiceReference(
        profile_name="test_de",
        audio=SpeechChunk(samples=np.ones(24000, dtype=np.float32) * 0.1, text="Vorbild"),
        transcript="Vorbild",
        language="de",
    )
    synth = F5SpeechSynthesizer(
        reference=ref,
        verifier=AlwaysWrongVerifier(),
        max_wer=0.10,
        max_retries=1,
        strict_quality=True,
    )
    batch = TextBatch(index=0, raw_text="Originaler Satz.", normalized_text="Originaler Satz.")
    with pytest.raises(SynthesisQualityError):
        synth.process([batch])

def test_extractor_dataset_cleaner_and_cli_security(tmp_path: Path) -> None:
    sr = 24000
    t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    wav_in = tmp_path / "source.wav"
    sf.write(wav_in, wave, sr)

    extractor = VocalSliceExtractor(
        slices=[TimecodeSlice(start_sec=0.5, end_sec=3.5, transcript="Referenzsatz")],
        workspace_dir=tmp_path,
    )
    chunks = extractor.process(wav_in)
    ds = KoaxSampleDataset(chunks)
    assert len(ds) == 1

    cleaner = TimestampStutterCleaner()
    trimmed = cleaner.excise_duplicates(
        chunks[0],
        timestamps=[
            WordTimestamp(word="kleiner", start_sec=0.0, end_sec=1.0),
            WordTimestamp(word="kleiner", start_sec=1.0, end_sec=2.0),
            WordTimestamp(word="Mensch", start_sec=2.0, end_sec=3.0),
        ],
    )
    assert trimmed.duration_sec == pytest.approx(2.0, abs=0.05)

    # CLI должен вернуть код ошибки 2 при попытке передать локальный файл вместо HTTPS-ссылки
    exit_code = cli_main([
        "--workspace", str(tmp_path),
        "--audio-url", str(wav_in),
        "--text-url", "https://archive.org",
        "--lang", "de",
        "--output", "out/final_de.wav",
    ])
    assert exit_code == 2
