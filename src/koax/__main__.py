from __future__ import annotations

import argparse
import sys
from pathlib import Path

from koax.assembler import MasterTrackAssembler, export_wav
from koax.chunker import SentenceBatcher
from koax.cleaner import SilenceTrimmer
from koax.domain import ComputeDevice, KoaxError
from koax.extractor import TimecodeSlice, VocalSliceExtractor
from koax.f5_engine import (
    F5SpeechSynthesizer,
    FasterWhisperVerifier,
    VoiceReference,
)
from koax.fetcher import RemoteArchiveLoader
from koax.normalizer import GermanProseNormalizer

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="koax",
        description="Детерминированный пайплайн синтеза немецких аудиокниг по прямым HTTPS-ссылкам.",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Корневая рабочая директория для сохранения результата.",
    )
    parser.add_argument(
        "--audio-url",
        required=True,
        help="Прямая HTTPS-ссылка на аудиореференс (archive.org, wikimedia.org).",
    )
    parser.add_argument(
        "--ref-start",
        type=float,
        default=0.2,
        help="Начало референсного отрезка в секундах (по умолчанию: 0.2).",
    )
    parser.add_argument(
        "--ref-end",
        type=float,
        default=8.5,
        help="Конец референсного отрезка в секундах (по умолчанию: 8.5).",
    )
    parser.add_argument(
        "--ref-text",
        default="",
        help="Текст эталона на немецком (если не указан — распознаётся через Faster-Whisper).",
    )
    parser.add_argument(
        "--text-url",
        required=True,
        help="Прямая HTTPS-ссылка на .txt (archive.org, gutenberg.org, zeno.org).",
    )
    parser.add_argument(
        "--lang",
        choices=("de",),
        default="de",
        help="Язык конвейера (поддерживается только немецкий: 'de').",
    )
    parser.add_argument(
        "--whisper-model",
        default="small",
        help="Модель Faster-Whisper из белого списка (по умолчанию: small).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=220,
        help="Максимальный размер одного батча в символах (по умолчанию: 220).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/audio_demo/output_de.wav"),
        help="Путь сохранения итогового WAV-файла внутри workspace.",
    )
    return parser

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        loader = RemoteArchiveLoader(workspace_dir=args.workspace)
        raw_text = loader.load_text(args.text_url)
        wav_24k = loader.prepare_audio_wav(args.audio_url)

        extractor = VocalSliceExtractor(
            slices=[
                TimecodeSlice(
                    start_sec=args.ref_start,
                    end_sec=args.ref_end,
                    transcript=args.ref_text,
                )
            ],
            workspace_dir=args.workspace,
        )
        ref_chunk = extractor.process(wav_24k)[0]

        verifier = FasterWhisperVerifier(
            model_size=args.whisper_model,
            language="de",
            device=ComputeDevice.CPU,
        )

        transcript = args.ref_text.strip() or verifier.transcribe(ref_chunk)
        ref_chunk.text = transcript

        voice_ref = VoiceReference(
            profile_name="speaker_de",
            audio=ref_chunk,
            transcript=transcript,
            language="de",
        )

        pipeline = (
            GermanProseNormalizer()
            | SentenceBatcher(max_chars=args.max_chars)
            | F5SpeechSynthesizer(
                reference=voice_ref,
                verifier=verifier,
                repo_id="aihpi/F5-TTS-German",
                max_wer=0.35,
                max_retries=1,
            )
            | SilenceTrimmer()
            | MasterTrackAssembler(target_rms=0.08)
        )

        final_chunk = pipeline.process(raw_text)
        out_path = export_wav(final_chunk, args.workspace / args.output, args.workspace)
        print(f"Успешно собрано: {out_path} ({final_chunk.duration_sec:.2f}с)")
        return 0
    except KoaxError as exc:
        print(f"[koax error] {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
