import re
import shutil
import urllib.parse
from pathlib import Path

import soundfile as sf
from koax.extractor import TimecodeSlice, VocalSliceExtractor
from koax.fetcher import RemoteArchiveLoader

root = Path(".")
loader = RemoteArchiveLoader(workspace_dir=root)

# Абзац Юнгера
junger_url = "https://dn710306.ca.archive.org/0/items/ernst-junger-der-arbeiter_202602/Ernst%20J%C3%BCnger%20-%20Der%20Arbeiter_djvu.txt"
raw_book = loader.load_text(junger_url)
start_marker_j = "Das Werk über den Arbeiter erschien im Herbst 1932"
idx = raw_book.find(start_marker_j)
excerpt_raw = raw_book[idx : idx + 1500]
cleaned_ocr = re.sub(r"-\s*\n\s*", "", excerpt_raw)
cleaned_ocr = re.sub(r"[\[\{]\d+[\]\}]", "", cleaned_ocr)
cleaned_ocr = cleaned_ocr.replace("begrüfsen", "begrüßen").replace("Freignissen", "Ereignissen")
cleaned_ocr = re.sub(r"\s+", " ", cleaned_ocr).strip()
junger_paragraph = " ".join(re.split(r"(?<=[.!?])\s+", cleaned_ocr)[:3])

# Абзац Братьев Гримм
grimm_url = (
    "https://dn720006.ca.archive.org/0/items/"
    "grimms-marchen-alle-250-kinder-und-hausmarchen-der-bruder-grimm-editor-lord-henfield-2022/"
    + urllib.parse.quote(
        "Grimms Märchen, Alle 250 Kinder- und Hausmärchen der Brüder Grimm, Editor Lord Henfield, 2022_djvu.txt"
    )
)
text_full = loader.load_text(grimm_url)
start_idx = text_full.find("In den alten Zeiten, wo das Wünschen noch geholfen hat")
end_idx = text_full.find("KHM 2. KATZE UND MAUS IN GESELLSCHAFT", start_idx)
froschkoenig_raw = text_full[start_idx:end_idx]

froschkoenig_clean = re.sub(r"Copyright © 2022 by Lord Henfield[^\n]*", "", froschkoenig_raw)
froschkoenig_clean = re.sub(r"SEITE\s+\d+", "", froschkoenig_clean)
froschkoenig_clean = re.sub(r"Alle 250 KINDER- UND HAUSMÄRCHEN DER BRÜDER GRIMM", "", froschkoenig_clean)
froschkoenig_clean = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", froschkoenig_clean)
froschkoenig_clean = re.sub(r"\n{3,}", "\n\n", froschkoenig_clean).strip()
grimm_paragraph = [p.strip() for p in froschkoenig_clean.split("\n\n") if p.strip()][0]

# 3. Исходный и очищенный голосовой референс
audio_dir = Path("docs/audio")
audio_dir.mkdir(parents=True, exist_ok=True)

ref_url = "https://dn710108.ca.archive.org/0/items/11.-rammstein-nebel-halleluja/07.%20Rammstein%20-%20Spieluhr.mp3"
raw_wav = loader.prepare_audio_wav(ref_url, output_name="spieluhr_raw_10s.wav", max_duration_sec=10.0)
shutil.copy2(raw_wav, audio_dir / "reference_raw.wav")

extractor = VocalSliceExtractor(
    slices=[TimecodeSlice(start_sec=0.2, end_sec=8.5, transcript="")],
    workspace_dir=root,
    cutoff_hz=130.0,
)
clean_ref = extractor.process(raw_wav)[0]
sf.write(str(audio_dir / "reference_clean.wav"), clean_ref.samples, clean_ref.sample_rate)

# 4. Подставляем тексты в шаблон index.qmd
qmd_path = Path("docs/index.qmd")
content = qmd_path.read_text(encoding="utf-8")
content = content.replace("{{JUNGER_TEXT}}", junger_paragraph)
content = content.replace("{{GRIMM_TEXT}}", grimm_paragraph)
qmd_path.write_text(content, encoding="utf-8")
