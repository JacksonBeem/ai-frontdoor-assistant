from __future__ import annotations

"""
Piper setup notes (Windows MVP path):
1) Install pip package: `pip install piper-tts`
2) Download a voice ONNX model + config from https://github.com/rhasspy/piper/releases
3) Set `tts.voice` in config/settings.yaml to the local .onnx model path.
4) Ensure `piper` is on PATH (or install via pip package scripts).
"""

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

try:
    import winsound
except ImportError:  # pragma: no cover
    winsound = None  # type: ignore[assignment]


class Speaker:
    """Simple blocking TTS wrapper. App-level queue/thread handles non-blocking behavior."""

    def __init__(
        self,
        engine: str,
        voice: str,
        output_device: str = "default",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.engine = engine.lower()
        self.voice = voice
        self.output_device = output_device
        self.available = False
        self._piper_model_path: Optional[Path] = None
        self._coqui = None

        if self.engine == "piper":
            self.available = self._init_piper()
        elif self.engine == "coqui":
            self.available = self._init_coqui()
        else:
            self.logger.warning("Unknown TTS engine '%s'. Audio disabled.", self.engine)
            self.available = False

    def _resolve_piper_model(self) -> Optional[Path]:
        candidate = Path(self.voice)
        if candidate.exists():
            return candidate

        fallback_candidates = [
            Path("models") / f"{self.voice}.onnx",
            Path("voices") / f"{self.voice}.onnx",
            Path(f"{self.voice}.onnx"),
        ]
        for item in fallback_candidates:
            if item.exists():
                return item
        return None

    def _init_piper(self) -> bool:
        if shutil.which("piper") is None:
            self.logger.warning("Piper executable not found on PATH. Audio disabled.")
            return False
        model_path = self._resolve_piper_model()
        if model_path is None:
            self.logger.warning(
                "Piper voice model not found for '%s'. Set tts.voice to a valid .onnx path. Audio disabled.",
                self.voice,
            )
            return False
        self._piper_model_path = model_path
        return True

    def _init_coqui(self) -> bool:
        try:
            from TTS.api import TTS  # type: ignore[import]

            self._coqui = TTS(model_name=self.voice, progress_bar=False, gpu=False)
            return True
        except Exception as exc:
            self.logger.warning("Coqui TTS init failed: %s. Audio disabled.", exc)
            return False

    def _play_wav(self, wav_path: Path) -> None:
        if winsound is None:
            self.logger.warning("winsound unavailable on this platform. Cannot play TTS output.")
            return
        winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)

    def _speak_with_piper(self, text: str) -> None:
        if self._piper_model_path is None:
            raise RuntimeError("Piper model path not configured")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            wav_path = Path(tmp_file.name)

        try:
            proc = subprocess.run(
                ["piper", "--model", str(self._piper_model_path), "--output_file", str(wav_path)],
                input=text.encode("utf-8"),
                check=False,
                capture_output=True,
            )
            if proc.returncode != 0:
                stderr = proc.stderr.decode("utf-8", errors="ignore")
                raise RuntimeError(f"Piper failed ({proc.returncode}): {stderr}")
            self._play_wav(wav_path)
        finally:
            if wav_path.exists():
                wav_path.unlink()

    def _speak_with_coqui(self, text: str) -> None:
        if self._coqui is None:
            raise RuntimeError("Coqui model not initialized")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            wav_path = Path(tmp_file.name)
        try:
            self._coqui.tts_to_file(text=text, file_path=str(wav_path))
            self._play_wav(wav_path)
        finally:
            if wav_path.exists():
                wav_path.unlink()

    def speak(self, text: str) -> None:
        if not self.available:
            return
        if not text.strip():
            return
        try:
            if self.engine == "piper":
                self._speak_with_piper(text)
            elif self.engine == "coqui":
                self._speak_with_coqui(text)
        except Exception as exc:
            self.logger.warning("TTS failed (%s). Disabling audio for stability.", exc)
            self.available = False
