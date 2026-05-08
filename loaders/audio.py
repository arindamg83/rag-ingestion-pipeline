"""Audio loader using Whisper (API or local) for transcription."""

import logging
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import whisper
except ImportError:
    whisper = None  # type: ignore

try:
    from pydub import AudioSegment
    from pydub.utils import mediainfo
except ImportError:
    AudioSegment = None  # type: ignore
    mediainfo = None  # type: ignore

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore

from loaders.base import BaseLoader  # noqa: E402


class AudioLoader(BaseLoader):
    """Load audio files using Whisper for speech-to-text transcription.

    Supports both OpenAI Whisper API and local whisper models.
    Includes cost estimation warnings for long audio when using API.
    """

    # Cost estimation: OpenAI Whisper API is $0.006 per minute
    WHISPER_API_COST_PER_MINUTE = 0.006
    LONG_AUDIO_WARNING_THRESHOLD_MINUTES = 10

    def __init__(
        self,
        provider: str = "api",
        model: str = "base",
        device: str = "cpu",
        api_key: str | None = None,
    ):
        """Initialize AudioLoader.

        Args:
            provider: "api" for OpenAI Whisper API, "local" for local whisper model.
            model: Whisper model size (tiny, base, small, medium, large).
                   Only used for local provider.
            device: "cpu" or "cuda" for local inference.
            api_key: OpenAI API key for API provider.
        """
        self.provider = provider
        self.model = model
        self.device = device
        self.api_key = api_key
        self._local_model = None

    @property
    def supported_extensions(self) -> list[str]:
        return [".mp3", ".wav", ".m4a", ".flac", ".ogg", ".wma"]

    @property
    def loader_name(self) -> str:
        if self.provider == "api":
            return "Audio Loader (Whisper API)"
        return f"Audio Loader (Local Whisper {self.model})"

    def load(self, content: bytes, filename: str) -> str:
        """Transcribe audio to text using Whisper.

        Args:
            content: Raw audio file bytes.
            filename: Original filename (used for format detection).

        Returns:
            Transcribed text.

        Raises:
            RuntimeError: If required dependencies are missing.
        """
        # Save audio to temporary file (whisper requires file path)
        with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            # Estimate duration and cost
            duration_minutes = self._estimate_audio_duration(tmp_path)
            if duration_minutes and self.provider == "api":
                estimated_cost = duration_minutes * self.WHISPER_API_COST_PER_MINUTE
                if duration_minutes > self.LONG_AUDIO_WARNING_THRESHOLD_MINUTES:
                    logger.warning(
                        f"Long audio file detected: {duration_minutes:.1f} minutes. "
                        f"Estimated API cost: ${estimated_cost:.2f}. "
                        "Consider using local whisper for cost savings."
                    )

            # Transcribe based on provider
            if self.provider == "api":
                text = self._transcribe_with_api(tmp_path)
            else:
                text = self._transcribe_with_local(tmp_path)

            return text.strip()

        finally:
            # Clean up temp file
            Path(tmp_path).unlink(missing_ok=True)

    def _estimate_audio_duration(self, audio_path: str) -> float | None:
        """Estimate audio duration in minutes.

        Args:
            audio_path: Path to audio file.

        Returns:
            Duration in minutes, or None if cannot be determined.
        """
        if AudioSegment is None:
            return None

        try:
            audio = AudioSegment.from_file(audio_path)
            duration_seconds = len(audio) / 1000.0  # pydub uses milliseconds
            return duration_seconds / 60.0
        except Exception as exc:
            logger.debug(f"Could not determine audio duration: {exc}")
            return None

    def _transcribe_with_api(self, audio_path: str) -> str:
        """Transcribe using OpenAI Whisper API.

        Args:
            audio_path: Path to audio file.

        Returns:
            Transcribed text.

        Raises:
            RuntimeError: If OpenAI client unavailable or transcription fails.
        """
        if OpenAI is None:
            raise RuntimeError(
                "OpenAI library required for Whisper API. "
                "Install with: pip install openai"
            )

        if not self.api_key:
            raise RuntimeError(
                "OpenAI API key required for Whisper API. "
                "Set OPENAI_API_KEY environment variable."
            )

        try:
            client = OpenAI(api_key=self.api_key)
            with open(audio_path, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="whisper-1", file=audio_file
                )
            return transcript.text

        except Exception as exc:
            # Try fallback to local if API fails
            logger.warning(f"Whisper API failed: {exc}. Attempting local fallback...")
            if whisper is not None:
                return self._transcribe_with_local(audio_path)
            raise RuntimeError(f"Whisper API transcription failed: {exc}") from exc

    def _transcribe_with_local(self, audio_path: str) -> str:
        """Transcribe using local whisper model.

        Args:
            audio_path: Path to audio file.

        Returns:
            Transcribed text.

        Raises:
            RuntimeError: If whisper library unavailable.
        """
        if whisper is None:
            raise RuntimeError(
                "openai-whisper library required for local transcription. "
                "Install with: pip install openai-whisper"
            )

        # Load model (cached after first call)
        if self._local_model is None:
            logger.info(f"Loading whisper model: {self.model} on {self.device}")
            self._local_model = whisper.load_model(self.model, device=self.device)

        # Transcribe
        result = self._local_model.transcribe(audio_path)
        return result["text"]
