"""Tests for AudioLoader."""

from unittest.mock import MagicMock, mock_open, patch

import pytest

from rag_pipeline.loaders.audio import AudioLoader


class TestAudioLoader:
    """Tests for audio transcription loading."""

    def test_supported_extensions(self):
        loader = AudioLoader()
        expected = [".mp3", ".wav", ".m4a", ".flac", ".ogg", ".wma"]
        assert loader.supported_extensions == expected

    def test_loader_name_api_provider(self):
        loader = AudioLoader(provider="api")
        assert loader.loader_name == "Audio Loader (Whisper API)"

    def test_loader_name_local_provider(self):
        loader = AudioLoader(provider="local", model="small")
        assert loader.loader_name == "Audio Loader (Local Whisper small)"

    @patch("builtins.open", new_callable=mock_open, read_data=b"fake audio")
    @patch("rag_pipeline.loaders.audio.tempfile.NamedTemporaryFile")
    @patch("rag_pipeline.loaders.audio.Path")
    @patch("rag_pipeline.loaders.audio.OpenAI")
    def test_load_with_api_provider(self, mock_openai_class, mock_path, mock_tempfile, mock_file):
        loader = AudioLoader(provider="api", api_key="test-key")

        # Setup mocks
        mock_tmp = MagicMock()
        mock_tmp.name = "/tmp/audio.mp3"
        mock_tempfile.return_value.__enter__.return_value = mock_tmp

        mock_client = MagicMock()
        mock_transcript = MagicMock()
        mock_transcript.text = "  Transcribed text from API  "
        mock_client.audio.transcriptions.create.return_value = mock_transcript
        mock_openai_class.return_value = mock_client

        # Mock path cleanup and small file size (< 24 MB)
        mock_path_obj = MagicMock()
        mock_path_obj.stat.return_value.st_size = 1024
        mock_path.return_value = mock_path_obj

        result = loader.load(b"fake audio bytes", "audio.mp3")

        assert result == "Transcribed text from API"
        mock_openai_class.assert_called_once_with(api_key="test-key")

    @patch("rag_pipeline.loaders.audio.tempfile.NamedTemporaryFile")
    @patch("rag_pipeline.loaders.audio.Path")
    @patch("rag_pipeline.loaders.audio.whisper")
    def test_load_with_local_provider(self, mock_whisper, mock_path, mock_tempfile):
        loader = AudioLoader(provider="local", model="base")

        # Setup mocks
        mock_tmp = MagicMock()
        mock_tmp.name = "/tmp/audio.wav"
        mock_tempfile.return_value.__enter__.return_value = mock_tmp

        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "Local whisper transcription"}
        mock_whisper.load_model.return_value = mock_model

        mock_path_obj = MagicMock()
        mock_path.return_value = mock_path_obj

        result = loader.load(b"audio bytes", "audio.wav")

        assert result == "Local whisper transcription"
        mock_whisper.load_model.assert_called_once_with("base", device="cpu")

    @patch("builtins.open", new_callable=mock_open, read_data=b"fake audio")
    @patch("rag_pipeline.loaders.audio.tempfile.NamedTemporaryFile")
    @patch("rag_pipeline.loaders.audio.Path")
    @patch("rag_pipeline.loaders.audio.AudioSegment")
    @patch("rag_pipeline.loaders.audio.OpenAI")
    def test_load_warns_on_long_audio(
        self, mock_openai_class, mock_audio_segment, mock_path, mock_tempfile, mock_file, caplog
    ):
        loader = AudioLoader(provider="api", api_key="test-key")

        # Setup mocks
        mock_tmp = MagicMock()
        mock_tmp.name = "/tmp/long_audio.mp3"
        mock_tempfile.return_value.__enter__.return_value = mock_tmp

        # Mock 15-minute audio (900,000 milliseconds)
        mock_audio = MagicMock()
        mock_audio.__len__.return_value = 900000
        mock_audio_segment.from_file.return_value = mock_audio

        mock_client = MagicMock()
        mock_transcript = MagicMock()
        mock_transcript.text = "Long audio transcription"
        mock_client.audio.transcriptions.create.return_value = mock_transcript
        mock_openai_class.return_value = mock_client

        mock_path_obj = MagicMock()
        mock_path_obj.stat.return_value.st_size = 1024
        mock_path.return_value = mock_path_obj

        with caplog.at_level("WARNING"):
            result = loader.load(b"long audio", "long.mp3")

        assert result == "Long audio transcription"
        assert "Long audio file detected" in caplog.text
        assert "15.0 minutes" in caplog.text
        assert "$0.09" in caplog.text  # 15 * 0.006

    @patch("rag_pipeline.loaders.audio.tempfile.NamedTemporaryFile")
    @patch("rag_pipeline.loaders.audio.Path")
    @patch("rag_pipeline.loaders.audio.OpenAI")
    def test_load_requires_api_key_for_api_provider(self, mock_openai_class, mock_path, mock_tempfile):
        loader = AudioLoader(provider="api", api_key=None)

        mock_tmp = MagicMock()
        mock_tmp.name = "/tmp/audio.mp3"
        mock_tempfile.return_value.__enter__.return_value = mock_tmp

        mock_path_obj = MagicMock()
        mock_path.return_value = mock_path_obj

        with pytest.raises(RuntimeError, match="OpenAI API key required"):
            loader.load(b"audio", "audio.mp3")

    @patch("rag_pipeline.loaders.audio.tempfile.NamedTemporaryFile")
    @patch("rag_pipeline.loaders.audio.Path")
    @patch("rag_pipeline.loaders.audio.whisper", None)
    def test_load_requires_whisper_for_local_provider(self, mock_path, mock_tempfile):
        loader = AudioLoader(provider="local")

        mock_tmp = MagicMock()
        mock_tmp.name = "/tmp/audio.mp3"
        mock_tempfile.return_value.__enter__.return_value = mock_tmp

        mock_path_obj = MagicMock()
        mock_path.return_value = mock_path_obj

        with pytest.raises(RuntimeError, match="openai-whisper library required"):
            loader.load(b"audio", "audio.mp3")

    @patch("rag_pipeline.loaders.audio.tempfile.NamedTemporaryFile")
    @patch("rag_pipeline.loaders.audio.Path")
    @patch("rag_pipeline.loaders.audio.OpenAI")
    @patch("rag_pipeline.loaders.audio.whisper")
    def test_load_falls_back_to_local_on_api_failure(
        self, mock_whisper, mock_openai_class, mock_path, mock_tempfile
    ):
        loader = AudioLoader(provider="api", api_key="test-key")

        mock_tmp = MagicMock()
        mock_tmp.name = "/tmp/audio.mp3"
        mock_tempfile.return_value.__enter__.return_value = mock_tmp

        # API fails
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.side_effect = Exception("API error")
        mock_openai_class.return_value = mock_client

        # Local succeeds
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "Fallback transcription"}
        mock_whisper.load_model.return_value = mock_model

        mock_path_obj = MagicMock()
        mock_path.return_value = mock_path_obj

        result = loader.load(b"audio", "audio.mp3")

        assert result == "Fallback transcription"

    @patch("rag_pipeline.loaders.audio.tempfile.NamedTemporaryFile")
    @patch("rag_pipeline.loaders.audio.Path")
    @patch("rag_pipeline.loaders.audio.whisper")
    def test_load_handles_multiple_formats(self, mock_whisper, mock_path, mock_tempfile):
        loader = AudioLoader(provider="local")
        formats = ["test.mp3", "test.wav", "test.m4a", "test.flac"]

        mock_model = MagicMock()
        mock_whisper.load_model.return_value = mock_model

        for filename in formats:
            mock_tmp = MagicMock()
            mock_tmp.name = f"/tmp/{filename}"
            mock_tempfile.return_value.__enter__.return_value = mock_tmp

            mock_model.transcribe.return_value = {"text": f"Text from {filename}"}

            mock_path_obj = MagicMock()
            mock_path.return_value = mock_path_obj

            result = loader.load(b"audio bytes", filename)
            assert filename in result or "Text from" in result

    @patch("builtins.open", new_callable=mock_open, read_data=b"fake audio")
    @patch("rag_pipeline.loaders.audio.tempfile.NamedTemporaryFile")
    @patch("rag_pipeline.loaders.audio.Path")
    @patch("rag_pipeline.loaders.audio.AudioSegment", None)
    @patch("rag_pipeline.loaders.audio.OpenAI")
    def test_load_handles_missing_pydub_gracefully(
        self, mock_openai_class, mock_path, mock_tempfile, mock_file
    ):
        """Test that missing pydub doesn't break transcription, just skips duration estimation."""
        loader = AudioLoader(provider="api", api_key="test-key")

        mock_tmp = MagicMock()
        mock_tmp.name = "/tmp/audio.mp3"
        mock_tempfile.return_value.__enter__.return_value = mock_tmp

        mock_client = MagicMock()
        mock_transcript = MagicMock()
        mock_transcript.text = "Transcription without duration check"
        mock_client.audio.transcriptions.create.return_value = mock_transcript
        mock_openai_class.return_value = mock_client

        mock_path_obj = MagicMock()
        mock_path_obj.stat.return_value.st_size = 1024
        mock_path.return_value = mock_path_obj

        result = loader.load(b"audio", "audio.mp3")

        # Should still work, just without duration estimation
        assert result == "Transcription without duration check"

    @patch("rag_pipeline.loaders.audio.tempfile.NamedTemporaryFile")
    @patch("rag_pipeline.loaders.audio.Path")
    @patch("rag_pipeline.loaders.audio.whisper")
    def test_load_reuses_local_model(self, mock_whisper, mock_path, mock_tempfile):
        """Test that local whisper model is loaded once and reused."""
        loader = AudioLoader(provider="local")

        mock_tmp = MagicMock()
        mock_tmp.name = "/tmp/audio.mp3"
        mock_tempfile.return_value.__enter__.return_value = mock_tmp

        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "First transcription"}
        mock_whisper.load_model.return_value = mock_model

        mock_path_obj = MagicMock()
        mock_path.return_value = mock_path_obj

        # First load
        loader.load(b"audio1", "audio1.mp3")
        assert mock_whisper.load_model.call_count == 1

        # Second load - should reuse model
        mock_model.transcribe.return_value = {"text": "Second transcription"}
        loader.load(b"audio2", "audio2.mp3")
        assert mock_whisper.load_model.call_count == 1  # Still 1, not 2

    def test_transcribe_with_api_uses_single_call_for_small_files(self, tmp_path):
        """Files <24 MB should NOT be chunked."""
        small_audio = tmp_path / "small.mp3"
        small_audio.write_bytes(b"\x00" * 1024)  # 1 KB
        loader = AudioLoader(provider="api", api_key="sk-test")
        with patch("rag_pipeline.loaders.audio.OpenAI") as mock_openai:
            mock_client = MagicMock()
            mock_client.audio.transcriptions.create.return_value = MagicMock(
                text="hello world"
            )
            mock_openai.return_value = mock_client
            result = loader._transcribe_with_api(str(small_audio))
        assert result == "hello world"
        # exactly one API call
        assert mock_client.audio.transcriptions.create.call_count == 1

    def test_transcribe_with_api_chunks_large_files(self, tmp_path, monkeypatch):
        """Files >24 MB should be split into ~5-min chunks; each chunk gets one API call."""
        large_audio = tmp_path / "large.mp3"
        large_audio.write_bytes(b"\x00" * (25 * 1024 * 1024 + 1))  # just over 24 MB
        loader = AudioLoader(provider="api", api_key="sk-test")

        # Mock pydub AudioSegment to return a 17-minute (3-chunk @ 5 min + tail) audio
        fake_segment = MagicMock()
        fake_segment.__len__.return_value = 17 * 60 * 1000  # 17 minutes in ms
        fake_segment.__getitem__.return_value = fake_segment  # slicing returns same mock
        fake_segment.export = MagicMock()

        with patch("rag_pipeline.loaders.audio.AudioSegment") as mock_audio_segment:
            mock_audio_segment.from_file.return_value = fake_segment
            with patch("rag_pipeline.loaders.audio.OpenAI") as mock_openai:
                mock_client = MagicMock()
                # Return chunk-specific texts so we can verify concatenation
                mock_client.audio.transcriptions.create.side_effect = [
                    MagicMock(text="chunk one"),
                    MagicMock(text="chunk two"),
                    MagicMock(text="chunk three"),
                    MagicMock(text="chunk four"),  # safety net if math splits differently
                ]
                mock_openai.return_value = mock_client
                result = loader._transcribe_with_api(str(large_audio))

        # 17 min / 5 min = 4 chunks (3 full + 1 partial)
        assert mock_client.audio.transcriptions.create.call_count == 4
        assert "chunk one" in result and "chunk two" in result and "chunk three" in result

    def test_transcribe_with_api_chunked_raises_without_pydub(self, tmp_path):
        """If pydub is unavailable, chunking should fail loudly, not silently."""
        large_audio = tmp_path / "large.mp3"
        large_audio.write_bytes(b"\x00" * (25 * 1024 * 1024 + 1))
        loader = AudioLoader(provider="api", api_key="sk-test")
        with patch("rag_pipeline.loaders.audio.AudioSegment", None):
            with patch("rag_pipeline.loaders.audio.OpenAI") as mock_openai:
                mock_openai.return_value = MagicMock()
                with pytest.raises(RuntimeError, match="pydub"):
                    loader._transcribe_with_api(str(large_audio))


