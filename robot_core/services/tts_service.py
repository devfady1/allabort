import asyncio
import io
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import edge_tts
from django.conf import settings
from pydub import AudioSegment

_MARKDOWN_SYMBOL_RE = re.compile(r"[*_`~#]+")


class TTSConversionError(Exception):
    """Raised when Edge TTS synthesis or ffmpeg/pydub WAV conversion fails."""


@dataclass(frozen=True, slots=True)
class TTSAudio:
    file_path: Path
    relative_path: str
    audio_url: str
    audio_bytes: bytes


def _prepare_spoken_text(text: str) -> str:
    cleaned = _MARKDOWN_SYMBOL_RE.sub("", (text or "").strip())
    return re.sub(r"\s+", " ", cleaned).strip()


def _convert_mp3_to_esp32_wav(mp3_bytes: bytes) -> bytes:
    if not mp3_bytes:
        raise TTSConversionError("Edge TTS produced an empty audio stream.")
    try:
        segment = AudioSegment.from_file(io.BytesIO(mp3_bytes), format="mp3")
        mono_16k = segment.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        wav_buffer = io.BytesIO()
        mono_16k.export(wav_buffer, format="wav", parameters=["-acodec", "pcm_s16le"])
        return wav_buffer.getvalue()
    except FileNotFoundError as exc:
        raise TTSConversionError(
            "ffmpeg executable was not found. Install ffmpeg for pydub WAV conversion."
        ) from exc
    except Exception as exc:
        raise TTSConversionError(f"Failed to convert TTS audio to 16kHz Mono WAV: {exc}") from exc


async def synthesize_speech(text: str, voice: str | None = None) -> TTSAudio:
    """Synthesize speech with edge-tts: save native 24kHz MP3 for apps and 16kHz Mono WAV for ESP32."""
    clean_text = _prepare_spoken_text(text)
    if not clean_text:
        raise ValueError("Cannot synthesize empty TTS text.")

    selected_voice = (voice or "").strip() or getattr(
        settings, "DEFAULT_TTS_VOICE", "ar-EG-SalmaNeural"
    )
    rate = str(getattr(settings, "TTS_RATE", "+4%")).strip() or "+0%"
    pitch = str(getattr(settings, "TTS_PITCH", "+0Hz")).strip() or "+0Hz"

    mp3_buffer = io.BytesIO()
    try:
        try:
            communicate = edge_tts.Communicate(
                text=clean_text,
                voice=selected_voice,
                rate=rate,
                pitch=pitch,
            )
        except TypeError:
            communicate = edge_tts.Communicate(text=clean_text, voice=selected_voice)
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                mp3_buffer.write(chunk["data"])
    except Exception as exc:
        raise TTSConversionError(f"edge-tts synthesis failed: {exc}") from exc

    mp3_bytes = mp3_buffer.getvalue()
    wav_bytes = await asyncio.to_thread(_convert_mp3_to_esp32_wav, mp3_bytes)

    chats_dir = Path(settings.MEDIA_ROOT) / "chats"
    chats_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.mp3"
    file_path = chats_dir / filename
    await asyncio.to_thread(file_path.write_bytes, mp3_bytes)

    relative_path = f"chats/{filename}"
    media_url = str(getattr(settings, "MEDIA_URL", "/media/")).rstrip("/")
    audio_url = f"{media_url}/{relative_path}"

    return TTSAudio(
        file_path=file_path,
        relative_path=relative_path,
        audio_url=audio_url,
        audio_bytes=wav_bytes,
    )
