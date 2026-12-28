from array import array
import asyncio
import base64
import io
import logging
import re
import struct
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import edge_tts
import httpx
from django.conf import settings
from pydub import AudioSegment

from .gemini_client import GeminiClient, GeminiClientError

logger = logging.getLogger(__name__)

_MARKDOWN_SYMBOL_RE = re.compile(r"[*_`~#]+")
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U00002600-\U000026FF]+",
    flags=re.UNICODE,
)
_RATE_RE = re.compile(r"rate=(\d+)")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

# Fast circuit breaker when Gemini Preview TTS hits free-tier RPM/RPD quota
_GEMINI_TTS_COOLDOWN_UNTIL: float = 0.0
_GEMINI_TTS_COOLDOWN_SECONDS: float = 75.0
_HABIBI_COOLDOWN_UNTIL: float = 0.0
_HABIBI_COOLDOWN_SECONDS: float = 45.0
_HABIBI_REF_CACHE: dict[str, str] = {}
_SHARED_TTS_CLIENT: GeminiClient | None = None
_SHARED_TTS_CLIENT_MODEL: str = ""

GEMINI_PREBUILT_VOICES = frozenset(
    {
        "Zephyr",
        "Puck",
        "Charon",
        "Kore",
        "Fenrir",
        "Leda",
        "Orus",
        "Aoede",
        "Callirrhoe",
        "Autonoe",
        "Enceladus",
        "Iapetus",
        "Umbriel",
        "Algieba",
        "Despina",
        "Erinome",
        "Algenib",
        "Rasalgethi",
        "Laomedeia",
        "Achernar",
        "Alnilam",
        "Schedar",
        "Gacrux",
        "Pulcherrima",
        "Achird",
        "Zubenelgenubi",
        "Vindemiatrix",
        "Sadachbia",
        "Sadaltager",
        "Sulafat",
    }
)

EDGE_TO_GEMINI_VOICE_MAP = {
    "ar-EG-SalmaNeural": "Aoede",
    "ar-EG-ShakirNeural": "Puck",
    "ar-SA-ZariyahNeural": "Kore",
    "ar-SA-HamedNeural": "Charon",
    "en-US-JennyNeural": "Aoede",
    "en-US-GuyNeural": "Puck",
}

_MOOD_EDGE_PROSODY: dict[str, tuple[str, str]] = {
    "HAPPY": ("+9%", "+3Hz"),
    "ANGRY": ("+7%", "-3Hz"),
    "TIRED": ("-6%", "-4Hz"),
    "DEFAULT": ("+6%", "+1Hz"),
}

_MOOD_GEMINI_TONE: dict[str, str] = {
    "HAPPY": "cheerful, upbeat, smiling, and enthusiastic",
    "ANGRY": "playfully annoyed, emphatic, and expressive",
    "TIRED": "relaxed, sleepy, gentle, and warm",
    "DEFAULT": "warm, lively, spontaneous, and friendly",
}


class TTSConversionError(Exception):
    """Raised when TTS synthesis or ffmpeg/pydub audio conversion fails."""


@dataclass(frozen=True, slots=True)
class TTSAudio:
    file_path: Path
    relative_path: str
    audio_url: str
    audio_bytes: bytes


def estimate_wav_duration_ms(wav_bytes: bytes) -> int:
    """Inspect RIFF WAV header (or raw 16-bit PCM) to compute playback duration in ms."""
    if not wav_bytes:
        return 0
    if len(wav_bytes) >= 44 and wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                rate = wf.getframerate() or 16000
                frames = wf.getnframes()
                return max(120, int((frames * 1000) / rate))
        except Exception:
            pass
        byte_rate = struct.unpack_from("<I", wav_bytes, 28)[0]
        if byte_rate > 0:
            return max(120, int(((len(wav_bytes) - 44) * 1000) / byte_rate))
    rate = _target_esp32_rate()
    return max(120, int((len(wav_bytes) * 1000) / (rate * 2)))


def inspect_wav_sample_rate(wav_bytes: bytes, fallback: int = 24000) -> int:
    if len(wav_bytes) >= 28 and wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE":
        rate = struct.unpack_from("<I", wav_bytes, 24)[0]
        if 8000 <= rate <= 48000:
            return int(rate)
    return fallback


def _prepare_spoken_text(text: str) -> str:
    cleaned = _MARKDOWN_SYMBOL_RE.sub("", (text or "").strip())
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = cleaned.replace("ـ", "")
    cleaned = re.sub(r"\s*[/|\\]+\s*", "، ", cleaned)
    cleaned = re.sub(r"\.{2,}", "... ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _resolve_gemini_voice(voice: str | None) -> str:
    candidate = (voice or "").strip()
    if candidate in GEMINI_PREBUILT_VOICES:
        return candidate
    if candidate in EDGE_TO_GEMINI_VOICE_MAP:
        return EDGE_TO_GEMINI_VOICE_MAP[candidate]
    default_gemini = str(getattr(settings, "GEMINI_TTS_VOICE", "Puck")).strip()
    return default_gemini if default_gemini in GEMINI_PREBUILT_VOICES else "Puck"


def _target_esp32_rate() -> int:
    rate = int(getattr(settings, "ESP32_AUDIO_SAMPLE_RATE", 24000))
    return rate if rate in (16000, 22050, 24000) else 24000


def _resample_pcm16_mono(pcm_bytes: bytes, source_rate: int, target_rate: int) -> bytes:
    """Fast in-memory 16-bit mono linear resampler (avoids spawning an extra ffmpeg process)."""
    if source_rate == target_rate or not pcm_bytes:
        return pcm_bytes

    samples = array("h")
    samples.frombytes(pcm_bytes)
    src_len = len(samples)
    if src_len <= 1:
        return pcm_bytes

    dst_len = max(1, int(round(src_len * target_rate / source_rate)))
    ratio = (src_len - 1) / max(1, dst_len - 1)
    out = array("h", [0]) * dst_len
    for i in range(dst_len):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        s0 = samples[idx]
        s1 = samples[idx + 1] if idx + 1 < src_len else s0
        out[i] = int(s0 + (s1 - s0) * frac)
    return out.tobytes()


def _wrap_pcm16_as_wav(pcm_bytes: bytes, sample_rate: int) -> bytes:
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return wav_buffer.getvalue()


def _pcm_to_wav_and_mp3(
    pcm_bytes: bytes,
    source_rate: int = 24000,
    target_esp_rate: int = 24000,
) -> tuple[bytes, bytes]:
    if not pcm_bytes:
        raise TTSConversionError("Gemini TTS returned an empty PCM buffer.")

    if len(pcm_bytes) % 2 == 1:
        pcm_bytes = pcm_bytes[:-1]

    esp_pcm = (
        pcm_bytes
        if source_rate == target_esp_rate
        else _resample_pcm16_mono(pcm_bytes, source_rate, target_esp_rate)
    )
    wav_bytes = _wrap_pcm16_as_wav(esp_pcm, target_esp_rate)

    try:
        segment = AudioSegment(
            data=pcm_bytes,
            sample_width=2,
            frame_rate=source_rate,
            channels=1,
        )
        mp3_buffer = io.BytesIO()
        segment.export(mp3_buffer, format="mp3", bitrate="64k")
        mp3_bytes = mp3_buffer.getvalue()
    except Exception:
        mp3_bytes = wav_bytes

    return wav_bytes, mp3_bytes


def _extract_gemini_audio_part(response_data: dict[str, Any]) -> tuple[bytes, int]:
    candidates = response_data.get("candidates") or []
    for candidate in candidates:
        parts = (candidate.get("content") or {}).get("parts") or []
        for part in parts:
            inline = part.get("inlineData") if isinstance(part, dict) else None
            if not isinstance(inline, dict):
                continue
            b64_data = inline.get("data")
            if not b64_data:
                continue
            mime = str(inline.get("mimeType") or "audio/L16;rate=24000")
            match = _RATE_RE.search(mime)
            sample_rate = int(match.group(1)) if match else 24000
            return base64.b64decode(b64_data), sample_rate
    raise GeminiClientError("Gemini TTS response contained no inline audio data.")


def _get_shared_tts_client(model: str) -> GeminiClient:
    global _SHARED_TTS_CLIENT, _SHARED_TTS_CLIENT_MODEL
    if _SHARED_TTS_CLIENT is None or _SHARED_TTS_CLIENT_MODEL != model:
        timeout = float(getattr(settings, "GEMINI_TTS_TIMEOUT_SECONDS", 9.0))
        _SHARED_TTS_CLIENT = GeminiClient(models=[model], timeout_seconds=timeout)
        _SHARED_TTS_CLIENT_MODEL = model
    return _SHARED_TTS_CLIENT


def _build_gemini_tts_prompt(clean_text: str, mood: str = "DEFAULT") -> str:
    tone = _MOOD_GEMINI_TONE.get(mood.upper(), _MOOD_GEMINI_TONE["DEFAULT"])
    custom_style = str(getattr(settings, "GEMINI_TTS_STYLE", "")).strip()
    is_arabic = bool(_ARABIC_RE.search(clean_text))

    if is_arabic:
        if custom_style and "egyptian" in custom_style.lower():
            director = f"Say in a {tone} authentic Cairo Egyptian Arabic (Masri) accent, like a real close Egyptian friend speaking naturally"
        else:
            director = f"Say in a {tone} native Cairo Egyptian Arabic (Masri) accent, casual and human, never robotic or formal"
        return f"{director}: {clean_text}"

    return f"Say in a {tone}, natural conversational human voice: {clean_text}"


async def _synthesize_with_gemini(
    clean_text: str,
    voice: str | None = None,
    mood: str = "DEFAULT",
    client: GeminiClient | None = None,
) -> tuple[bytes, bytes]:
    model = str(getattr(settings, "GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")).strip()
    gemini_voice = _resolve_gemini_voice(voice)
    prompt_text = _build_gemini_tts_prompt(clean_text, mood=mood)

    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": gemini_voice,
                    }
                }
            },
        },
    }

    tts_client = client or _get_shared_tts_client(model)
    response_data = await tts_client.generate_content(payload)
    pcm_bytes, source_rate = _extract_gemini_audio_part(response_data)
    target_rate = _target_esp32_rate()
    return await asyncio.to_thread(_pcm_to_wav_and_mp3, pcm_bytes, source_rate, target_rate)


def _convert_mp3_to_esp32_wav(mp3_bytes: bytes) -> bytes:
    if not mp3_bytes:
        raise TTSConversionError("Edge TTS produced an empty audio stream.")
    try:
        target_rate = _target_esp32_rate()
        segment = AudioSegment.from_file(io.BytesIO(mp3_bytes), format="mp3")
        mono = segment.set_frame_rate(target_rate).set_channels(1).set_sample_width(2)
        wav_buffer = io.BytesIO()
        mono.export(wav_buffer, format="wav", parameters=["-acodec", "pcm_s16le"])
        return wav_buffer.getvalue()
    except FileNotFoundError as exc:
        raise TTSConversionError(
            "ffmpeg executable was not found. Install ffmpeg for pydub WAV conversion."
        ) from exc
    except Exception as exc:
        raise TTSConversionError(f"Failed to convert TTS audio to Mono WAV: {exc}") from exc


async def _synthesize_with_edge(
    clean_text: str,
    voice: str | None = None,
    mood: str = "DEFAULT",
) -> tuple[bytes, bytes]:
    selected_voice = (voice or "").strip() or getattr(
        settings, "DEFAULT_TTS_VOICE", "ar-EG-SalmaNeural"
    )
    if selected_voice in GEMINI_PREBUILT_VOICES:
        reverse_map = {
            "Puck": "ar-EG-ShakirNeural",
            "Orus": "ar-EG-ShakirNeural",
            "Charon": "ar-EG-ShakirNeural",
        }
        selected_voice = reverse_map.get(
            selected_voice,
            getattr(settings, "DEFAULT_TTS_VOICE", "ar-EG-SalmaNeural"),
        )

    mood_rate, mood_pitch = _MOOD_EDGE_PROSODY.get(
        (mood or "DEFAULT").upper(),
        _MOOD_EDGE_PROSODY["DEFAULT"],
    )
    cfg_rate = str(getattr(settings, "TTS_RATE", "")).strip()
    cfg_pitch = str(getattr(settings, "TTS_PITCH", "")).strip()
    rate = mood_rate if cfg_rate in ("", "+4%", "+0%", "auto") else cfg_rate
    pitch = mood_pitch if cfg_pitch in ("", "+0Hz", "auto") else cfg_pitch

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
    return wav_bytes, mp3_bytes


def _default_habibi_ref_path() -> Path:
    configured = str(getattr(settings, "HABIBI_REF_AUDIO", "")).strip()
    if configured:
        return Path(configured)
    return Path(settings.MEDIA_ROOT) / "voices" / "laport_ref.mp3"


def _habibi_convert_wav_bytes(raw_audio: bytes) -> tuple[bytes, bytes]:
    target_rate = _target_esp32_rate()
    if len(raw_audio) >= 44 and raw_audio[:4] == b"RIFF" and raw_audio[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_audio), "rb") as wf:
                src_rate = wf.getframerate() or 24000
                channels = wf.getnchannels() or 1
                sampwidth = wf.getsampwidth() or 2
                frames = wf.readframes(wf.getnframes())
            if channels == 1 and sampwidth == 2:
                esp_pcm = (
                    frames
                    if src_rate == target_rate
                    else _resample_pcm16_mono(frames, src_rate, target_rate)
                )
                wav_bytes = _wrap_pcm16_as_wav(esp_pcm, target_rate)
                try:
                    seg = AudioSegment(
                        data=frames,
                        sample_width=2,
                        frame_rate=src_rate,
                        channels=1,
                    )
                    mp3_buf = io.BytesIO()
                    seg.export(mp3_buf, format="mp3", bitrate="64k")
                    return wav_bytes, mp3_buf.getvalue()
                except Exception:
                    return wav_bytes, wav_bytes
        except Exception:
            pass
    try:
        seg = AudioSegment.from_file(io.BytesIO(raw_audio))
        mono = seg.set_frame_rate(target_rate).set_channels(1).set_sample_width(2)
        wav_buf = io.BytesIO()
        mono.export(wav_buf, format="wav", parameters=["-acodec", "pcm_s16le"])
        wav_bytes = wav_buf.getvalue()
        mp3_buf = io.BytesIO()
        mono.export(mp3_buf, format="mp3", bitrate="64k")
        return wav_bytes, mp3_buf.getvalue()
    except Exception as exc:
        raise TTSConversionError(f"Failed to convert Habibi-TTS audio: {exc}") from exc


async def _upload_habibi_ref(
    client: httpx.AsyncClient,
    space_url: str,
    ref_file: Path,
) -> str:
    ref_bytes = await asyncio.to_thread(ref_file.read_bytes)
    mime = "audio/wav" if ref_file.suffix.lower() == ".wav" else "audio/mpeg"
    resp = await client.post(
        f"{space_url}/gradio_api/upload",
        files={"files": (ref_file.name, ref_bytes, mime)},
        timeout=httpx.Timeout(15.0, connect=5.0),
    )
    resp.raise_for_status()
    uploaded = resp.json()
    if not uploaded or not isinstance(uploaded, list):
        raise TTSConversionError(f"Unexpected Habibi-TTS upload response: {uploaded}")
    remote_path = str(uploaded[0])
    _HABIBI_REF_CACHE[f"{space_url}|{ref_file}"] = remote_path
    return remote_path


async def _synthesize_with_habibi(
    clean_text: str,
    voice: str | None = None,
    mood: str = "DEFAULT",
) -> tuple[bytes, bytes]:
    """Synthesize authentic Egyptian Arabic speech via Habibi-TTS (Gradio ZeroGPU Space)."""
    space_url = str(
        getattr(settings, "HABIBI_TTS_URL", "https://numanhamdi-habibi-tts-egy.hf.space")
    ).strip().rstrip("/")
    ref_file = _default_habibi_ref_path()
    if not ref_file.exists():
        raise TTSConversionError(f"Habibi-TTS reference audio not found at {ref_file}")

    ref_text = str(
        getattr(
            settings,
            "HABIBI_REF_TEXT",
            "يا روحي وأنت كمان وحشتني موت، إيه الغيبة دي كلها؟",
        )
    ).strip()
    steps = int(getattr(settings, "HABIBI_TTS_STEPS", 16))
    base_speed = float(getattr(settings, "HABIBI_TTS_SPEED", 1.0))
    mood_up = (mood or "DEFAULT").upper()
    if mood_up == "ANGRY":
        speed = min(1.25, base_speed * 1.06)
    elif mood_up == "TIRED":
        speed = max(0.82, base_speed * 0.90)
    else:
        speed = base_speed

    timeout_s = float(getattr(settings, "HABIBI_TTS_TIMEOUT_SECONDS", 18.0))
    cache_key = f"{space_url}|{ref_file}"

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0)) as client:
        remote_ref = _HABIBI_REF_CACHE.get(cache_key)
        if not remote_ref:
            remote_ref = await _upload_habibi_ref(client, space_url, ref_file)

        for attempt in range(2):
            payload = {
                "data": [
                    {"path": remote_ref, "meta": {"_type": "gradio.FileData"}},
                    ref_text,
                    clean_text,
                    "Egyptian",
                    steps,
                    round(speed, 2),
                    0,
                    150,
                    True,
                ]
            }
            call_resp = await client.post(
                f"{space_url}/gradio_api/call/synthesize",
                json=payload,
                timeout=httpx.Timeout(10.0, connect=5.0),
            )
            call_resp.raise_for_status()
            event_id = call_resp.json().get("event_id")
            if not event_id:
                raise TTSConversionError("Habibi-TTS returned no event_id.")

            audio_url: str | None = None
            err_msg: str | None = None
            async with client.stream(
                "GET",
                f"{space_url}/gradio_api/call/synthesize/{event_id}",
                timeout=httpx.Timeout(timeout_s, connect=5.0),
            ) as stream:
                current_event = ""
                async for line in stream.aiter_lines():
                    if line.startswith("event:"):
                        current_event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        raw_data = line.split(":", 1)[1].strip()
                        if current_event == "complete":
                            try:
                                parsed = httpx.Response(200, content=raw_data).json()
                                if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                                    audio_url = parsed[0].get("url")
                                    if not audio_url and parsed[0].get("path"):
                                        audio_url = f"{space_url}/gradio_api/file={parsed[0]['path']}"
                            except Exception:
                                pass
                            break
                        if current_event == "error":
                            err_msg = raw_data
                            break

            if audio_url:
                dl = await client.get(audio_url, timeout=httpx.Timeout(12.0, connect=5.0))
                dl.raise_for_status()
                return await asyncio.to_thread(_habibi_convert_wav_bytes, dl.content)

            if attempt == 0 and err_msg and ("not found" in err_msg.lower() or "no such file" in err_msg.lower()):
                _HABIBI_REF_CACHE.pop(cache_key, None)
                remote_ref = await _upload_habibi_ref(client, space_url, ref_file)
                continue

            raise TTSConversionError(f"Habibi-TTS failed: {err_msg or 'no audio url returned'}")

    raise TTSConversionError("Habibi-TTS failed after retry.")


async def synthesize_speech(
    text: str,
    voice: str | None = None,
    *,
    mood: str = "DEFAULT",
    gemini_tts_client: GeminiClient | None = None,
) -> TTSAudio:
    """Synthesize natural 24kHz Egyptian speech via Habibi-TTS -> Gemini TTS -> Edge-TTS fallback."""
    global _GEMINI_TTS_COOLDOWN_UNTIL, _HABIBI_COOLDOWN_UNTIL

    clean_text = _prepare_spoken_text(text)
    if not clean_text:
        raise ValueError("Cannot synthesize empty TTS text.")

    engine = str(getattr(settings, "TTS_ENGINE", "auto")).strip().lower() or "auto"
    wav_bytes: bytes
    mp3_bytes: bytes

    if engine == "habibi":
        in_habibi_cd = time.monotonic() < _HABIBI_COOLDOWN_UNTIL
        if not in_habibi_cd:
            try:
                wav_bytes, mp3_bytes = await _synthesize_with_habibi(
                    clean_text, voice=voice, mood=mood
                )
            except Exception as exc:
                _HABIBI_COOLDOWN_UNTIL = time.monotonic() + _HABIBI_COOLDOWN_SECONDS
                logger.warning("Habibi-TTS unavailable (%s); falling back to Gemini/Edge.", exc)
                return await _fallback_after_habibi(clean_text, voice=voice, mood=mood, gemini_tts_client=gemini_tts_client)
        else:
            return await _fallback_after_habibi(clean_text, voice=voice, mood=mood, gemini_tts_client=gemini_tts_client)
    elif engine == "gemini":
        try:
            wav_bytes, mp3_bytes = await _synthesize_with_gemini(
                clean_text, voice=voice, mood=mood, client=gemini_tts_client
            )
        except Exception as exc:
            raise TTSConversionError(f"Gemini TTS synthesis failed: {exc}") from exc
    elif engine == "edge":
        wav_bytes, mp3_bytes = await _synthesize_with_edge(
            clean_text, voice=voice, mood=mood
        )
    else:
        has_keys = bool(str(getattr(settings, "GEMINI_API_KEYS", "")).strip())
        in_cooldown = (
            gemini_tts_client is None and time.monotonic() < _GEMINI_TTS_COOLDOWN_UNTIL
        )
        if (gemini_tts_client is not None or has_keys) and not in_cooldown:
            try:
                wav_bytes, mp3_bytes = await _synthesize_with_gemini(
                    clean_text, voice=voice, mood=mood, client=gemini_tts_client
                )
            except Exception as exc:
                if gemini_tts_client is None:
                    _GEMINI_TTS_COOLDOWN_UNTIL = (
                        time.monotonic() + _GEMINI_TTS_COOLDOWN_SECONDS
                    )
                logger.warning(
                    "Gemini TTS unavailable (%s); falling back to 24kHz Egyptian edge-tts (cooldown=%.0fs).",
                    exc,
                    _GEMINI_TTS_COOLDOWN_SECONDS if gemini_tts_client is None else 0,
                )
                wav_bytes, mp3_bytes = await _synthesize_with_edge(
                    clean_text, voice=voice, mood=mood
                )
        else:
            wav_bytes, mp3_bytes = await _synthesize_with_edge(
                clean_text, voice=voice, mood=mood
            )

    return await _save_tts_audio(wav_bytes, mp3_bytes)


async def _fallback_after_habibi(
    clean_text: str,
    *,
    voice: str | None = None,
    mood: str = "DEFAULT",
    gemini_tts_client: GeminiClient | None = None,
) -> TTSAudio:
    global _GEMINI_TTS_COOLDOWN_UNTIL
    has_keys = bool(str(getattr(settings, "GEMINI_API_KEYS", "")).strip())
    in_gem_cd = gemini_tts_client is None and time.monotonic() < _GEMINI_TTS_COOLDOWN_UNTIL
    if (gemini_tts_client is not None or has_keys) and not in_gem_cd:
        try:
            wav_bytes, mp3_bytes = await _synthesize_with_gemini(
                clean_text, voice=voice, mood=mood, client=gemini_tts_client
            )
            return await _save_tts_audio(wav_bytes, mp3_bytes)
        except Exception as exc:
            if gemini_tts_client is None:
                _GEMINI_TTS_COOLDOWN_UNTIL = time.monotonic() + _GEMINI_TTS_COOLDOWN_SECONDS
            logger.warning("Gemini fallback failed (%s); using edge-tts.", exc)
    wav_bytes, mp3_bytes = await _synthesize_with_edge(clean_text, voice=voice, mood=mood)
    return await _save_tts_audio(wav_bytes, mp3_bytes)


async def _save_tts_audio(wav_bytes: bytes, mp3_bytes: bytes) -> TTSAudio:

    chats_dir = Path(settings.MEDIA_ROOT) / "chats"
    chats_dir.mkdir(parents=True, exist_ok=True)
    ext = "wav" if mp3_bytes[:4] == b"RIFF" else "mp3"
    filename = f"{uuid.uuid4().hex}.{ext}"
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
