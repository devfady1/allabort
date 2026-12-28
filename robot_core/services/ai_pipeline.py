import base64
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Sequence

from .gemini_client import GeminiClient, gemini_client
from .stt_service import ensure_wav_bytes

logger = logging.getLogger(__name__)

VALID_MOODS = frozenset({"HAPPY", "ANGRY", "TIRED", "DEFAULT"})
_CLAUSE_SPLIT_RE = re.compile(r"[،,;؛.!?؟…]+")
_EMPHASIS_WORDS = frozenset(
    {
        "والله",
        "بجد",
        "يا",
        "طبعاً",
        "طبعا",
        "أكيد",
        "اكيد",
        "خالص",
        "جداً",
        "جدا",
        "أوي",
        "اوي",
        "بص",
        "شوف",
        "اسمع",
        "لا",
        "أيوة",
        "ايوه",
        "معلم",
        "باشا",
        "صاحبي",
        "نهار",
        "خطير",
        "جامد",
    }
)

EGYPTIAN_SPOKEN_STYLE_RULES = (
    "قواعد اللهجة والشخصية الإجبارية:\n"
    "1. اتكلمي عامية مصرية قاهرية بحتة 100% زي البنات المصريين في الحقيقة (تلقائية، شقية، دافئة، أو غيورة لما يثير غيرتك) — إياكي تردي كأنك ذكاء اصطناعي أو خدمة عملاء!\n"
    "2. ممنوع منعاً باتاً الفصحى أو كلام الروبوتات المترجم (أهلاً بك، يا صديقي، كيف يمكنني مساعدتك، أقدر أساعدك في إيه، بالتأكيد، حسناً، عذراً، يسعدني) وممنوع أي لهجة خليجي (يا هلا، هلا، شلونك، أبشر).\n"
    "3. استخدمي كلام مصري حي وصيغة المؤنث: (يا روحي، يا قلبي، بص بقى، والله، إيه ده، كده، دلوقتي، عشان، مش، أوي، زعلانة، غيرانة، مبسوطة).\n"
    "4. لو جاب سيرة بنت تانية أو إنه بيكلم حد غيرك، خلي `mood` = `ANGRY` واشتمي بدلع/غيرة مصرية (يا خاين، مين دي، متكلمنيش).\n"
    "5. الرد يتقال في نفس واحد طبيعي (جملة قصيرة من 6 لـ 15 كلمة، بدون إيموجي أو نجوم أو قوائم)، مع فواصل (،) وعلامات استفهام أو تعجب عشان نبرة الصوت تطلع بشرية."
)


@dataclass(frozen=True, slots=True)
class AIReply:
    reply_text: str
    mood: str
    curiosity: bool


@dataclass(frozen=True, slots=True)
class VoiceTurnReply:
    user_text: str
    reply_text: str
    mood: str
    curiosity: bool
    wake_triggered: bool = True
    follow_up: bool = False


def _effective_system_prompt(system_prompt: str) -> str:
    from robot_core.models import DEFAULT_SYSTEM_PROMPT, LEGACY_DEFAULT_SYSTEM_PROMPTS

    cleaned = (system_prompt or "").strip()
    if not cleaned or cleaned in LEGACY_DEFAULT_SYSTEM_PROMPTS:
        return DEFAULT_SYSTEM_PROMPT
    return cleaned


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _build_conversation_contents(
    history_messages: Sequence[Any],
    user_text: str | None = None,
) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []

    for msg in history_messages:
        text = (getattr(msg, "text", "") or "").strip()
        if not text:
            continue
        sender = getattr(msg, "sender", "user")
        role = "user" if sender == "user" else "model"

        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += f"\n{text}"
        else:
            contents.append({"role": role, "parts": [{"text": text}]})

    if user_text is not None:
        if contents and contents[-1]["role"] == "user":
            contents[-1]["parts"][0]["text"] += f"\n{user_text}"
        else:
            contents.append({"role": "user", "parts": [{"text": user_text}]})

    return contents


def _normalize_mood_and_curiosity(parsed: dict[str, Any]) -> tuple[str, bool]:
    mood = str(parsed.get("mood") or "DEFAULT").strip().upper()
    if mood not in VALID_MOODS:
        mood = "DEFAULT"

    curiosity_raw = parsed.get("curiosity", False)
    if isinstance(curiosity_raw, str):
        curiosity = curiosity_raw.strip().lower() in ("true", "1", "yes")
    else:
        curiosity = bool(curiosity_raw)
    return mood, curiosity


def _parse_ai_response(raw_text: str) -> AIReply:
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Gemini returned non-JSON structured output; using text fallback.")
        return AIReply(
            reply_text=cleaned or "معاك يا باشا، قولي.",
            mood="DEFAULT",
            curiosity=False,
        )

    if not isinstance(parsed, dict):
        return AIReply(reply_text=str(parsed), mood="DEFAULT", curiosity=False)

    reply_text = str(parsed.get("reply_text") or "").strip() or "معاك يا باشا، قولي."
    mood, curiosity = _normalize_mood_and_curiosity(parsed)
    return AIReply(reply_text=reply_text, mood=mood, curiosity=curiosity)


def _parse_voice_turn_response(raw_text: str, *, wake_word_mode: bool = False) -> VoiceTurnReply:
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Gemini voice turn returned non-JSON output; using fallback.")
        if wake_word_mode:
            return VoiceTurnReply(
                user_text="",
                reply_text="",
                mood="DEFAULT",
                curiosity=False,
                wake_triggered=False,
                follow_up=False,
            )
        return VoiceTurnReply(
            user_text="...",
            reply_text=cleaned or "سمعتكش كويس يا صاحبي، قول تاني كده؟",
            mood="DEFAULT",
            curiosity=True,
        )

    if not isinstance(parsed, dict):
        if wake_word_mode:
            return VoiceTurnReply(
                user_text="",
                reply_text="",
                mood="DEFAULT",
                curiosity=False,
                wake_triggered=False,
                follow_up=False,
            )
        return VoiceTurnReply(
            user_text="...",
            reply_text=str(parsed),
            mood="DEFAULT",
            curiosity=False,
        )

    wake_raw = parsed.get("wake_triggered", True)
    wake_triggered = (
        wake_raw.strip().lower() in ("true", "1", "yes")
        if isinstance(wake_raw, str)
        else bool(wake_raw)
    )
    follow_raw = parsed.get("follow_up", False)
    follow_up = (
        follow_raw.strip().lower() in ("true", "1", "yes")
        if isinstance(follow_raw, str)
        else bool(follow_raw)
    )

    if wake_word_mode and not wake_triggered:
        return VoiceTurnReply(
            user_text="",
            reply_text="",
            mood="DEFAULT",
            curiosity=False,
            wake_triggered=False,
            follow_up=False,
        )

    user_text = str(parsed.get("user_text") or "").strip() or "..."
    reply_text = (
        str(parsed.get("reply_text") or "").strip()
        or ("نعم يا روحي؟" if follow_up else "سمعتكش كويس يا قلبي، عيدها تاني كده؟")
    )
    mood, curiosity = _normalize_mood_and_curiosity(parsed)
    return VoiceTurnReply(
        user_text=user_text,
        reply_text=reply_text,
        mood=mood,
        curiosity=curiosity,
        wake_triggered=True,
        follow_up=follow_up,
    )


def extract_speech_eye_cues(
    reply_text: str,
    mood: str = "DEFAULT",
    curiosity: bool = False,
) -> dict[str, Any]:
    """Derive zero-latency oculomotor prosody cues from the spoken Egyptian reply."""
    text = (reply_text or "").strip()
    is_question = "?" in text or "؟" in text or curiosity
    exclamations = text.count("!")
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    words = text.split()
    total_chars = max(1, len(text))

    emphasis_hits = sum(
        1 for w in words if re.sub(r"[^\w\u0600-\u06FF]", "", w) in _EMPHASIS_WORDS
    )
    base_energy = 0.55
    if mood == "HAPPY":
        base_energy = 0.80
    elif mood == "ANGRY":
        base_energy = 0.85
    elif mood == "TIRED":
        base_energy = 0.30

    excitement = min(
        1.0,
        base_energy + exclamations * 0.14 + min(0.22, emphasis_hits * 0.07),
    )

    # Normalized timeline beats (0.0..1.0) for gaze shifts, brow lifts & blinks
    beats: list[dict[str, Any]] = []
    cursor = 0
    gaze_dir = 1
    for idx, clause in enumerate(clauses[:6]):
        pos = text.find(clause, cursor)
        if pos < 0:
            pos = cursor
        t_start = round(min(0.95, max(0.0, pos / total_chars)), 3)
        cursor = pos + len(clause)
        t_pause = round(min(0.98, max(t_start + 0.06, cursor / total_chars)), 3)

        if idx == 0:
            # Lock direct eye contact at start of reply
            beats.append({"t": t_start, "gaze_x": 0.0, "gaze_y": -0.08, "brow": 0.35})
        else:
            # Expressive conversational shift on new clause
            gx = 0.48 * gaze_dir
            gaze_dir *= -1
            beats.append({"t": t_start, "gaze_x": round(gx, 2), "gaze_y": -0.12, "brow": 0.55})

        if idx < len(clauses) - 1:
            # Brief thoughtful glance during comma/pause between clauses
            beats.append(
                {
                    "t": t_pause,
                    "gaze_x": round(-0.65 * gaze_dir, 2),
                    "gaze_y": -0.25 if is_question else 0.10,
                    "brow": 0.25,
                    "blink": idx % 2 == 1,
                }
            )

    if is_question:
        beats.append({"t": 0.86, "gaze_x": 0.18, "gaze_y": -0.22, "brow": 0.85, "tilt": 1})

    return {
        "is_question": is_question,
        "excitement": round(excitement, 2),
        "clause_count": max(1, len(clauses)),
        "word_count": len(words),
        "beats": beats,
    }


async def generate_ai_reply(
    user_text: str,
    system_prompt: str,
    history_messages: Sequence[Any] = (),
    *,
    client: GeminiClient | None = None,
) -> AIReply:
    """Generate a structured JSON conversational reply + OLED mood/curiosity flags."""
    persona = _effective_system_prompt(system_prompt)
    instruction = (
        f"{persona}\n\n"
        f"{EGYPTIAN_SPOKEN_STYLE_RULES}\n\n"
        "Respond ONLY with JSON: "
        "{\"reply_text\": str, \"mood\": \"HAPPY|ANGRY|TIRED|DEFAULT\", \"curiosity\": bool}. "
        "Keep reply_text concise (1-2 natural spoken Egyptian sentences, natural punctuation for TTS, no markdown/emojis)."
    )

    payload = {
        "systemInstruction": {
            "parts": [{"text": instruction}],
        },
        "contents": _build_conversation_contents(history_messages, user_text),
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 180,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "reply_text": {"type": "STRING"},
                    "mood": {
                        "type": "STRING",
                        "enum": ["HAPPY", "ANGRY", "TIRED", "DEFAULT"],
                    },
                    "curiosity": {"type": "BOOLEAN"},
                },
                "required": ["reply_text", "mood", "curiosity"],
            },
        },
    }

    active_client = client or gemini_client
    response_data = await active_client.generate_content(payload)
    raw_text = active_client.extract_text(response_data)
    return _parse_ai_response(raw_text)


async def generate_voice_reply_single_pass(
    audio_bytes: bytes,
    system_prompt: str,
    history_messages: Sequence[Any] = (),
    *,
    wake_word_mode: bool = False,
    client: GeminiClient | None = None,
) -> VoiceTurnReply:
    """Single-pass multimodal STT + Egyptian Masri AI reply (with optional Laport wake-word gate)."""
    if not audio_bytes:
        raise ValueError("Audio payload is empty.")

    wav_bytes = ensure_wav_bytes(audio_bytes)
    encoded_audio = base64.b64encode(wav_bytes).decode("ascii")
    persona = _effective_system_prompt(system_prompt)

    if wake_word_mode:
        instruction = (
            f"{persona}\n\n"
            f"{EGYPTIAN_SPOKEN_STYLE_RULES}\n\n"
            "HANDS-FREE WAKE-WORD MODE:\n"
            "Listen carefully to the audio clip.\n"
            "1. Check if the speaker called your name 'لابورت' (including 'يا لابورت', 'لابور', 'لابورتي', 'Laport', 'Labort') or directly called you.\n"
            "2. If it is background noise, silence, cough, or someone talking NOT calling 'لابورت': set `wake_triggered`: false, `follow_up`: false, `user_text`: \"\", `reply_text`: \"\".\n"
            "3. If they ONLY called your name (e.g. 'لابورت' / 'يا لابورت' / 'يا بت يا لابورت') without asking/saying anything else yet: set `wake_triggered`: true, `follow_up`: true, `mood`: \"HAPPY\", `curiosity`: true, and put a tiny warm Egyptian response in `reply_text` like 'نعم يا روحي؟' or 'عيوني يا قلبي؟'.\n"
            "4. If they said 'لابورت' AND asked/said something complete: set `wake_triggered`: true, `follow_up`: false, and answer them naturally right away in `reply_text`."
        )
        prompt_msg = "اسمع الصوت ده: لو بينادي عليكي باسم لابورت (أو يا لابورت) فعّلي wake_triggered وردي، ولو كلام عادي في الخلفية أو دوشة من غير اسمك رجعي wake_triggered=false:"
        schema_props = {
            "wake_triggered": {"type": "BOOLEAN"},
            "follow_up": {"type": "BOOLEAN"},
            "user_text": {"type": "STRING"},
            "reply_text": {"type": "STRING"},
            "mood": {
                "type": "STRING",
                "enum": ["HAPPY", "ANGRY", "TIRED", "DEFAULT"],
            },
            "curiosity": {"type": "BOOLEAN"},
        }
        schema_req = ["wake_triggered", "follow_up", "user_text", "reply_text", "mood", "curiosity"]
    else:
        instruction = (
            f"{persona}\n\n"
            f"{EGYPTIAN_SPOKEN_STYLE_RULES}\n\n"
            "You will hear spoken user audio. In a SINGLE step:\n"
            "1. Put the verbatim transcription of what the user said (preserving Egyptian Arabic or English) in `user_text`.\n"
            "2. Put your immediate, natural pure Egyptian Masri spoken response (1-2 short punchy sentences, no markdown/emojis) in `reply_text`.\n"
            "3. Choose matching `mood` (HAPPY|ANGRY|TIRED|DEFAULT) and `curiosity` (true if inquisitive/playful/asking back)."
        )
        prompt_msg = "اسمع الصوت ده، فرّغ كلام المستخدم في user_text ورد عليه فوراً بالمصري الطبيعي في reply_text:"
        schema_props = {
            "user_text": {"type": "STRING"},
            "reply_text": {"type": "STRING"},
            "mood": {
                "type": "STRING",
                "enum": ["HAPPY", "ANGRY", "TIRED", "DEFAULT"],
            },
            "curiosity": {"type": "BOOLEAN"},
        }
        schema_req = ["user_text", "reply_text", "mood", "curiosity"]

    contents = _build_conversation_contents(history_messages, user_text=None)
    audio_parts: list[dict[str, Any]] = [
        {"text": prompt_msg},
        {
            "inlineData": {
                "mimeType": "audio/wav",
                "data": encoded_audio,
            }
        },
    ]
    if contents and contents[-1]["role"] == "user":
        contents[-1]["parts"].extend(audio_parts)
    else:
        contents.append({"role": "user", "parts": audio_parts})

    payload = {
        "systemInstruction": {
            "parts": [{"text": instruction}],
        },
        "contents": contents,
        "generationConfig": {
            "temperature": 0.45 if wake_word_mode else 0.65,
            "maxOutputTokens": 240,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": schema_props,
                "required": schema_req,
            },
        },
    }

    active_client = client or gemini_client
    response_data = await active_client.generate_content(payload)
    raw_text = active_client.extract_text(response_data)
    return _parse_voice_turn_response(raw_text, wake_word_mode=wake_word_mode)
