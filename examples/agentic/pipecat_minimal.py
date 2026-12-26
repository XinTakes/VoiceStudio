"""Minimal pipecat agent that speaks and listens through local VoiceStudio.

Speech goes through VoiceStudio's ElevenLabs-compatible API, which accepts your
own voices (pipecat's OpenAI speech service accepts only OpenAI's voice names),
and transcription through its OpenAI-compatible API. For remote use, point it
only at a protected tailnet URL. See docs/agentic-voice.md.

Run VoiceStudio first (default http://localhost:3900), then:

    uv pip install "pipecat-ai[openai,elevenlabs,silero]"
    python examples/agentic/pipecat_minimal.py

This is a deliberately tiny skeleton: it wires the VoiceStudio TTS/STT services
into a pipecat pipeline and leaves the transport + LLM for you to choose. It
does not run a phone call or a server — that is the "agentic v1" scope
(VoiceStudio as provider, you bring the runtime).
"""

from __future__ import annotations

import asyncio
import os

OMNIVOICE_URL = os.environ.get("OMNIVOICE_API_URL", "http://localhost:3900").rstrip("/")
# VoiceStudio ignores the key for local use; if you set OMNIVOICE_API_KEY on a
# remote backend, pass that same value here.
OMNIVOICE_API_KEY = os.environ.get("OMNIVOICE_API_KEY", "not-needed-locally")
# A voice-profile id from GET /v1/audio/voices, or "default".
OMNIVOICE_VOICE = os.environ.get("OMNIVOICE_VOICE", "default")


def build_services(session):
    """Return (stt, tts) backed by local VoiceStudio.

    ``session`` is your ``aiohttp.ClientSession``.

    Imported lazily so this file is importable (and lint-clean) without
    pipecat installed — the smoke test in CI checks the wiring shape, not a
    live pipeline.
    """
    from pipecat.services.elevenlabs.tts import ElevenLabsHttpTTSService
    from pipecat.services.openai.stt import OpenAISTTService

    stt = OpenAISTTService(
        base_url=OMNIVOICE_URL + "/v1",
        api_key=OMNIVOICE_API_KEY,
    )
    tts = ElevenLabsHttpTTSService(
        base_url=OMNIVOICE_URL + "/elevenlabs",
        api_key=OMNIVOICE_API_KEY,
        aiohttp_session=session,
        sample_rate=24000,  # OmniVoice's default output rate
        settings=ElevenLabsHttpTTSService.Settings(voice=OMNIVOICE_VOICE),
    )
    return stt, tts


async def main() -> None:
    import aiohttp

    async with aiohttp.ClientSession() as session:
        stt, tts = build_services(session)
        print("VoiceStudio STT + TTS services constructed against", OMNIVOICE_URL)
        print("Wire `stt` and `tts` into your pipecat Pipeline with a transport")
        print("and an LLM service. See docs/agentic-voice.md.")


if __name__ == "__main__":
    asyncio.run(main())
