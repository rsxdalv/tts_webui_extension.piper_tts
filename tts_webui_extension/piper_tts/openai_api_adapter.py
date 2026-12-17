import os

VOICE_MODEL_DIR = "data/models/piper"


def list_downloaded_voices(model: str | None = None) -> list[dict]:
    """The voices of the OpenAI API's voice list: the <name>.onnx files in data/models/piper.

    The voice is the name without ".onnx" (en_US-lessac-medium), as the Piper tab lists it.
    """
    try:
        names = sorted(
            f[: -len(".onnx")] for f in os.listdir(VOICE_MODEL_DIR) if f.endswith(".onnx")
        )
    except OSError:
        return []
    return [{"label": name, "value": name} for name in names]


def _make_tts_fn():
    def tts_fn(
        model: str, text: str, voice: str | None, speed: float | None, params: dict
    ) -> dict:
        from tts_webui_extension.piper_tts.api import tts

        length_scale = (1.0 / speed) if speed else params.get("length_scale", 1.0)
        return tts(
            text=text,
            voice_name=voice,
            length_scale=length_scale,
            noise_scale=params.get("noise_scale", 0.667),
            noise_w=params.get("noise_w", 0.8),
            sentence_silence=params.get("sentence_silence", 0.2),
        )

    return tts_fn


def register():
    try:
        if os.environ.get("OPENAI_PROXY_HOST"):
            register_unsafe_outprocess()
        else:
            register_unsafe_inprocess()
    except Exception as e:
        print(f"Error registering Piper TTS API adapter: {e}")
        print("Piper TTS will not be available on the OpenAI API.")


def register_unsafe_inprocess():
    from tts_webui_extension.openai_tts_api.services.tts_adapter_registry import (
        register_tts_adapter,
    )

    register_tts_adapter("piper-tts", _make_tts_fn())


def register_unsafe_outprocess():
    from tts_webui_extension.openai_tts_api.harness import setup_oai_server

    setup_oai_server(
        tts_fn=_make_tts_fn(),
        get_voices_fn=list_downloaded_voices,
        model="piper-tts",
    )