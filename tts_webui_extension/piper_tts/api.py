import os
from pathlib import Path
import numpy as np

from tts_webui.utils.manage_model_state import manage_model_state

@manage_model_state("piper")
def setup_voice_model(voice_name):
    from piper import PiperVoice

    VOICE_MODEL_DIR = "data/models/piper"
    os.makedirs(VOICE_MODEL_DIR, exist_ok=True)
    voice_model = os.path.join(VOICE_MODEL_DIR, f"{voice_name}.onnx")
    config_path = os.path.join(VOICE_MODEL_DIR, f"{voice_name}.onnx.json")
    use_cuda = False  # Set to True if using GPU
    return PiperVoice.load(voice_model, config_path=config_path, use_cuda=use_cuda)


def synthesize_numpy(voice, text, synthesize_args):
    audio_data = bytearray()
    for audio_bytes in voice.synthesize_stream_raw(text, **synthesize_args):
        audio_data.extend(audio_bytes)
    audio = np.frombuffer(audio_data, dtype=np.int16)
    return (voice.config.sample_rate, audio)


def tts(voice_name, text, length_scale, noise_scale, noise_w, sentence_silence):
    voice = setup_voice_model(voice_name)
    synthesize_args = {
        "speaker_id": None,
        "length_scale": length_scale,
        "noise_scale": noise_scale,
        "noise_w": noise_w,
        "sentence_silence": sentence_silence,
    }
    return {"audio_out": synthesize_numpy(voice, text, synthesize_args)}
