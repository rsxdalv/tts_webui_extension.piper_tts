import os
from pathlib import Path
from datetime import datetime
import wave
import gradio as gr
import numpy as np

from tts_webui.decorators import *
from tts_webui.extensions_loader.decorator_extensions import (
    decorator_extension_inner,
    decorator_extension_outer,
)
from tts_webui.utils.list_dir_models import unload_model_button
from tts_webui.utils.manage_model_state import manage_model_state
from tts_webui.utils.randomize_seed import randomize_seed_ui

VOICE_MODEL_DIR = "data/models/piper"


def get_downloadable_voice_list():
    from piper.download import get_voices

    os.makedirs(VOICE_MODEL_DIR, exist_ok=True)
    voices_info = get_voices(VOICE_MODEL_DIR, update_voices=True)
    return list(voices_info.keys())


def get_installed_voices():
    try:
        # only .onnx and remove *.onnx
        return [x[:-5] for x in os.listdir(VOICE_MODEL_DIR) if x.endswith(".onnx")]
    except FileNotFoundError as e:
        print(e)
        return [""]


def download_voice(voice_name):
    from piper.download import (
        get_voices,
        ensure_voice_exists,
        find_voice,
    )

    os.makedirs(VOICE_MODEL_DIR, exist_ok=True)
    voice_model = os.path.join(VOICE_MODEL_DIR, f"{voice_name}.onnx")
    config_path = os.path.join(VOICE_MODEL_DIR, f"{voice_name}.onnx.json")

    if not os.path.exists(voice_model) or not os.path.exists(config_path):
        # Download voice if files don't exist
        voices_info = get_voices(VOICE_MODEL_DIR, update_voices=True)
        ensure_voice_exists(voice_name, [VOICE_MODEL_DIR], VOICE_MODEL_DIR, voices_info)
        voice_model, config_path = find_voice(voice_name, [VOICE_MODEL_DIR])

    return voice_model, config_path


@manage_model_state("piper")
def setup_voice_model(voice_name):
    from piper import PiperVoice

    os.makedirs(VOICE_MODEL_DIR, exist_ok=True)
    voice_model = os.path.join(VOICE_MODEL_DIR, f"{voice_name}.onnx")
    config_path = os.path.join(VOICE_MODEL_DIR, f"{voice_name}.onnx.json")
    use_cuda = False  # Set to True if using GPU
    return PiperVoice.load(voice_model, config_path=config_path, use_cuda=use_cuda)


def setup_output_directory():
    OUTPUT_DIR = "data/output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return Path(OUTPUT_DIR)


def synthesize_and_save(voice, text, output_dir, synthesize_args):
    wav_path = output_dir / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.wav"
    with wave.open(str(wav_path), "wb") as wav_file:
        voice.synthesize(text, wav_file, **synthesize_args)
    return str(wav_path)


def synthesize_numpy(voice, text, synthesize_args):
    audio_data = bytearray()
    for audio_bytes in voice.synthesize_stream_raw(text, **synthesize_args):
        audio_data.extend(audio_bytes)
    audio = np.frombuffer(audio_data, dtype=np.int16)
    return (voice.config.sample_rate, audio)


@decorator_extension_outer
@decorator_apply_torch_seed
@decorator_save_metadata
@decorator_save_wav
@decorator_add_model_type("piper")
@decorator_add_base_filename
@decorator_add_date
@decorator_log_generation
@decorator_extension_inner
@log_function_time
def piper_tts_decorated(
    voice_name, text, length_scale, noise_scale, noise_w, sentence_silence, **kwargs
):
    return {
        "audio_out": piper_tts(
            voice_name, text, length_scale, noise_scale, noise_w, sentence_silence
        )
    }


def piper_tts(voice_name, text, length_scale, noise_scale, noise_w, sentence_silence):
    voice = setup_voice_model(voice_name)
    synthesize_args = {
        "speaker_id": None,
        "length_scale": length_scale,
        "noise_scale": noise_scale,
        "noise_w": noise_w,
        "sentence_silence": sentence_silence,
    }
    output_dir = setup_output_directory()
    return synthesize_numpy(voice, text, synthesize_args)


def ui():
    gr.Markdown("# Piper TTS")
    with gr.Tabs():
        with gr.Tab("Text-to-Speech"), gr.Row():
            with gr.Column():
                voice_name = gr.Dropdown(get_installed_voices(), label="Voice")
                gr.Button("Refresh").click(
                    fn=lambda: gr.Dropdown(choices=get_installed_voices()),
                    outputs=[voice_name],
                )
                text = gr.Textbox(label="Text to synthesize")
                length_scale = gr.Slider(0.1, 2.0, 1.0, label="Length Scale")
                noise_scale = gr.Slider(0.1, 1.0, 0.667, label="Noise Scale")
                noise_w = gr.Slider(0.1, 1.0, 0.8, label="Noise Weight")
                sentence_silence = gr.Slider(0.0, 2.0, 0.5, label="Sentence Silence")
            with gr.Column():
                output_audio = gr.Audio(label="Synthesized Audio")
                generate_button = gr.Button("Generate", variant="primary")
                seed_input, seed_randomize = randomize_seed_ui()
                unload_model_button("piper")

                generate_button.click(
                    **seed_randomize,
                ).then(
                    **dictionarize(
                        piper_tts_decorated,
                        {
                            voice_name: "voice_name",
                            text: "text",
                            length_scale: "length_scale",
                            noise_scale: "noise_scale",
                            noise_w: "noise_w",
                            sentence_silence: "sentence_silence",
                            seed_input: "seed",
                        },
                        {
                            "audio_out": output_audio,
                            "metadata": gr.JSON(visible=False),
                            "folder_root": gr.Textbox(visible=False),
                        },
                    ),
                    api_name="piper_tts",
                )

        with gr.Tab("Download Voices"):
            gr.Markdown("# Download Piper Voices")
            download_voice_name = gr.Dropdown(
                get_downloadable_voice_list(),
                label="Voice to Download",
            )
            download_button = gr.Button("Download Voice")
            download_status = gr.Textbox(label="Download Status")

            download_button.click(
                fn=download_voice,
                inputs=[download_voice_name],
                outputs=[download_status],
            )

        with gr.Tab("Acknowledgements"):
            gr.Markdown(
                """
"""
            )


if __name__ == "__main__":
    if "demo" in locals():
        locals()["demo"].close()
    with gr.Blocks() as demo:
        ui()
    demo.launch()
