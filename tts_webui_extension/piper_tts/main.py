import gradio as gr


def extension__tts_generation_webui():
    from .openai_api_adapter import register
    register()
    ui_wrapper()
    return {
        "package_name": "extension_piper_tts",
        "name": "Piper TTS",
        "requirements": "git+https://github.com/rsxdalv/extension_piper_tts@main",
        "description": "Piper TTS is a text-to-speech model by rhasspy",
        "extension_type": "interface",
        "extension_class": "text-to-speech",
        "author": "rhasspy",
        "extension_author": "rsxdalv",
        "license": "MIT",
        "website": "https://github.com/rhasspy/piper",
        "extension_website": "https://github.com/rsxdalv/extension_piper_tts",
        "extension_platform_version": "0.0.1",
    }


def ui_wrapper():
    from .gradio_app import ui

    ui()


if __name__ == "__main__":
    if "demo" in locals():
        locals()["demo"].close()
    with gr.Blocks() as demo:
        extension__tts_generation_webui()
    demo.launch(
        server_port=7770,
    )
