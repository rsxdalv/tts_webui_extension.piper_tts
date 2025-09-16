import setuptools
import re
import os

setuptools.setup(
    name="tts_webui_extension.piper_tts",
    packages=setuptools.find_namespace_packages(),
    version="1.2.0",
    author="rsxdalv",
    description="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching.",
    url="https://github.com/rsxdalv/tts_webui_extension.piper_tts",
    project_urls={},
    scripts=[],
    install_requires=[
        "gradio",
        # numpy==1.26.4
        "numpy",
        "piper-phonemize-fix==1.2.1",
        "onnxruntime-gpu==1.21.1", # problem on mac !!!
        "piper-tts @ https://github.com/rsxdalv/piper/releases/download/v1.0.0/piper_tts-1.2.0-py3-none-any.whl",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)

