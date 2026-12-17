"""The OpenAI API voice list of the Piper engine. Needs no model and no piper install.

    python -m unittest tts_webui_extension.piper_tts.test_openai_api_adapter
"""

import os
import tempfile
import unittest
from unittest import mock

from tts_webui_extension.piper_tts import openai_api_adapter as adapter


class VoiceList(unittest.TestCase):
    def test_lists_downloaded_voices_sorted(self):
        with tempfile.TemporaryDirectory() as d:
            for name in (
                "en_US-lessac-medium.onnx",
                "en_US-lessac-medium.onnx.json",
                "de_DE-thorsten-high.onnx",
                "notes.txt",
            ):
                open(os.path.join(d, name), "w").close()
            with mock.patch.object(adapter, "VOICE_MODEL_DIR", d):
                voices = adapter.list_downloaded_voices("piper-tts")
        self.assertEqual(
            voices,
            [
                {"label": "de_DE-thorsten-high", "value": "de_DE-thorsten-high"},
                {"label": "en_US-lessac-medium", "value": "en_US-lessac-medium"},
            ],
        )

    def test_missing_folder_is_an_empty_list(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(adapter, "VOICE_MODEL_DIR", os.path.join(d, "missing")):
                self.assertEqual(adapter.list_downloaded_voices(), [])

    def test_the_harness_gets_this_function(self):
        with mock.patch(
            "tts_webui_extension.openai_tts_api.harness.setup_oai_server"
        ) as setup:
            adapter.register_unsafe_outprocess()
        self.assertIs(setup.call_args.kwargs["get_voices_fn"], adapter.list_downloaded_voices)
        self.assertEqual(setup.call_args.kwargs["model"], "piper-tts")


if __name__ == "__main__":
    unittest.main()
