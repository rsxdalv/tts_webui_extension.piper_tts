#!/usr/bin/env python3

import sys
import os

# Add the parent directory to sys.path to import the api module
sys.path.insert(0, os.path.dirname(__file__))

from api import tts

def test_tts_basic():
    """Test the tts function with basic parameters to ensure it runs without crashing."""
    try:
        # Use available voice model
        voice_name = "en_US-lessac-medium"
        text = "Hello, this is a test of the text to speech system."
        length_scale = 1.0
        noise_scale = 0.667
        noise_w = 0.8
        sentence_silence = 0.2

        result = tts(voice_name, text, length_scale, noise_scale, noise_w, sentence_silence)

        # Check that result has the expected structure
        assert "audio_out" in result
        sample_rate, audio = result["audio_out"]
        assert isinstance(sample_rate, int)
        assert hasattr(audio, '__len__')  # numpy array or similar

        print("✓ TTS function executed successfully")
        print(f"✓ Generated audio with sample rate: {sample_rate} Hz")
        print(f"✓ Audio length: {len(audio)} samples")

        return True

    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        return False

if __name__ == "__main__":
    success = test_tts_basic()
    sys.exit(0 if success else 1)
