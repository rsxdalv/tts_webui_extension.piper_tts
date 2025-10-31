#!/usr/bin/env python3

import sys
import os
import time
import subprocess
import requests
import socket

def test_gradio_api():
    """Test the Gradio API by starting the app as a module and calling it via client."""
    gradio_process = None
    try:
        # Start the Gradio app by running python -m main from the extension directory
        extension_dir = os.path.dirname(__file__)
        gradio_process = subprocess.Popen(
            [sys.executable, "-m", "main"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=extension_dir
        )

        # Wait for the server to start (check if port 7770 is listening)
        max_attempts = 10
        for attempt in range(max_attempts):
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(1)
                result = sock.connect_ex(('127.0.0.1', 7770))
                sock.close()
                if result == 0:
                    print("✓ Gradio server started successfully")
                    break
            except:
                pass
            time.sleep(1)
        else:
            raise Exception("Gradio server failed to start within timeout")

        # Now try to connect with Gradio client
        from gradio_client import Client

        client = Client("http://127.0.0.1:7770")


        # Call the piper_tts API
        result = client.predict(
            voice_name="en_US-lessac-medium",
            text="Hello, this is a test of the Gradio API.",
            length_scale=1.0,
            noise_scale=0.667,
            noise_w=0.8,
            sentence_silence=0.2,
            api_name="/piper_tts"
        )

        print("✓ Gradio API call executed successfully")
        print(f"✓ Result type: {type(result)}")

        # The result should be a tuple or dict with audio data
        if isinstance(result, tuple) and len(result) > 0:
            audio_data = result[0]
            print(f"✓ Audio data received: {type(audio_data)}")
        elif isinstance(result, dict):
            print(f"✓ Result keys: {list(result.keys())}")

        return True

    except Exception as e:
        print(f"✗ Gradio API test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        # Stop the gradio process
        if gradio_process:
            try:
                gradio_process.terminate()
                gradio_process.wait(timeout=5)
            except:
                gradio_process.kill()

if __name__ == "__main__":
    success = test_gradio_api()
    sys.exit(0 if success else 1)
