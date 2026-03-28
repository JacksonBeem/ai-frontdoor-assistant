# frontdoor-ai

`frontdoor-ai` is a hackathon-scoped computer vision doorman that watches a front door feed, classifies porch events with rule logic, and delivers short spoken AI comments. It runs as a local Python app with YOLO tracking + SQLite logging, plus a separate Streamlit dashboard for event history.

## Hardware Requirements

- NVIDIA RTX 3060 Laptop GPU (recommended for `yolo11m.pt`)
- Webcam or porch video file for testing
- Speaker output device for TTS playback

## Setup

```powershell
cd frontdoor-ai
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set API key in your environment before running:

```powershell
$env:OPENROUTER_API_KEY="your_key_here"
```

Edit [`config/settings.yaml`](/c:/VScode/frontdoor-ai/config/settings.yaml) for camera source, zones, thresholds, model, and TTS options.

## Run

Main app (live camera):

```powershell
python app.py --debug
```

Main app with test video:

```powershell
python app.py --debug --video .\sample_porches\delivery_clip.mp4
```

Disable LLM and/or TTS for local testing:

```powershell
python app.py --no-llm --no-tts --debug
```

Dashboard:

```powershell
streamlit run web/dashboard.py
```

## Architecture

```text
CameraStream (OpenCV)
    -> Detector (YOLO11 track/persist)
        -> ZoneManager (porch/door/package containment)
            -> PorchState + Rules (event classification + cooldowns)
                -> Responder (LLM or fallback)
                -> Speaker queue (Piper/Coqui)
                -> SQLite event writer (events.db)
                        -> Streamlit dashboard (read-only event timeline)
```

## Notes

- Use `--debug` for visual overlays (zones + boxes + track IDs).
- Default model is `yolo11m.pt`; switch to `yolo11n.pt` in settings if FPS drops.
- STT exists as a stub in [`audio/stt.py`](/c:/VScode/frontdoor-ai/audio/stt.py) and is intentionally not integrated in MVP.
