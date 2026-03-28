from __future__ import annotations

import argparse
import json
import logging
import queue
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import yaml

from ai.responder import Responder
from audio.tts import Speaker
from events.rules import Event
from events.state_machine import PorchState
from vision.camera import CameraStream
from vision.detect import Detection, Detector
from vision.track import TrackManager
from vision.zones import ZoneManager


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SETTINGS_PATH = BASE_DIR / "config" / "settings.yaml"
EVENTS_DB_PATH = BASE_DIR / "data" / "events.db"

EVENTS_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    track_id INTEGER,
    duration_seconds REAL,
    package_present BOOLEAN,
    ai_response TEXT,
    details TEXT
);
"""


class SQLiteEventLogger:
    def __init__(self, db_path: Path, logger: logging.Logger) -> None:
        self.logger = logger
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute(EVENTS_TABLE_SCHEMA)
        self._conn.commit()
        self._queue: "queue.Queue[Optional[tuple[Event, str]]]" = queue.Queue(maxsize=200)
        self._thread = threading.Thread(target=self._writer_loop, daemon=True, name="sqlite-event-writer")
        self._thread.start()

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            event, ai_response = item
            try:
                timestamp = datetime.fromtimestamp(event.timestamp, tz=timezone.utc).isoformat()
                details = json.dumps(event.details, default=str)
                track_id = event.details.get("track_id")
                duration_seconds = event.details.get("duration_seconds")
                package_present = event.details.get("package_present")
                self._conn.execute(
                    """
                    INSERT INTO events (
                        timestamp, event_type, track_id, duration_seconds,
                        package_present, ai_response, details
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        timestamp,
                        event.event_type,
                        track_id,
                        duration_seconds,
                        package_present,
                        ai_response,
                        details,
                    ),
                )
                self._conn.commit()
            except Exception as exc:
                self.logger.exception("Failed to write event to SQLite: %s", exc)

    def log_event(self, event: Event, ai_response: str) -> None:
        try:
            self._queue.put_nowait((event, ai_response))
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait((event, ai_response))

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=3)
        self._conn.close()


class SpeechQueue:
    def __init__(self, speaker: Speaker, logger: logging.Logger, max_depth: int = 2) -> None:
        self.speaker = speaker
        self.logger = logger
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=max_depth)
        self._thread = threading.Thread(target=self._run, daemon=True, name="tts-worker")
        self._thread.start()

    def _run(self) -> None:
        while True:
            text = self._queue.get()
            if text is None:
                break
            self.speaker.speak(text)

    def enqueue(self, text: str) -> None:
        if not text:
            return
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            try:
                _ = self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(text)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=3)


def setup_logging(settings: dict[str, Any]) -> logging.Logger:
    logging_config = settings["logging"]
    log_level = getattr(logging, logging_config["level"].upper(), logging.INFO)
    log_file = BASE_DIR / logging_config["file"]
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("frontdoor-ai")
    logger.setLevel(log_level)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="frontdoor-ai doorman runtime")
    parser.add_argument("--debug", action="store_true", help="Show OpenCV debug window with boxes/zones.")
    parser.add_argument("--video", type=str, help="Use a video file path instead of live camera.")
    parser.add_argument("--no-tts", action="store_true", help="Disable text-to-speech output.")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM calls and use fallback responses.")
    parser.add_argument(
        "--settings",
        type=str,
        default=str(DEFAULT_SETTINGS_PATH),
        help="Path to settings.yaml.",
    )
    return parser.parse_args()


def load_settings(settings_path: Path) -> dict[str, Any]:
    with settings_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def draw_detections(frame: Any, detections: list[Detection]) -> None:
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        color = (90, 200, 120) if detection.class_name == "person" else (0, 200, 240)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        track_label = f"#{detection.track_id} " if detection.track_id is not None else ""
        label = f"{track_label}{detection.class_name} {detection.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )


def format_event_log(event: Event) -> str:
    details_str = " | ".join(f"{key}={value}" for key, value in event.details.items())
    return f"[EVENT] {event.event_type} | {details_str}" if details_str else f"[EVENT] {event.event_type}"


def run() -> None:
    args = parse_args()
    settings = load_settings(Path(args.settings))
    logger = setup_logging(settings)

    logger.info("[INIT] Loading settings...")
    if args.video:
        settings["camera"]["source"] = args.video

    camera_cfg = settings["camera"]
    detection_cfg = settings["detection"]
    event_cfg = settings["events"]
    tts_cfg = settings["tts"]
    llm_cfg = settings["llm"]

    resolution = (int(camera_cfg["resolution"][0]), int(camera_cfg["resolution"][1]))
    source = camera_cfg["source"]
    frame_skip = int(camera_cfg["frame_skip"])

    camera = CameraStream(source=source, resolution=resolution, frame_skip=frame_skip, logger=logger)
    logger.info("[INIT] Camera connected (%sx%s)", resolution[0], resolution[1])

    detector = Detector(
        model_name=detection_cfg["model"],
        confidence_threshold=float(detection_cfg["confidence_threshold"]),
        target_classes=list(detection_cfg["target_classes"]),
        device=detection_cfg["device"],
        logger=logger,
    )
    logger.info("[INIT] %s loaded on %s", detection_cfg["model"], detection_cfg["device"])

    zone_manager = ZoneManager.from_config(settings["zones"])
    logger.info("[INIT] Zones configured: %s", ", ".join(zone_manager.zones.keys()))

    responder = Responder(llm_cfg, disabled=args.no_llm, logger=logger)
    logger.info("[INIT] LLM responder ready (%s)", llm_cfg["provider"])

    speaker: Optional[Speaker] = None
    speech_queue: Optional[SpeechQueue] = None
    if not args.no_tts:
        speaker = Speaker(
            engine=tts_cfg["engine"],
            voice=tts_cfg["voice"],
            output_device=tts_cfg["output_device"],
            logger=logger,
        )
        if speaker.available:
            speech_queue = SpeechQueue(speaker=speaker, logger=logger, max_depth=2)
            logger.info("[INIT] TTS engine ready (%s)", tts_cfg["engine"])
        else:
            logger.warning("[INIT] TTS unavailable; continuing without audio.")

    db_logger = SQLiteEventLogger(EVENTS_DB_PATH, logger=logger)
    logger.info("[INIT] Database initialized")

    track_manager = TrackManager(max_absent_frames=int(event_cfg["track_max_absent_frames"]))
    porch_state = PorchState(event_cfg)
    logger.info("[READY] Doorman is watching.")

    last_track_status_log = 0.0

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                logger.info("No frame available. Ending run loop.")
                break

            try:
                detections = detector.detect(frame)
            except Exception as exc:
                logger.exception("Detection failed this frame: %s", exc)
                continue

            now_monotonic = time.monotonic()
            track_manager.update(detections, zone_manager, frame.shape, now_monotonic=now_monotonic)
            event = porch_state.update(detections, zone_manager.zones, frame.shape)

            if now_monotonic - last_track_status_log >= 1.0:
                for summary in track_manager.zone_summaries(now_monotonic=now_monotonic):
                    logger.info(summary)
                last_track_status_log = now_monotonic

            if event is not None:
                logger.info(format_event_log(event))
                if args.no_llm:
                    ai_response = Responder.fallback_for_event(event.event_type)
                else:
                    ai_response = responder.generate_response_sync(event)
                logger.info("[VOICE] %s", ai_response)
                db_logger.log_event(event, ai_response)
                if speech_queue is not None:
                    speech_queue.enqueue(ai_response)

            if args.debug:
                debug_frame = frame.copy()
                zone_manager.draw_zones(debug_frame)
                draw_detections(debug_frame, detections)
                cv2.imshow("frontdoor-ai", debug_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        logger.info("Ctrl+C received. Shutting down.")
    finally:
        if args.debug:
            cv2.destroyAllWindows()
        camera.close()
        db_logger.close()
        if speech_queue is not None:
            speech_queue.close()
        logger.info("Shutdown complete.")


if __name__ == "__main__":
    run()
