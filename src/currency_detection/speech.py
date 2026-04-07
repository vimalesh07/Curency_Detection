"""Simple speech output with a safe no-audio fallback."""

from __future__ import annotations

import platform
import queue
import subprocess
import threading
from typing import Optional


try:
    import pyttsx3
except Exception:  # pragma: no cover - optional dependency behavior
    pyttsx3 = None


class SpeechEngine:
    """Background speech queue so detections do not block camera inference."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self._queue: "queue.Queue[tuple[str, bool]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._use_windows_tts = enabled and platform.system() == "Windows"
        self._default_rate = 175
        self._loud_rate = 185
        self._default_volume = 0.95
        self._loud_volume = 1.0

        if self._use_windows_tts:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
        elif self.enabled and pyttsx3 is not None:
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self._default_rate)
            self._engine.setProperty("volume", self._default_volume)
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
        else:
            self.enabled = False

    def say(self, text: str, louder: bool = False) -> None:
        if self.enabled:
            self._discard_pending()
            self._queue.put((text, louder))
        else:
            print(f"[speech disabled] {text}")

    def _discard_pending(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    def _worker(self) -> None:
        while True:
            text, louder = self._queue.get()
            if self._use_windows_tts:
                self._speak_windows(text, louder)
            else:
                self._engine.setProperty("rate", self._loud_rate if louder else self._default_rate)
                self._engine.setProperty("volume", self._loud_volume if louder else self._default_volume)
                self._engine.say(text)
                self._engine.runAndWait()
            self._queue.task_done()

    def _speak_windows(self, text: str, louder: bool) -> None:
        rate = 2 if louder else 1
        volume = 100 if louder else 90
        escaped = text.replace("'", "''")
        command = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Volume = {volume}; "
            f"$s.Rate = {rate}; "
            f"$s.Speak('{escaped}')"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            check=False,
            capture_output=True,
            text=True,
        )
