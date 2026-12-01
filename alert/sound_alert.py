"""
Intelligent Windows sound alert manager for Driver Drowsiness AI.

No extra pip package is required.
Uses Python's built-in winsound on Windows.
"""

from pathlib import Path
import math
import struct
import sys
import time
import wave

try:
    import winsound
except ImportError:
    winsound = None


class SoundAlert:
    """Non-blocking, cooldown-controlled safety alert sounds."""

    SEVERITY = {
        "NORMAL": 0,
        "WARNING": 1,
        "HIGH RISK": 2,
        "CRITICAL": 3,
    }

    REMINDER_INTERVAL = {
        "WARNING": 12.0,
        "HIGH RISK": 8.0,
        "CRITICAL": 4.0,
    }

    def __init__(self, enabled=True, sound_dir="sounds"):
        self.enabled = bool(
            enabled
            and sys.platform.startswith("win")
            and winsound is not None
        )

        self.muted = False
        self.last_play_time = 0.0
        self.last_state = "NORMAL"
        self.last_event = "SILENT"

        self.sound_dir = Path(sound_dir)
        self.sound_paths = {}

        if self.enabled:
            try:
                self.sound_dir.mkdir(parents=True, exist_ok=True)
                self._prepare_sounds()
            except Exception as exc:
                self.enabled = False
                print(f"WARNING: Sound initialization failed: {exc}")

    # ---------------------------------------------------------
    # WAV GENERATION
    # ---------------------------------------------------------

    def _make_tone_wav(self, filename, tones):
        """
        tones = [(frequency_hz, duration_seconds), ...]
        Generates a small PCM WAV file locally.
        """

        path = self.sound_dir / filename

        if path.exists():
            return path

        sample_rate = 44100
        amplitude = 0.28
        frames = bytearray()

        for frequency, duration in tones:
            count = max(1, int(sample_rate * duration))

            for i in range(count):
                value = int(
                    32767
                    * amplitude
                    * math.sin(
                        2.0
                        * math.pi
                        * frequency
                        * (i / sample_rate)
                    )
                )
                frames.extend(struct.pack("<h", value))

            # Short silence between tones.
            silence_count = int(sample_rate * 0.05)
            frames.extend(b"\x00\x00" * silence_count)

        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(frames)

        return path

    def _prepare_sounds(self):
        self.sound_paths["WARNING"] = self._make_tone_wav(
            "warning.wav",
            [
                (700, 0.18),
                (700, 0.18),
            ],
        )

        self.sound_paths["HIGH RISK"] = self._make_tone_wav(
            "high_risk.wav",
            [
                (900, 0.20),
                (650, 0.20),
                (900, 0.20),
            ],
        )

        self.sound_paths["CRITICAL"] = self._make_tone_wav(
            "critical.wav",
            [
                (1100, 0.18),
                (700, 0.18),
                (1100, 0.18),
                (700, 0.18),
                (1100, 0.18),
            ],
        )

        self.sound_paths["RECOVERED"] = self._make_tone_wav(
            "recovered.wav",
            [
                (500, 0.16),
                (750, 0.22),
            ],
        )

    # ---------------------------------------------------------
    # CONTROL
    # ---------------------------------------------------------

    def toggle_mute(self):
        self.muted = not self.muted
        self.last_event = "MUTED" if self.muted else "SOUND ON"
        return self.muted

    # ---------------------------------------------------------
    # PLAY
    # ---------------------------------------------------------

    def _play(self, sound_name, now):
        if not self.enabled or self.muted:
            return False

        path = self.sound_paths.get(sound_name)

        if path is None or not path.exists():
            return False

        try:
            winsound.PlaySound(
                str(path),
                winsound.SND_FILENAME
                | winsound.SND_ASYNC
                | winsound.SND_NODEFAULT,
            )
            self.last_play_time = now
            self.last_event = sound_name
            return True

        except Exception as exc:
            self.last_event = "SOUND ERROR"
            print(f"WARNING: Sound playback failed: {exc}")
            return False

    # ---------------------------------------------------------
    # INTELLIGENT ALERT HANDLER
    # ---------------------------------------------------------

    def update(
        self,
        alert_state,
        new_alert=False,
        alert_recovered=False,
        now=None,
    ):
        """
        Called once per frame.

        Rules:
        - Recovery gets one recovery tone.
        - New WARNING/HIGH/CRITICAL alert gets an immediate tone.
        - Persistent risky states get periodic reminder tones.
        - NORMAL stays silent.
        """

        if now is None:
            now = time.time()

        current = alert_state or "NORMAL"
        previous = self.last_state

        # Recovery has priority.
        if alert_recovered:
            self._play("RECOVERED", now)
            self.last_state = current
            return self.last_event

        current_level = self.SEVERITY.get(current, 0)
        previous_level = self.SEVERITY.get(previous, 0)

        state_escalated = current_level > previous_level

        # Immediate event sound.
        if (
            current in self.sound_paths
            and (new_alert or state_escalated)
        ):
            self._play(current, now)
            self.last_state = current
            return self.last_event

        # Periodic reminders for sustained risk.
        if current in self.REMINDER_INTERVAL:
            interval = self.REMINDER_INTERVAL[current]

            if (
                now - self.last_play_time
                >= interval
            ):
                self._play(current, now)

        elif current == "NORMAL":
            if previous != "NORMAL" and not alert_recovered:
                self.last_event = "MONITORING"

        self.last_state = current
        return self.last_event
