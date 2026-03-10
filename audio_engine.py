"""
VibeCode Desktop — Audio Engine (V4).

Manages:
  • Backing-track playback  (sounddevice OutputStream)
  • Optional vocal playback  (mixed into the same stream)
  • Microphone capture        (sounddevice InputStream)
  • Live pitch detection      (pure-Python YIN algorithm)
  • Robust device switching   (CoreAudio hard-reset)
  • USB hot-plug detection    (polls device count every 2 s)
  • Native sample-rate detection for USB mics
  • RMS metering + silence threshold
  • Smart mock audio (follows guide with Perlin-style noise)
  • Buffer tuning (ultra-low vs stable latency)
  • Volume persistence via QSettings
"""

import threading
import math
import time as _time
import random

import numpy as np
import soundfile as sf
import sounddevice as sd

from PyQt6.QtCore import QObject, pyqtSignal, QSettings, QTimer

from utils import SAMPLE_RATE, HOP_SIZE, hz_to_midi


# ═══════════════════════════════════════════════════════════════════════
#  Pure-Python YIN Pitch Detector
# ═══════════════════════════════════════════════════════════════════════

class YinPitchDetector:
    """Lightweight YIN fundamental-frequency estimator (numpy only)."""

    def __init__(self, buf_size: int = 1024, sr: int = 44100, threshold: float = 0.15):
        self.buf_size = buf_size
        self.half = buf_size // 2
        self.sr = sr
        self.threshold = threshold
        self._confidence: float = 0.0

    def detect(self, signal: np.ndarray) -> float:
        sig = signal.astype(np.float32)
        n = len(sig)
        half = min(self.half, n // 2)
        if half < 2:
            self._confidence = 0.0
            return 0.0

        d = np.zeros(half, dtype=np.float32)
        for tau in range(1, half):
            diff = sig[:half] - sig[tau:tau + half]
            d[tau] = np.sum(diff * diff)

        cmnd = np.ones(half, dtype=np.float32)
        running_sum = 0.0
        for tau in range(1, half):
            running_sum += d[tau]
            if running_sum == 0:
                cmnd[tau] = 1.0
            else:
                cmnd[tau] = d[tau] * tau / running_sum

        tau_best = -1
        for tau in range(2, half):
            if cmnd[tau] < self.threshold:
                while tau + 1 < half and cmnd[tau + 1] < cmnd[tau]:
                    tau += 1
                tau_best = tau
                break

        if tau_best < 1:
            self._confidence = 0.0
            return 0.0

        if 0 < tau_best < half - 1:
            s0, s1, s2 = cmnd[tau_best - 1], cmnd[tau_best], cmnd[tau_best + 1]
            shift = 0.5 * (s0 - s2) / (s0 - 2.0 * s1 + s2 + 1e-12)
            tau_refined = tau_best + shift
        else:
            tau_refined = float(tau_best)

        self._confidence = 1.0 - cmnd[tau_best]
        return self.sr / tau_refined

    def get_confidence(self) -> float:
        return self._confidence


# ═══════════════════════════════════════════════════════════════════════
#  Smooth Random Walk (Perlin-style noise for mock audio)
# ═══════════════════════════════════════════════════════════════════════

class SmoothNoise:
    """Generates smooth wandering noise ±range_semitones around 0."""

    def __init__(self, range_st: float = 1.5, smoothing: float = 0.92):
        self._value = 0.0
        self._velocity = 0.0
        self._range = range_st
        self._smooth = smoothing

    def next(self) -> float:
        self._velocity = self._smooth * self._velocity + (1 - self._smooth) * random.gauss(0, 0.3)
        self._value += self._velocity
        if abs(self._value) > self._range:
            self._value *= 0.95
            self._velocity *= -0.5
        return self._value


# ═══════════════════════════════════════════════════════════════════════
#  Audio Engine
# ═══════════════════════════════════════════════════════════════════════

class AudioEngine(QObject):
    """Playback, mic capture, pitch detection, device management."""

    # Signals
    pitch_detected = pyqtSignal(float, float)      # (midi, confidence)
    playback_position = pyqtSignal(float)           # seconds
    playback_finished = pyqtSignal()
    mic_rms = pyqtSignal(float)                     # 0.0–1.0 RMS level
    devices_changed = pyqtSignal()                  # USB hot-plug detected
    play_failed = pyqtSignal(str)                   # error description

    def __init__(self, parent=None):
        super().__init__(parent)

        # Track data
        self._backing_data: np.ndarray | None = None
        self._vocal_data: np.ndarray | None = None
        self._sr: int = SAMPLE_RATE

        # Playback state
        self._play_pos: int = 0
        self._playing: bool = False
        self._lock = threading.Lock()

        # Volume (0.0 – 1.0)
        self.backing_volume: float = 0.8
        self.vocal_volume: float = 0.3
        self.mic_gain: float = 1.0

        # Device indices (None = system default)
        self._input_device: int | None = None
        self._output_device: int | None = None
        self._input_native_sr: int = SAMPLE_RATE

        # Streams
        self._out_stream: sd.OutputStream | None = None
        self._in_stream: sd.InputStream | None = None

        # YIN
        self._pitch_tracker: YinPitchDetector | None = None

        # Debug mode + smart mock
        self._debug_mode: bool = False
        self._mock_noise = SmoothNoise(range_st=1.5, smoothing=0.92)
        self._guide_note_callback = None

        # Silence threshold
        self._silence_threshold: float = 0.005

        # Buffer size
        self._mic_buffer_size: int = 1024

        # Monitor stream
        self._monitor_stream: sd.InputStream | None = None

        # Hot-plug polling
        self._device_count: int = 0
        self._hotplug_timer: QTimer | None = None

        # Load saved prefs
        self._load_settings()

        # Start hot-plug polling
        self._start_device_polling()

    # ── Device enumeration ─────────────────────────────────────────

    @staticmethod
    def get_input_devices() -> list[tuple[int, str]]:
        devices = sd.query_devices()
        result = []
        for i, d in enumerate(devices):
            if d["max_input_channels"] > 0:
                result.append((i, d["name"]))
        return result

    @staticmethod
    def get_output_devices() -> list[tuple[int, str]]:
        devices = sd.query_devices()
        result = []
        for i, d in enumerate(devices):
            if d["max_output_channels"] > 0:
                result.append((i, d["name"]))
        return result

    @staticmethod
    def _get_device_native_sr(idx: int | None) -> int:
        if idx is None:
            return SAMPLE_RATE
        try:
            info = sd.query_devices(idx)
            return int(info.get("default_samplerate", SAMPLE_RATE))
        except Exception:
            return SAMPLE_RATE

    # ── USB Hot-Plug Detection ─────────────────────────────────────

    def _start_device_polling(self):
        """Poll for device changes every 2 seconds."""
        try:
            self._device_count = len(sd.query_devices())
        except Exception:
            self._device_count = 0
        self._hotplug_timer = QTimer(self)
        self._hotplug_timer.setInterval(2000)
        self._hotplug_timer.timeout.connect(self._poll_devices)
        self._hotplug_timer.start()

    def _poll_devices(self):
        # CRITICAL: never terminate/reinit while streams are active — it kills playback!
        if self._playing or self._out_stream is not None or self._in_stream is not None or self._monitor_stream is not None:
            return
        try:
            # Re-init PortAudio to discover newly connected USB devices on macOS
            sd._terminate()
            sd._initialize()
            new_count = len(sd.query_devices())
        except Exception:
            return
        if new_count != self._device_count:
            self._device_count = new_count
            print(f"[AudioEngine] Device change detected: {new_count} devices")
            self.devices_changed.emit()

    # ── Device switching (HARD RESET) ──────────────────────────────

    def set_input_device(self, idx: int | None):
        was_playing = self._playing
        self._stop_input()
        self.stop_monitoring()
        self._hard_reset_sd()
        self._input_device = idx
        self._input_native_sr = self._get_device_native_sr(idx)
        if was_playing:
            self._start_input()
        self._save_settings()

    def set_output_device(self, idx: int | None):
        was_playing = self._playing
        pos = self._play_pos
        self._stop_output()
        self._hard_reset_sd()
        self._output_device = idx
        if was_playing:
            self._play_pos = pos
            self._start_output()
        self._save_settings()

    @staticmethod
    def _hard_reset_sd():
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass

    # ── Monitor ────────────────────────────────────────────────────

    def start_monitoring(self):
        self.stop_monitoring()
        native_sr = self._get_device_native_sr(self._input_device)
        try:
            self._monitor_stream = sd.InputStream(
                samplerate=native_sr,
                channels=1,
                blocksize=self._mic_buffer_size,
                device=self._input_device,
                callback=self._monitor_callback,
            )
            self._monitor_stream.start()
        except Exception:
            self._monitor_stream = None

    def stop_monitoring(self):
        if self._monitor_stream is not None:
            try:
                self._monitor_stream.stop()
                self._monitor_stream.close()
            except Exception:
                pass
            self._monitor_stream = None

    def _monitor_callback(self, indata, frames, time_info, status):
        rms = float(np.sqrt(np.mean(indata ** 2)))
        self.mic_rms.emit(min(rms * 5.0, 1.0))

    # ── Debug mode ─────────────────────────────────────────────────

    def set_debug_mode(self, enabled: bool):
        self._debug_mode = enabled
        if enabled:
            self._mock_noise = SmoothNoise(range_st=1.5, smoothing=0.92)

    def set_guide_note_callback(self, fn):
        self._guide_note_callback = fn

    # ── Silence threshold & buffer tuning ──────────────────────────

    @property
    def silence_threshold(self) -> float:
        return self._silence_threshold

    @silence_threshold.setter
    def silence_threshold(self, val: float):
        self._silence_threshold = max(0.0, min(val, 1.0))
        s = QSettings("VibeCode", "Desktop")
        s.setValue("audio/silence_threshold", self._silence_threshold)

    def set_latency_mode(self, ultra_low: bool):
        new_size = 128 if ultra_low else 1024
        if new_size == self._mic_buffer_size:
            return
        self._mic_buffer_size = new_size
        was_playing = self._playing
        if self._in_stream is not None:
            self._stop_input()
            if was_playing:
                self._start_input()
        s = QSettings("VibeCode", "Desktop")
        s.setValue("audio/ultra_low_latency", ultra_low)

    @property
    def is_ultra_low_latency(self) -> bool:
        return self._mic_buffer_size == 128

    # ── Track loading ──────────────────────────────────────────────

    def load_tracks(self, backing_path: str, vocal_path: str | None = None):
        self._backing_data, self._sr = sf.read(backing_path, dtype="float32", always_2d=True)
        if vocal_path:
            self._vocal_data, _ = sf.read(vocal_path, dtype="float32", always_2d=True)
        else:
            self._vocal_data = None
        self._play_pos = 0
        print(f"[AudioEngine] Tracks loaded. Duration={self.duration:.1f}s, SR={self._sr}")

    @property
    def duration(self) -> float:
        if self._backing_data is None:
            return 0.0
        return len(self._backing_data) / self._sr

    @property
    def current_time(self) -> float:
        return self._play_pos / self._sr

    # ── Playback controls ──────────────────────────────────────────

    def play(self):
        if self._backing_data is None:
            msg = "No track loaded"
            print(f"[AudioEngine] play() ABORT — {msg}")
            self.play_failed.emit(msg)
            return

        total = len(self._backing_data)
        with self._lock:
            if self._play_pos >= total:
                self._play_pos = 0

        self._playing = True
        self._start_output()
        self._start_input()

        # Verify streams actually started
        out_active = self._out_stream is not None and self._out_stream.active
        in_active = self._in_stream is not None and self._in_stream.active
        print(f"[AudioEngine] play() — pos={self._play_pos}, duration={self.duration:.1f}s, "
              f"sr={self._sr}, out_stream={out_active}, in_stream={in_active}, "
              f"out_device={self._output_device}, in_device={self._input_device}")

        if not out_active:
            self._playing = False
            msg = "Output stream failed to start — check audio device"
            print(f"[AudioEngine] CRITICAL: {msg}")
            self.play_failed.emit(msg)

    def pause(self):
        self._playing = False
        self._stop_streams()
        print(f"[AudioEngine] pause() — pos={self._play_pos}")

    def restart(self):
        self.pause()
        with self._lock:
            self._play_pos = 0
        print("[AudioEngine] restart()")

    def seek(self, time_s: float):
        with self._lock:
            total = len(self._backing_data) if self._backing_data is not None else 0
            self._play_pos = max(0, min(int(time_s * self._sr), total))
        print(f"[AudioEngine] seek({time_s:.2f}s) → pos={self._play_pos}")

    def stop(self):
        self._playing = False
        self._stop_streams()
        with self._lock:
            self._play_pos = 0

    def is_playing(self) -> bool:
        return self._playing

    # ── Start / Stop helpers ───────────────────────────────────────

    def _start_output(self):
        # Always stop first to prevent stale stream references
        self._stop_output()

        if self._backing_data is None:
            return

        channels = self._backing_data.shape[1]
        device = self._output_device

        # Validate saved device is still available
        if device is not None:
            try:
                info = sd.query_devices(device)
                if info["max_output_channels"] < channels:
                    print(f"[AudioEngine] Saved device {device} has insufficient channels, falling back to default")
                    device = None
            except Exception:
                print(f"[AudioEngine] Saved device {device} is invalid, falling back to default")
                device = None

        # Try opening with selected (or default) device
        try:
            self._out_stream = sd.OutputStream(
                samplerate=self._sr,
                channels=channels,
                blocksize=1024,
                device=device,
                callback=self._output_callback,
                finished_callback=self._on_stream_finished,
            )
            self._out_stream.start()
            print(f"[AudioEngine] Output stream started: device={device}, sr={self._sr}, ch={channels}")
        except Exception as e:
            print(f"[AudioEngine] _start_output FAILED (device={device}): {e}")
            # Fallback: try system default if we weren't already
            if device is not None:
                try:
                    print("[AudioEngine] Retrying with system default output device...")
                    self._out_stream = sd.OutputStream(
                        samplerate=self._sr,
                        channels=channels,
                        blocksize=1024,
                        device=None,
                        callback=self._output_callback,
                        finished_callback=self._on_stream_finished,
                    )
                    self._out_stream.start()
                    print("[AudioEngine] Output stream started on default device")
                except Exception as e2:
                    print(f"[AudioEngine] Default device also failed: {e2}")
                    self._out_stream = None
            else:
                self._out_stream = None

    def _start_input(self):
        # Always stop first
        self._stop_input()

        device = self._input_device
        # Validate saved device
        if device is not None:
            try:
                info = sd.query_devices(device)
                if info["max_input_channels"] < 1:
                    device = None
            except Exception:
                print(f"[AudioEngine] Saved input device {device} invalid, using default")
                device = None

        native_sr = self._get_device_native_sr(device)
        self._input_native_sr = native_sr
        buf = self._mic_buffer_size
        self._pitch_tracker = YinPitchDetector(buf_size=buf, sr=native_sr, threshold=0.15)
        try:
            self._in_stream = sd.InputStream(
                samplerate=native_sr,
                channels=1,
                blocksize=buf,
                device=device,
                callback=self._input_callback,
            )
            self._in_stream.start()
            print(f"[AudioEngine] Input stream started: device={device}, sr={native_sr}")
        except Exception as e:
            print(f"[AudioEngine] _start_input FAILED (device={device}): {e}")
            # Fallback to default
            if device is not None:
                try:
                    native_sr = self._get_device_native_sr(None)
                    self._pitch_tracker = YinPitchDetector(buf_size=buf, sr=native_sr, threshold=0.15)
                    self._in_stream = sd.InputStream(
                        samplerate=native_sr, channels=1, blocksize=buf,
                        device=None, callback=self._input_callback,
                    )
                    self._in_stream.start()
                    print("[AudioEngine] Input stream started on default device")
                except Exception as e2:
                    print(f"[AudioEngine] Default input also failed: {e2}")
                    self._in_stream = None
            else:
                self._in_stream = None

    def _stop_output(self):
        if self._out_stream is not None:
            try:
                self._out_stream.stop()
                self._out_stream.close()
            except Exception:
                pass
            self._out_stream = None

    def _stop_input(self):
        if self._in_stream is not None:
            try:
                self._in_stream.stop()
                self._in_stream.close()
            except Exception:
                pass
            self._in_stream = None

    def _stop_streams(self):
        self._stop_output()
        self._stop_input()

    # ── Callbacks ──────────────────────────────────────────────────

    def _output_callback(self, outdata, frames, time_info, status):
        with self._lock:
            start = self._play_pos
            end = start + frames
            total = len(self._backing_data)

            if start >= total:
                outdata[:] = 0
                self._playing = False
                raise sd.CallbackStop

            chunk_end = min(end, total)
            n = chunk_end - start

            mix = self._backing_data[start:chunk_end] * self.backing_volume

            if self._vocal_data is not None and chunk_end <= len(self._vocal_data):
                mix = mix + self._vocal_data[start:chunk_end] * self.vocal_volume

            outdata[:n] = np.clip(mix, -1.0, 1.0)
            if n < frames:
                outdata[n:] = 0

            self._play_pos = chunk_end

        self.playback_position.emit(chunk_end / self._sr)

    def _input_callback(self, indata, frames, time_info, status):
        if not self._playing:
            return

        rms = float(np.sqrt(np.mean(indata ** 2)))
        self.mic_rms.emit(min(rms * 5.0, 1.0))

        if self._debug_mode:
            t = self.current_time
            if self._guide_note_callback is not None:
                target_midi = self._guide_note_callback(t)
                if not math.isnan(target_midi):
                    noise = self._mock_noise.next()
                    midi = target_midi + noise
                    self.pitch_detected.emit(midi, 0.90)
            return

        if rms < self._silence_threshold:
            return

        if self._pitch_tracker is None:
            return

        samples = indata[:, 0] * self.mic_gain
        freq = self._pitch_tracker.detect(samples)
        confidence = self._pitch_tracker.get_confidence()
        midi = hz_to_midi(freq)
        self.pitch_detected.emit(midi, confidence)

    def _on_stream_finished(self):
        self._playing = False
        self.playback_finished.emit()

    # ── Volume persistence ─────────────────────────────────────────

    def save_volumes(self):
        """Save current mixer levels to QSettings."""
        s = QSettings("VibeCode", "Desktop")
        s.setValue("mixer/backing", self.backing_volume)
        s.setValue("mixer/vocal", self.vocal_volume)
        s.setValue("mixer/mic_gain", self.mic_gain)

    def _load_volumes(self):
        s = QSettings("VibeCode", "Desktop")
        v = s.value("mixer/backing")
        if v is not None:
            try:
                self.backing_volume = float(v)
            except (ValueError, TypeError):
                pass
        v = s.value("mixer/vocal")
        if v is not None:
            try:
                self.vocal_volume = float(v)
            except (ValueError, TypeError):
                pass
        v = s.value("mixer/mic_gain")
        if v is not None:
            try:
                self.mic_gain = float(v)
            except (ValueError, TypeError):
                pass

    # ── Settings persistence ───────────────────────────────────────

    def _save_settings(self):
        s = QSettings("VibeCode", "Desktop")
        if self._input_device is not None:
            s.setValue("audio/input_device", self._input_device)
        else:
            s.remove("audio/input_device")
        if self._output_device is not None:
            s.setValue("audio/output_device", self._output_device)
        else:
            s.remove("audio/output_device")

    def _load_settings(self):
        s = QSettings("VibeCode", "Desktop")
        v = s.value("audio/input_device")
        if v is not None:
            try:
                self._input_device = int(v)
                self._input_native_sr = self._get_device_native_sr(self._input_device)
            except (ValueError, TypeError):
                pass
        v = s.value("audio/output_device")
        if v is not None:
            try:
                self._output_device = int(v)
            except (ValueError, TypeError):
                pass
        v = s.value("audio/silence_threshold")
        if v is not None:
            try:
                self._silence_threshold = float(v)
            except (ValueError, TypeError):
                pass
        v = s.value("audio/ultra_low_latency")
        if v is not None:
            if str(v).lower() in ("true", "1"):
                self._mic_buffer_size = 128
            else:
                self._mic_buffer_size = 1024
        # Load saved volumes
        self._load_volumes()

    def cleanup(self):
        self.save_volumes()
        if self._hotplug_timer is not None:
            self._hotplug_timer.stop()
        self.stop()
        self.stop_monitoring()
