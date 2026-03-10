"""
VibeCode Desktop — Audio Processor (V5).

Handles computationally expensive AI audio tasks in separate low-priority threads:
  1. Stem Separation (Demucs via CLI)
  2. Pitch Extraction (TorchCrepe via Python API)

V5 Upgrades:
  • QRunnable and QThreadPool architecture for background queuing
  • Fast duration estimation via soundfile.info
  • subprocess.Popen runs Demucs with os.nice() to preserve Live Audio performance
"""

import os
import subprocess
import traceback
import math

import numpy as np
import soundfile as sf
import torchcrepe

from PyQt6.QtCore import QObject, pyqtSignal, QRunnable, QThreadPool

from utils import DEMUCS_OUTPUT_DIR, CACHE_DIR, HOP_SIZE, SAMPLE_RATE, hz_to_midi


# ═══════════════════════════════════════════════════════════════════════
#  Worker Signals (QRunnable needs a separate QObject for signals)
# ═══════════════════════════════════════════════════════════════════════

class PipelineSignals(QObject):
    """Signals for a single background track processing pipeline."""
    progress = pyqtSignal(int)                         # 0-100% for this song
    status = pyqtSignal(str)                           # Text description (e.g. "Separating...")
    finished = pyqtSignal(str, str, str, object)       # orig_path, vocals_path, backing_path, guide_melody
    error = pyqtSignal(str)                            # error message


# ═══════════════════════════════════════════════════════════════════════
#  Pipeline Worker (QRunnable)
# ═══════════════════════════════════════════════════════════════════════

class PipelineWorker(QRunnable):
    """
    Executes Stem Separation followed by Pitch Extraction for a single track.
    Runs on a QThreadPool thread.
    """

    def __init__(self, original_path: str):
        super().__init__()
        self.original_path = original_path
        self.signals = PipelineSignals()
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            if self._is_cancelled: return

            self.signals.status.emit("Separating Vocals...")
            self.signals.progress.emit(0)

            # ── 1. Demucs Stem Separation ──
            filename = os.path.basename(self.original_path)
            name_no_ext = os.path.splitext(filename)[0]

            # In V5, we run Demucs out-of-process with nice(10) to avoid stutter in live audio
            def preexec_fn():
                # On Unix, low priority
                try:
                    os.nice(10)
                except Exception:
                    pass

            cmd = [
                "demucs",
                "--two-stems=vocals",
                "--out", DEMUCS_OUTPUT_DIR,
                self.original_path
            ]
            
            # Note: capturing stdout sequentially for progression could be added, 
            # but for simplicity we'll just wait and then jump progress to 60%.
            self.signals.progress.emit(10)
            
            # Suppress window creation on Windows, use nice on Unix
            kwargs = {}
            if os.name == 'posix':
                kwargs['preexec_fn'] = preexec_fn

            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **kwargs
            )
            stdout, stderr = process.communicate()

            if process.returncode != 0:
                err_msg = stderr.decode('utf-8', errors='replace')
                raise RuntimeError(f"Demucs failed:\n{err_msg}")

            if self._is_cancelled: return

            # Demucs places output in: {DEMUCS_OUTPUT_DIR}/htdemucs/{name}/...
            out_folder = os.path.join(DEMUCS_OUTPUT_DIR, "htdemucs", name_no_ext)
            vocals_path = os.path.join(out_folder, "vocals.wav")
            no_vocals_path = os.path.join(out_folder, "no_vocals.wav")

            if not os.path.exists(vocals_path) or not os.path.exists(no_vocals_path):
                raise FileNotFoundError("Demucs output files not found.")

            self.signals.progress.emit(60)
            self.signals.status.emit("Analyzing Pitch...")

            # ── 2. TorchCrepe Pitch Extraction ──
            audio, sr = sf.read(vocals_path)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            # Resample for CREPE if needed
            if sr != 16000:
                from scipy.signal import resample
                num_samples = int(len(audio) * 16000 / sr)
                audio = resample(audio, num_samples)
                sr_crepe = 16000
            else:
                sr_crepe = sr

            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            if device == 'cpu' and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'

            audio_tensor = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(device)
            hop_length = int(sr_crepe * (HOP_SIZE / SAMPLE_RATE))
            pad = hop_length // 2
            
            # Predict in chunks to save memory
            pitch, periodicity = torchcrepe.predict(
                audio_tensor,
                sample_rate=sr_crepe,
                hop_length=hop_length,
                fmin=50,
                fmax=1000,
                model='tiny',
                batch_size=1024,
                device=device,
                pad=True,
                return_periodicity=True
            )

            p_np = pitch.squeeze(0).cpu().numpy()
            conf_np = periodicity.squeeze(0).cpu().numpy()

            if self._is_cancelled: return

            self.signals.progress.emit(90)
            self.signals.status.emit("Finalizing...")

            # Clean and convert to MIDI
            midi_hz = p_np.copy()
            midi_hz[conf_np < 0.4] = np.nan
            midi_arr = np.array([hz_to_midi(h) if not math.isnan(h) else np.nan for h in midi_hz])

            time_arr = np.arange(len(midi_arr)) * (HOP_SIZE / SAMPLE_RATE)
            guide = np.column_stack((time_arr, midi_arr))

            self.signals.progress.emit(100)
            self.signals.finished.emit(self.original_path, vocals_path, no_vocals_path, guide)

        except Exception as e:
            msg = str(e)
            if not msg:
                msg = traceback.format_exc()
            self.signals.error.emit(msg)


# ═══════════════════════════════════════════════════════════════════════
#  Background Task Manager
# ═══════════════════════════════════════════════════════════════════════

class ProcessingManager(QObject):
    """
    Singleton-style manager that handles the background threading queue.
    Global signals keep the UI 'Task Pill' updated.
    """

    # Global UX Signals
    queue_updated = pyqtSignal(int)                            # active tasks count changes
    task_started = pyqtSignal(str)                             # title of song that just started
    task_progress = pyqtSignal(str, int, str)                  # title, pct, status
    task_finished = pyqtSignal(str, str, str, str, object)     # title, orig, voc, novoc, guide
    task_error = pyqtSignal(str, str)                          # title, error_msg

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thread_pool = QThreadPool.globalInstance()
        self.thread_pool.setMaxThreadCount(1) # Only process 1 heavy AI task at a time
        
        self._queue_count = 0
        self.active_tasks = {} # title -> {"status": str, "progress": int}

    def add_task(self, original_path: str, title: str):
        """Creates a PipelineWorker and adds it to the thread pool."""
        if title not in self.active_tasks:
            self.active_tasks[title] = {"status": "Queued", "progress": 0}

        worker = PipelineWorker(original_path)

        def _on_prog(pct):
            if pct >= 0: self.active_tasks[title]["progress"] = pct
            self.task_progress.emit(title, pct, "")
        worker.signals.progress.connect(_on_prog)

        def _on_stat(msg):
            self.active_tasks[title]["status"] = msg
            self.task_progress.emit(title, -1, msg)
        worker.signals.status.connect(_on_stat)
        
        def _on_finish(orig, voc, novoc, guide):
            self.active_tasks.pop(title, None)
            self._queue_count -= 1
            self.queue_updated.emit(self._queue_count)
            self.task_finished.emit(title, orig, voc, novoc, guide)
        
        worker.signals.finished.connect(_on_finish)
        
        def _on_err(msg):
            if title in self.active_tasks:
                self.active_tasks[title]["status"] = f"Error: {msg}"
            self._queue_count -= 1
            self.queue_updated.emit(self._queue_count)
            self.task_error.emit(title, msg)
            
        worker.signals.error.connect(_on_err)

        self._queue_count += 1
        self.queue_updated.emit(self._queue_count)
        self.task_started.emit(title)
        
        self.thread_pool.start(worker)

    @staticmethod
    def estimate_processing_time(path: str) -> float:
        """
        Fast metadata read using soundfile. 
        Returns estimated processing time in seconds (multiplier 0.4 for M-series).
        """
        try:
            info = sf.info(path)
            duration = info.duration
            return duration * 0.4
        except Exception:
            return 240.0 # fallback guess 4 mins
