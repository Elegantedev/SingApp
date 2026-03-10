"""
VibeCode Desktop — Main Application (V5).

Advanced audio separation and vocal practice tool.
V5 Upgrades:
  • Sidebar Library + Main Practice Area split layout
  • Bulk File Import with Fast Estimated Time Modal
  • Background Task Pill tracking QThreadPool task progress
  • Non-blocking asynchronous UI
"""

import sys
import os
import math
import numpy as np

from PyQt6.QtCore import (
    Qt, pyqtSlot, QSettings,
)
from PyQt6.QtGui import (
    QDragEnterEvent, QDropEvent, QKeySequence,
    QShortcut, QPainter, QPen, QColor, QFont
)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QFileDialog, QLineEdit,
    QMessageBox, QSizePolicy, QCheckBox, QFrame, QDialog,
    QListWidget, QListWidgetItem, QAbstractItemView, QTableWidget,
    QTableWidgetItem, QHeaderView
)

from utils import ACCEPTED_EXTENSIONS, midi_to_note_name
from audio_processor import ProcessingManager
from audio_engine import AudioEngine
from pitch_canvas import PitchCanvas
from settings_dialog import SettingsDialog
from library_manager import LibraryManager


# ═══════════════════════════════════════════════════════════════════════
#  Stylesheet
# ═══════════════════════════════════════════════════════════════════════

STYLESHEET = """
* { font-family: "SF Pro Text", "Helvetica Neue", Helvetica, sans-serif; }
QMainWindow, QWidget#central { background-color: #0D0D14; color: #E0E0EC; }
QWidget#headerBar { background-color: #14141E; border-bottom: 1px solid #1E1E2E; }
QLabel#appTitle { font-size: 20px; font-weight: 700; color: #FFFFFF; letter-spacing: 0.5px; }

/* Sidebar */
QWidget#sidebar { background-color: #12121C; border-right: 1px solid #1E1E2E; }
QLabel#sidebarTitle { font-size: 14px; font-weight: 700; color: #7878A0; margin-bottom: 6px; }

/* Buttons */
QPushButton { background-color: #1E1E2E; border: 1px solid #2A2A44; border-radius: 8px; color: #C0C0D8; font-size: 13px; font-weight: 600; padding: 7px 16px; }
QPushButton:hover { background-color: #2A2A40; border-color: #6C5CE7; }
QPushButton:pressed { background-color: #6C5CE7; color: #FFF; }
QPushButton#playBtn { background-color: #00CC66; color: #000; font-weight: 700; min-width: 100px; border: none; }
QPushButton#playBtn:hover { background-color: #00FF82; }
QPushButton#playBtn:disabled { background-color: #333; color: #666; }

/* Forms */
QListWidget, QTableWidget { background: #12121C; border: 1px solid #1E1E2E; border-radius: 8px; color: #C0C0D8; font-size: 13px; }
QListWidget::item { padding: 10px 12px; border-bottom: 1px solid #1A1A28; border-radius: 4px; }
QListWidget::item:selected, QTableWidget::item:selected { background-color: #2D1F5E; color: #E0E0EC; }

/* HUD */
QLabel#targetNote { font-size: 30px; font-weight: 800; color: #82AAFF; }
QLabel#liveNote   { font-size: 30px; font-weight: 800; color: #00FF82; }
QLabel#hudLabel   { font-size: 10px; font-weight: 600; color: #50506A; }

/* Task Pill */
QWidget#taskPill { background: #1E1E2E; border: 1px solid #6C5CE7; border-radius: 12px; padding: 2px 10px; }
QLabel#pillText { color: #E0E0EC; font-size: 11px; font-weight: 600; }

/* Scrubber */
QSlider#scrubber::groove:horizontal { background: #1A1A28; height: 6px; border-radius: 3px; }
QSlider#scrubber::handle:horizontal { background: #FFFFFF; width: 10px; height: 10px; margin: -3px 0; border-radius: 5px; }
QSlider#scrubber::sub-page:horizontal { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #6C5CE7, stop:0.7 #00FF82); border-radius: 3px; }

/* Generic */
QLabel#emptyState { color: #50506A; font-size: 16px; font-weight: 600; }
"""


# ═══════════════════════════════════════════════════════════════════════
#  Bulk Import Modal
# ═══════════════════════════════════════════════════════════════════════

class QueueImportDialog(QDialog):
    """Shows estimated duration and selects songs to process."""
    def __init__(self, paths: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Import & Queue")
        self.resize(600, 400)
        self.setModal(True)
        self.paths = paths
        self.selected_paths = []

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select files to process in the background:"))

        self.table = QTableWidget(len(paths), 3)
        self.table.setHorizontalHeaderLabels(["Process", "File", "Est. AI Time"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)

        total_est = 0.0

        for r, path in enumerate(paths):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            chk.setCheckState(Qt.CheckState.Checked)
            self.table.setItem(r, 0, chk)

            name = os.path.basename(path)
            self.table.setItem(r, 1, QTableWidgetItem(name))

            est = ProcessingManager.estimate_processing_time(path)
            total_est += est
            self.table.setItem(r, 2, QTableWidgetItem(f"~{int(est//60)}m {int(est%60)}s"))

        layout.addWidget(self.table)

        self.total_lbl = QLabel(f"Total AI Time: ~{int(total_est//60)}m {int(total_est%60)}s (M-Series Mac)")
        self.total_lbl.setStyleSheet("color: #7878A0; font-size: 11px;")
        layout.addWidget(self.total_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btn_row.addWidget(cancel)
        confirm = QPushButton("Confirm & Process")
        confirm.setStyleSheet("background-color: #6C5CE7;")
        confirm.clicked.connect(self._on_confirm)
        btn_row.addWidget(confirm)
        layout.addLayout(btn_row)

    def _on_confirm(self):
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).checkState() == Qt.CheckState.Checked:
                self.selected_paths.append(self.paths[r])
        self.accept()


# ═══════════════════════════════════════════════════════════════════════
#  Queue Progress Modal
# ═══════════════════════════════════════════════════════════════════════

class QueueProgressDialog(QDialog):
    """Displays real-time progress of all active background AI tasks."""
    def __init__(self, processor_manager, parent=None):
        super().__init__(parent)
        self.processor = processor_manager
        self.setWindowTitle("Background Queue")
        self.resize(500, 300)
        
        layout = QVBoxLayout(self)
        
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Song Title", "Status", "Progress"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 150)
        self.table.setColumnWidth(2, 80)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        layout.addWidget(self.table)
        
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        btn_lyt = QHBoxLayout()
        btn_lyt.addStretch()
        btn_lyt.addWidget(self.close_btn)
        layout.addLayout(btn_lyt)
        
        # Initial pop
        self._refresh_table()
        
        # Live updates
        self.processor.task_progress.connect(self._on_progress)
        self.processor.task_finished.connect(self._on_finished)
        self.processor.task_error.connect(self._refresh_table)

    def _refresh_table(self):
        self.table.setRowCount(0)
        for row, (title, data) in enumerate(self.processor.active_tasks.items()):
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(title))
            self.table.setItem(row, 1, QTableWidgetItem(data["status"]))
            pct = data["progress"]
            self.table.setItem(row, 2, QTableWidgetItem(f"{pct}%" if pct >= 0 else ""))

    def _on_progress(self, title, pct, msg):
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).text() == title:
                if msg: self.table.setItem(row, 1, QTableWidgetItem(msg))
                if pct >= 0: self.table.setItem(row, 2, QTableWidgetItem(f"{pct}%"))
                break

    def _on_finished(self, title, orig, voc, novoc, guide):
        self._refresh_table()


# ═══════════════════════════════════════════════════════════════════════
#  UI Widgets
# ═══════════════════════════════════════════════════════════════════════

class DropZone(QLabel):
    def __init__(self, callback, parent=None):
        super().__init__(parent)
        self.setText("🎵 Drag & Drop Audio Files Here")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("border: 2px dashed #2A2A44; border-radius: 14px; color: #5A5A7A;")
        self.setAcceptDrops(True)
        self.callback = callback

    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.setStyleSheet("border: 2px dashed #00FF82; background: #0F1F16; color: #00FF82;")

    def dragLeaveEvent(self, e):
        self.setStyleSheet("border: 2px dashed #2A2A44; border-radius: 14px; color: #5A5A7A;")

    def dropEvent(self, e: QDropEvent):
        self.dragLeaveEvent(None)
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile()]
        valid = [p for p in paths if os.path.splitext(p)[1].lower() in ACCEPTED_EXTENSIONS]
        if valid:
            self.callback(valid)

class WaveformScrubber(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._envelope = None
        self.setFixedHeight(28)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_waveform(self, audio_data: np.ndarray):
        if audio_data is None or len(audio_data) == 0:
            self._envelope = None
            self.update()
            return

        mono = audio_data.mean(axis=1) if audio_data.ndim > 1 else audio_data
        num_bins = min(500, len(mono))
        bin_size = max(1, len(mono) // num_bins)

        res = [np.sqrt(np.mean(mono[i*bin_size:(i+1)*bin_size]**2)) for i in range(num_bins)]
        self._envelope = np.array(res)
        if self._envelope.max() > 0:
            self._envelope /= self._envelope.max()
        self.update()

    def paintEvent(self, event):
        if self._envelope is None: return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(100, 92, 231, 35)))
        p.setBrush(QColor(100, 92, 231, 20))

        w, h = self.width(), self.height()
        mid = h / 2.0
        n = len(self._envelope)

        from PyQt6.QtGui import QPolygonF
        from PyQt6.QtCore import QPointF

        pts = [QPointF((i/n)*w, mid - self._envelope[i]*mid*0.85) for i in range(n)]
        pts += [QPointF((i/n)*w, mid + self._envelope[i]*mid*0.85) for i in range(n-1, -1, -1)]
        p.drawPolygon(QPolygonF(pts))


# ═══════════════════════════════════════════════════════════════════════
#  Main Window
# ═══════════════════════════════════════════════════════════════════════

class VibeCodeApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VibeCode Desktop")
        self.resize(1280, 800)
        self.setMinimumSize(900, 600)

        # Core
        self.audio_engine = AudioEngine(self)
        self.canvas = PitchCanvas()
        self.library = LibraryManager()
        self.processor = ProcessingManager(self)

        self.audio_engine.set_guide_note_callback(self.canvas.get_guide_note_at)

        self._scrubber_dragging = False
        self._settings_dialog = None
        self._current_song_id = None

        self._build_ui()
        self._connect_signals()
        self._load_volume_prefs()
        self._refresh_library()

        self._show_practice(False)

    # ── UI Construction ────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1. Header
        header = QWidget()
        header.setObjectName("headerBar")
        header.setFixedHeight(54)
        hlay = QHBoxLayout(header)
        
        # Library Toggle Button
        toggle_btn = QPushButton("📚 Library")
        toggle_btn.setStyleSheet("background: transparent; border: none; font-size: 14px; font-weight: 700; color: #7878A0; padding: 0;")
        toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        toggle_btn.clicked.connect(self._on_toggle_sidebar)
        hlay.addWidget(toggle_btn)
        hlay.addSpacing(16)

        title = QLabel("VibeCode")
        title.setObjectName("appTitle")
        hlay.addWidget(title)
        
        # Interactive Task Pill
        self.task_pill = QPushButton("⚙️ Processing...")
        self.task_pill.setObjectName("taskPill")
        self.task_pill.setVisible(False)
        self.task_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.task_pill.clicked.connect(self._on_show_queue)
        hlay.addWidget(self.task_pill)

        hlay.addStretch()
        gear = QPushButton("⚙ Settings")
        gear.clicked.connect(self._on_settings)
        hlay.addWidget(gear)
        root.addWidget(header)

        # 2. Split Body
        split = QHBoxLayout()
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(0)

        # Sidebar (Library)
        self.sidebar = QWidget()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(280)
        self.sidebar.setVisible(False) # Hidden by default (drawer)
        slay = QVBoxLayout(self.sidebar)
        slay.setContentsMargins(16, 16, 16, 16)
        
        # Search Bar
        self.search_bar = QLineEdit()
        self.search_bar.setPlaceholderText("Search songs...")
        self.search_bar.setStyleSheet("background: #1A1A28; border: 1px solid #2A2A44; border-radius: 6px; padding: 6px; color: #E0E0EC;")
        self.search_bar.textChanged.connect(self._on_search)
        slay.addWidget(self.search_bar)

        self.lib_list = QListWidget()
        self.lib_list.itemDoubleClicked.connect(self._on_lib_double_click)
        slay.addWidget(self.lib_list)

        add_btn = QPushButton("+ Import Audio")
        add_btn.setStyleSheet("border-style: dashed;")
        add_btn.clicked.connect(self._on_browse)
        slay.addWidget(add_btn)
        split.addWidget(self.sidebar)

        # Main Practice Area
        main_area = QWidget()
        mlay = QVBoxLayout(main_area)
        mlay.setContentsMargins(20, 20, 20, 0)

        # -- Empty State
        self.empty_state = DropZone(self._process_files)
        mlay.addWidget(self.empty_state)

        # -- Practice Wrap
        self.practice_wrap = QWidget()
        play = QVBoxLayout(self.practice_wrap)
        play.setContentsMargins(0, 0, 0, 0)

        # HUD
        hud = QHBoxLayout()
        tl = QVBoxLayout()
        tl.addWidget(QLabel("TARGET", objectName="hudLabel"), alignment=Qt.AlignmentFlag.AlignCenter)
        self.target_note = QLabel("—", objectName="targetNote")
        tl.addWidget(self.target_note, alignment=Qt.AlignmentFlag.AlignCenter)
        hud.addLayout(tl)
        
        hu = QVBoxLayout()
        self.match_lbl = QLabel("")
        self.match_lbl.setStyleSheet("color: #FFD700; font-weight: 800; font-size: 14px;")
        hu.addWidget(self.match_lbl, alignment=Qt.AlignmentFlag.AlignCenter)
        hud.addLayout(hu, stretch=1)

        ll = QVBoxLayout()
        ll.addWidget(QLabel("YOU", objectName="hudLabel"), alignment=Qt.AlignmentFlag.AlignCenter)
        self.live_note = QLabel("—", objectName="liveNote")
        ll.addWidget(self.live_note, alignment=Qt.AlignmentFlag.AlignCenter)
        hud.addLayout(ll)
        play.addLayout(hud)

        play.addWidget(self.canvas, stretch=1)

        # Scrubber
        scr = QVBoxLayout()
        scr.setSpacing(0)
        self.wv = WaveformScrubber()
        scr.addWidget(self.wv)
        sh = QHBoxLayout()
        self.time_cur = QLabel("0:00")
        self.time_cur.setStyleSheet("font-size: 11px; font-family: monospace; color: #7878A0;")
        sh.addWidget(self.time_cur)
        self.scrubber = QSlider(Qt.Orientation.Horizontal, objectName="scrubber")
        self.scrubber.setRange(0, 1000)
        sh.addWidget(self.scrubber, stretch=1)
        self.time_tot = QLabel("0:00")
        self.time_tot.setStyleSheet("font-size: 11px; font-family: monospace; color: #7878A0;")
        sh.addWidget(self.time_tot)
        scr.addLayout(sh)
        play.addLayout(scr)
        
        mlay.addWidget(self.practice_wrap, stretch=1)
        split.addWidget(main_area, stretch=1)
        root.addLayout(split, stretch=1)

        # 3. Control Bar
        cbar = QWidget()
        cbar.setFixedHeight(64)
        cbar.setStyleSheet("background: #14141E; border-top: 1px solid #1E1E2E;")
        cb = QHBoxLayout(cbar)
        cb.setContentsMargins(20, 0, 20, 0)

        self.play_btn = QPushButton("▶  Play")
        self.play_btn.setObjectName("playBtn") # Explicitly set for CSS mapping
        self.play_btn.clicked.connect(self._on_play)
        cb.addWidget(self.play_btn)
        
        rbtn = QPushButton("⟳")
        rbtn.clicked.connect(self.audio_engine.restart)
        cb.addWidget(rbtn)

        cb.addStretch()

        def _sld(name, val):
            v = QVBoxLayout()
            v.addWidget(QLabel(name, styleSheet="font-size:10px; color:#7878A0;"), alignment=Qt.AlignmentFlag.AlignCenter)
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, 100); s.setValue(val); s.setFixedWidth(150) # Increased width
            v.addWidget(s)
            
            # wrapper to add padding
            w = QWidget()
            wl = QVBoxLayout(w)
            wl.setContentsMargins(16, 0, 16, 0)
            wl.addLayout(v)
            cb.addWidget(w)
            return s

        self.backing_slider = _sld("Backing", 80)
        self.vocal_slider = _sld("Vocal", 30)
        self.mic_slider = _sld("Mic", 100)

        root.addWidget(cbar)

    def _show_practice(self, vis: bool):
        self.empty_state.setVisible(not vis)
        self.practice_wrap.setVisible(vis)
        self.play_btn.setEnabled(vis)
        if not vis:
            self.canvas.clear_live()
            self.audio_engine.stop()

    # ── Signals ────────────────────────────────────────────────────

    def _connect_signals(self):
        # Audio
        self.backing_slider.valueChanged.connect(lambda v: setattr(self.audio_engine, 'backing_volume', v/100))
        self.vocal_slider.valueChanged.connect(lambda v: setattr(self.audio_engine, 'vocal_volume', v/100))
        self.mic_slider.valueChanged.connect(lambda v: setattr(self.audio_engine, 'mic_gain', v/100))
        
        self.audio_engine.pitch_detected.connect(self._on_pitch)
        self.audio_engine.playback_position.connect(self._on_pos)
        self.audio_engine.playback_finished.connect(lambda: self.play_btn.setText("▶  Play"))
        self.audio_engine.play_failed.connect(lambda e: QMessageBox.warning(self, "Playback Error", e))

        self.scrubber.sliderReleased.connect(self._on_scrub_release)
        self.scrubber.sliderMoved.connect(self._on_scrub_move)

        # Processor
        self.processor.queue_updated.connect(self._on_queue_update)
        self.processor.task_progress.connect(self._on_task_prog)
        self.processor.task_finished.connect(self._on_task_done)
        self.processor.task_error.connect(lambda t, e: QMessageBox.warning(self, f"AI Error: {t}", e))

    def _on_toggle_sidebar(self):
        self.sidebar.setVisible(not self.sidebar.isVisible())

    def _on_search(self, text):
        search_term = text.lower()
        for i in range(self.lib_list.count()):
            item = self.lib_list.item(i)
            item.setHidden(search_term not in item.text().lower())

    # ── Processor Queue UX ─────────────────────────────────────────

    def _on_show_queue(self):
        dlg = QueueProgressDialog(self.processor, self)
        dlg.exec()

    def _on_queue_update(self, count):
        self.task_pill.setVisible(count > 0)

    def _on_task_prog(self, title, pct, msg):
        suffix = f" {pct}%" if pct >= 0 else ""
        self.task_pill.setText(f"⚙️ {msg or 'Processing'} '{title}'{suffix}")

    def _on_task_done(self, title, orig, voc, novoc, guide):
        sys.stdout.write(f"[main] Task Finished: {title}\n")
        self.library.add_song(orig, voc, novoc, guide)
        self._refresh_library()
        # Auto-load if this is the only thing we were waiting for
        if self._current_song_id is None and self.processor._queue_count == 0:
            song = self.library.get_song(orig)
            if song: self._load_song(song)

    # ── Library UX ─────────────────────────────────────────────────

    def _refresh_library(self):
        self.lib_list.clear()
        for s in self.library.list_songs():
            i = QListWidgetItem(s['title'])
            i.setData(Qt.ItemDataRole.UserRole, s['id'])
            self.lib_list.addItem(i)

    def _on_lib_double_click(self, item):
        sid = item.data(Qt.ItemDataRole.UserRole)
        song = self.library.get_song_by_id(sid)
        if song: self._load_song(song)

    def _on_browse(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import Audio", "", "Audio/Video (*.mp3 *.wav *.mp4 *.m4a *.flac *.ogg)"
        )
        if paths: self._process_files(paths)

    def _process_files(self, paths):
        # Filter out already cached
        to_process = []
        for p in paths:
            song = self.library.get_song(p)
            if song:
                # If just 1 file and it's cached, load it instantly. 
                # If multiple, we just ignore the cached ones (or load the last one).
                self._load_song(song)
            else:
                to_process.append(p)
                
        if not to_process: return

        dlg = QueueImportDialog(to_process, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            for p in dlg.selected_paths:
                title = os.path.basename(p)
                self.processor.add_task(p, title)

    # ── Playback & Canvas ──────────────────────────────────────────

    def _load_song(self, song):
        self._current_song_id = song['id']
        self.audio_engine.load_tracks(song['backing_path'], song['vocals_path'])
        
        guide = np.load(song['guide_path'])
        self.canvas.set_guide(guide)
        self.canvas.clear_live()
        
        self.wv.set_waveform(self.audio_engine._backing_data)
        self.time_tot.setText(self._fmt(self.audio_engine.duration))
        
        self._show_practice(True)
        self.target_note.setText("—")
        self.live_note.setText("—")
        self.play_btn.setText("▶  Play")

    def _on_play(self):
        if self.audio_engine.is_playing():
            self.audio_engine.pause()
            self.play_btn.setText("▶  Play")
        else:
            self.audio_engine.play()
            self.play_btn.setText("⏸  Pause")

    def _on_pos(self, t):
        self.canvas.set_current_time(t)
        m = self.canvas.get_guide_note_at(t)
        self.target_note.setText(midi_to_note_name(m) if not math.isnan(m) else "—")
        if not self.scrubber.isSliderDown() and self.audio_engine.duration > 0:
            self.scrubber.blockSignals(True)
            self.scrubber.setValue(int((t/self.audio_engine.duration)*1000))
            self.scrubber.blockSignals(False)
            self.time_cur.setText(self._fmt(t))

    def _on_pitch(self, m, c):
        if c < 0.4 or math.isnan(m): return
        t = self.audio_engine.current_time
        self.canvas.add_live_point(t, m)
        self.canvas.set_active_note(int(round(m)))
        self.live_note.setText(midi_to_note_name(m))
        
        tgt = self.canvas.get_guide_note_at(t)
        if not math.isnan(tgt) and abs(m - tgt) < 1.0:
            self.match_lbl.setText("✨")
        else:
            self.match_lbl.setText("")

    def _on_scrub_move(self, v):
        if self.audio_engine.duration > 0:
            t = (v/1000)*self.audio_engine.duration
            self.canvas.set_current_time(t)
            self.time_cur.setText(self._fmt(t))

    def _on_scrub_release(self):
        if self.audio_engine.duration > 0:
            t = (self.scrubber.value()/1000)*self.audio_engine.duration
            self.audio_engine.seek(t)

    @staticmethod
    def _fmt(sec):
        return f"{int(sec)//60}:{int(sec)%60:02d}"

    def _load_volume_prefs(self):
        s = QSettings("VibeCode", "Desktop")
        for sl, key in [(self.backing_slider, "backing"), (self.vocal_slider, "vocal"), (self.mic_slider, "mic_gain")]:
            v = s.value(f"mixer/{key}")
            if v: sl.setValue(int(float(v)*100))

    def _on_settings(self):
        if not self._settings_dialog:
            self._settings_dialog = SettingsDialog(self.audio_engine, self.canvas, self)
        self._settings_dialog.show()
        self._settings_dialog.raise_()

    def closeEvent(self, e):
        self.audio_engine.cleanup()
        super().closeEvent(e)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    window = VibeCodeApp()
    window.show()
    sys.exit(app.exec())
