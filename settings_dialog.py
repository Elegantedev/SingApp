"""
VibeCode Desktop — Settings Dialog (V4).

Three-tab QDialog:
  • **Audio**       — Mic / Output device pickers + live RMS meter (auto-refreshes on hot-plug)
  • **Performance** — Silence threshold + latency mode toggle
  • **Appearance**  — Guide / Live line color pickers + width sliders

All preferences persisted via QSettings.
"""

from PyQt6.QtCore import Qt, QTimer, QSettings
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTabWidget, QWidget,
    QLabel, QComboBox, QProgressBar, QSlider, QPushButton,
    QColorDialog, QGroupBox, QSizePolicy, QCheckBox,
)


# ═══════════════════════════════════════════════════════════════════════
#  Color Swatch Button
# ═══════════════════════════════════════════════════════════════════════

class ColorSwatchButton(QPushButton):
    def __init__(self, initial: QColor, parent=None):
        super().__init__(parent)
        self._color = QColor(initial)
        self.setFixedSize(36, 36)
        self._update_style()
        self.clicked.connect(self._pick_color)
        self._on_change = None

    def color(self) -> QColor:
        return QColor(self._color)

    def set_on_change(self, fn):
        self._on_change = fn

    def _update_style(self):
        self.setStyleSheet(
            f"background-color: {self._color.name()}; "
            f"border: 2px solid #555; border-radius: 6px;"
        )

    def _pick_color(self):
        c = QColorDialog.getColor(self._color, self, "Choose Color")
        if c.isValid():
            self._color = c
            self._update_style()
            if self._on_change:
                self._on_change(c)


# ═══════════════════════════════════════════════════════════════════════
#  Settings Dialog
# ═══════════════════════════════════════════════════════════════════════

class SettingsDialog(QDialog):

    def __init__(self, audio_engine, canvas, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(500, 440)
        self.setModal(False)

        self._engine = audio_engine
        self._canvas = canvas

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)

        tabs = QTabWidget()
        tabs.addTab(self._build_audio_tab(), "🎧  Audio")
        tabs.addTab(self._build_performance_tab(), "⚡  Performance")
        tabs.addTab(self._build_appearance_tab(), "🎨  Appearance")
        root.addWidget(tabs)

        close_btn = QPushButton("Done")
        close_btn.clicked.connect(self.close)
        root.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)

        # Signals
        self._engine.mic_rms.connect(self._on_rms)
        self._engine.devices_changed.connect(self._refresh_device_combos)

    # ── Audio Tab ──────────────────────────────────────────────────

    def _build_audio_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(14)

        layout.addWidget(QLabel("🎙  Microphone Input"))
        self._input_combo = QComboBox()
        self._populate_input_combo()
        self._input_combo.currentIndexChanged.connect(self._on_input_changed)
        layout.addWidget(self._input_combo)

        layout.addWidget(QLabel("Mic Level"))
        self._mic_meter = QProgressBar()
        self._mic_meter.setRange(0, 100)
        self._mic_meter.setValue(0)
        self._mic_meter.setTextVisible(False)
        self._mic_meter.setFixedHeight(14)
        layout.addWidget(self._mic_meter)

        layout.addSpacing(10)

        layout.addWidget(QLabel("🔊  Audio Output"))
        self._output_combo = QComboBox()
        self._populate_output_combo()
        self._output_combo.currentIndexChanged.connect(self._on_output_changed)
        layout.addWidget(self._output_combo)

        layout.addStretch()
        return tab

    def _populate_input_combo(self):
        self._input_combo.blockSignals(True)
        self._input_combo.clear()
        inputs = self._engine.get_input_devices()
        for idx, name in inputs:
            self._input_combo.addItem(name, idx)
        if self._engine._input_device is not None:
            for i in range(self._input_combo.count()):
                if self._input_combo.itemData(i) == self._engine._input_device:
                    self._input_combo.setCurrentIndex(i)
                    break
        self._input_combo.blockSignals(False)

    def _populate_output_combo(self):
        self._output_combo.blockSignals(True)
        self._output_combo.clear()
        outputs = self._engine.get_output_devices()
        for idx, name in outputs:
            self._output_combo.addItem(name, idx)
        if self._engine._output_device is not None:
            for i in range(self._output_combo.count()):
                if self._output_combo.itemData(i) == self._engine._output_device:
                    self._output_combo.setCurrentIndex(i)
                    break
        self._output_combo.blockSignals(False)

    def _refresh_device_combos(self):
        """Called when USB devices are plugged/unplugged."""
        self._populate_input_combo()
        self._populate_output_combo()

    # ── Performance Tab ────────────────────────────────────────────

    def _build_performance_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(14)

        thresh_group = QGroupBox("Silence Threshold")
        tl = QVBoxLayout(thresh_group)
        tl.addWidget(QLabel("Ignore mic input below this level (prevents ghost notes)"))

        thresh_row = QHBoxLayout()
        self._thresh_slider = QSlider(Qt.Orientation.Horizontal)
        self._thresh_slider.setRange(0, 100)
        self._thresh_slider.setValue(int(self._engine.silence_threshold * 1000))
        self._thresh_slider.setMinimumWidth(200)
        thresh_row.addWidget(self._thresh_slider)

        self._thresh_label = QLabel(f"{self._engine.silence_threshold:.3f}")
        self._thresh_label.setMinimumWidth(50)
        thresh_row.addWidget(self._thresh_label)
        tl.addLayout(thresh_row)

        self._thresh_slider.valueChanged.connect(self._on_threshold_changed)
        layout.addWidget(thresh_group)

        latency_group = QGroupBox("Buffer Size")
        ll = QVBoxLayout(latency_group)
        ll.addWidget(QLabel("Ultra-Low = 128 samples (fast, may glitch). Stable = 1024 (recommended)."))
        self._latency_toggle = QCheckBox("Ultra-Low Latency (128 samples)")
        self._latency_toggle.setChecked(self._engine.is_ultra_low_latency)
        self._latency_toggle.toggled.connect(self._on_latency_changed)
        ll.addWidget(self._latency_toggle)
        layout.addWidget(latency_group)

        layout.addStretch()
        return tab

    # ── Appearance Tab ─────────────────────────────────────────────

    def _build_appearance_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(14)

        guide_group = QGroupBox("Guide Line (Original Melody)")
        gl = QHBoxLayout(guide_group)
        gl.addWidget(QLabel("Color"))
        self._guide_swatch = ColorSwatchButton(self._canvas.guide_color)
        self._guide_swatch.set_on_change(self._on_guide_color)
        gl.addWidget(self._guide_swatch)
        gl.addSpacing(16)
        gl.addWidget(QLabel("Width"))
        self._guide_width_slider = QSlider(Qt.Orientation.Horizontal)
        self._guide_width_slider.setRange(1, 8)
        self._guide_width_slider.setValue(int(self._canvas.guide_width))
        self._guide_width_slider.valueChanged.connect(self._on_guide_width)
        gl.addWidget(self._guide_width_slider)
        layout.addWidget(guide_group)

        live_group = QGroupBox("Live Line (Your Voice)")
        ll = QHBoxLayout(live_group)
        ll.addWidget(QLabel("Color"))
        self._live_swatch = ColorSwatchButton(self._canvas.live_color)
        self._live_swatch.set_on_change(self._on_live_color)
        ll.addWidget(self._live_swatch)
        ll.addSpacing(16)
        ll.addWidget(QLabel("Width"))
        self._live_width_slider = QSlider(Qt.Orientation.Horizontal)
        self._live_width_slider.setRange(1, 8)
        self._live_width_slider.setValue(int(self._canvas.live_width))
        self._live_width_slider.valueChanged.connect(self._on_live_width)
        ll.addWidget(self._live_width_slider)
        layout.addWidget(live_group)

        layout.addStretch()
        return tab

    # ── Slots ──────────────────────────────────────────────────────

    def _on_input_changed(self, index):
        idx = self._input_combo.itemData(index)
        self._engine.set_input_device(idx)
        self._engine.stop_monitoring()
        self._engine.start_monitoring()

    def _on_output_changed(self, index):
        idx = self._output_combo.itemData(index)
        self._engine.set_output_device(idx)

    def _on_rms(self, level: float):
        self._mic_meter.setValue(int(level * 100))

    def _on_threshold_changed(self, value: int):
        threshold = value / 1000.0
        self._engine.silence_threshold = threshold
        self._thresh_label.setText(f"{threshold:.3f}")

    def _on_latency_changed(self, checked: bool):
        self._engine.set_latency_mode(checked)

    def _on_guide_color(self, color: QColor):
        self._canvas.set_guide_style(color, self._canvas.guide_width)

    def _on_guide_width(self, value: int):
        self._canvas.set_guide_style(self._canvas.guide_color, float(value))

    def _on_live_color(self, color: QColor):
        self._canvas.set_live_style(color, self._canvas.live_width)

    def _on_live_width(self, value: int):
        self._canvas.set_live_style(self._canvas.live_color, float(value))

    # ── Show / Hide ────────────────────────────────────────────────

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_device_combos()
        self._engine.start_monitoring()

    def closeEvent(self, event):
        self._engine.stop_monitoring()
        super().closeEvent(event)
