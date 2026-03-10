"""
VibeCode Desktop — Pitch Canvas (V5).

Real-time pyqtgraph visualization of pitch.
V5 Upgrades:
  • Custom ChromaticAxis maps Y-values (MIDI) to Note Names (C4, C#4).
  • Piano-Roll Zebra Striping: Light background for naturals, dark for accidentals.
  • Dynamic Scaling: Shows all 12 semitones when zoomed in.
  • Active note glow on the Y-axis.
"""

import math
import numpy as np

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPen, QBrush

from utils import midi_to_note_name, is_accidental


# ═══════════════════════════════════════════════════════════════════════
#  Custom Chromatic Y-Axis
# ═══════════════════════════════════════════════════════════════════════

class ChromaticAxis(pg.AxisItem):
    """
    Overrides PyQtGraph AxisItem to display MIDI notes as Note Names.
    Adapts tick density based on zoom level.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.active_midi = -1

    def set_active_note(self, midi: int):
        if self.active_midi != midi:
            self.active_midi = midi
            self.picture = None  # Force redraw
            self.update()

    def tickStrings(self, values, scale, spacing):
        strings = []
        for v in values:
            if math.isnan(v):
                strings.append("")
                continue
            midi = int(round(v))
            name = midi_to_note_name(midi)
            strings.append(name)
        return strings

    def tickValues(self, minVal, maxVal, size):
        """
        Force ticks to fall on exact semitone integers.
        Dynamically scale based on visible range.
        """
        min_m = int(math.floor(minVal))
        max_m = int(math.ceil(maxVal))
        span = max_m - min_m

        # If super zoomed out (span > 60), only show C notes
        if span > 60:
            ticks = [m for m in range(min_m, max_m + 1) if m % 12 == 0]
        # Zooms > 36, show C, E, G
        elif span > 36:
            ticks = [m for m in range(min_m, max_m + 1) if m % 12 in (0, 4, 7)]
        # Zooms > 24, show all natural notes
        elif span > 24:
            ticks = [m for m in range(min_m, max_m + 1) if not is_accidental(m)]
        # Zoomed in, show all 12 semitones
        else:
            ticks = list(range(min_m, max_m + 1))

        # We only define one level of large ticks (index 0)
        return [(1.0, ticks)]


# ═══════════════════════════════════════════════════════════════════════
#  Piano Roll Background (Zebra Striping)
# ═══════════════════════════════════════════════════════════════════════

class PianoRollBackground(pg.GraphicsObject):
    """
    Draws horizontal strips across the view:
    Light strips for natural notes (white keys), dark strips for accidentals (black keys).
    """
    def __init__(self):
        super().__init__()
        self.natural_color = QColor(22, 22, 34)       # slightly lighter
        self.accidental_color = QColor(14, 14, 22)    # darker

    def boundingRect(self):
        if self.viewRect() is not None:
            return self.viewRect()
        return pg.QtCore.QRectF()

    def paint(self, p, *args):
        rect = self.viewRect()
        if rect is None:
            return

        min_y = int(math.floor(rect.bottom()))
        max_y = int(math.ceil(rect.top()))
        left = rect.left()
        width = rect.width()

        p.setPen(Qt.PenStyle.NoPen)

        for midi in range(min_y, max_y + 1):
            color = self.accidental_color if is_accidental(midi) else self.natural_color
            p.setBrush(QBrush(color))
            # Draw a rectangle spanning the whole X view, with height 1.0 starting at midi - 0.5
            p.drawRect(pg.QtCore.QRectF(left, midi - 0.5, width, 1.0))


# ═══════════════════════════════════════════════════════════════════════
#  Pitch Canvas
# ═══════════════════════════════════════════════════════════════════════

class PitchCanvas(pg.PlotWidget):
    """
    The main scrolling canvas displaying the melody guide and user pitch.
    """
    def __init__(self, parent=None):
        # Instantiate custom axis
        self.y_axis = ChromaticAxis(orientation='left')
        
        super().__init__(parent, axisItems={'left': self.y_axis})
        self.setObjectName("pitchCanvas")
        self.setBackground("#0F0F16")

        self.setMouseEnabled(x=False, y=True)
        self.hideButtons()
        self.showGrid(x=False, y=False)
        self.getPlotItem().getAxis('bottom').setStyle(showValues=False)

        # ── Piano Roll Background ──
        self.bg = PianoRollBackground()
        self.addItem(self.bg, ignoreBounds=True)

        # ── Configuration ──
        self.guide_color = QColor(100, 92, 231, 200)   # #6C5CE7
        self.guide_width = 4.0
        self.live_color = QColor(0, 255, 130, 255)     # #00FF82
        self.live_width = 3.0
        self.view_window_s = 6.0    # 4s ahead, 2s behind
        self.staff_lines_mode = False

        # ── Data & Curves ──
        self._guide_data: np.ndarray | None = None
        self._live_times: list[float] = []
        self._live_pitches: list[float] = []

        self.guide_curve = self.plot(pen=pg.mkPen(self.guide_color, width=self.guide_width))
        self.live_curve = self.plot(pen=pg.mkPen(self.live_color, width=self.live_width))

        # Playhead line
        self.playhead = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#E0E0EC", width=2))
        self.addItem(self.playhead)

        # Staff lines cache
        self._staff_lines = []

        # Target notes config
        self.setYRange(40, 80, padding=0.2)

    # ── Customization Slots ────────────────────────────────────────

    def set_guide_style(self, color: QColor, width: float):
        self.guide_color = color
        self.guide_width = width
        self.guide_curve.setPen(pg.mkPen(color, width=width))

    def set_live_style(self, color: QColor, width: float):
        self.live_color = color
        self.live_width = width
        self.live_curve.setPen(pg.mkPen(color, width=width))

    def set_staff_mode(self, enabled: bool):
        self.staff_lines_mode = enabled
        if enabled:
            self._draw_staff_lines()
        else:
            self._clear_staff_lines()

    def set_active_note(self, midi: int):
        self.y_axis.set_active_note(midi)

    # ── Data Feeds ─────────────────────────────────────────────────

    def set_guide(self, guide_data: np.ndarray):
        """guide_data: Nx2 numpy array [time_s, midi_pitch]"""
        self._guide_data = guide_data
        
        # Filter out NaNs for clean drawing
        valid = ~np.isnan(guide_data[:, 1])
        t = guide_data[valid, 0]
        p = guide_data[valid, 1]

        # Draw as points instead of continuous curve to avoid lines crossing NaN gaps
        self.guide_curve.setData(t, p, pen=None, symbol='s', symbolPen=None, 
                                 symbolBrush=self.guide_color, symbolSize=self.guide_width * 2)

        if len(p) > 0:
            median_p = np.median(p)
            self.setYRange(median_p - 12, median_p + 12, padding=0.2)

    def add_live_point(self, time_s: float, midi: float):
        self._live_times.append(time_s)
        self._live_pitches.append(midi)

        # Prune old points to save memory (keep last 30 seconds)
        cutoff = time_s - 30.0
        while self._live_times and self._live_times[0] < cutoff:
            self._live_times.pop(0)
            self._live_pitches.pop(0)

        # Only draw points within the current view window
        view_start = time_s - (self.view_window_s * 0.33)
        view_end = time_s + (self.view_window_s * 0.67)
        
        vt = []
        vp = []
        for t, p in zip(self._live_times, self._live_pitches):
            if view_start <= t <= view_end:
                vt.append(t)
                vp.append(p)

        self.live_curve.setData(vt, vp, pen=None, symbol='o', symbolPen=None, 
                                symbolBrush=self.live_color, symbolSize=self.live_width * 2)

    def clear_live(self):
        self._live_times.clear()
        self._live_pitches.clear()
        self.live_curve.setData([], [])
        self.set_active_note(-1)

    def get_guide_note_at(self, time_s: float) -> float:
        """Helper for HUD to find what note we should be singing."""
        if self._guide_data is None:
            return float('nan')
        # find closest time index
        idx = np.searchsorted(self._guide_data[:, 0], time_s)
        if idx >= len(self._guide_data):
            idx = len(self._guide_data) - 1
        
        # Ensure it's within 0.1s
        if abs(self._guide_data[idx, 0] - time_s) > 0.1:
            return float('nan')
            
        return self._guide_data[idx, 1]

    # ── Playback Update ────────────────────────────────────────────

    def set_current_time(self, time_s: float):
        """Scrolls the canvas, keeping playhead fixed relative to screen."""
        self.playhead.setPos(time_s)

        # Lock X view: Playhead is 1/3 from left
        start_x = time_s - (self.view_window_s * 0.33)
        end_x = time_s + (self.view_window_s * 0.67)
        self.setXRange(start_x, end_x, padding=0)

        # No Adaptive Y-Range here. User handles Y-panning freely.

    # ── Optional Staff Lines ───────────────────────────────────────

    def _draw_staff_lines(self):
        self._clear_staff_lines()
        # Draw standard Treble strings (E4=64, G4=67, B4=71, D5=74, F5=77)
        treble = [64, 67, 71, 74, 77]
        pen = pg.mkPen(QColor(100, 100, 150, 80), width=1)
        for m in treble:
            line = pg.InfiniteLine(pos=m, angle=0, pen=pen)
            self.addItem(line)
            self._staff_lines.append(line)

    def _clear_staff_lines(self):
        for line in self._staff_lines:
            self.removeItem(line)
        self._staff_lines.clear()
