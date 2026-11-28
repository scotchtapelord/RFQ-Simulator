"""PySide6 GUI for the RFQ designer."""
from __future__ import annotations

import csv
import dataclasses
import json
import math
import sys
import threading
import traceback

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
matplotlib.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                            "legend.fontsize": 7, "figure.dpi": 100})

from . import physics as ph
from .design import DesignInputs, DesignParams, SECTION_NAMES, generate, initial_guess, r0_from_kilpatrick
from .tracking import TrackSettings, track
from .optimize import optimize, match_input
from . import fieldsolve as fs
from .vanes import profile

SEC_COLORS = ["#9aa0a6", "#4e79a7", "#f28e2b", "#59a14f"]

ASSUMPTIONS = """
<h3>Physics model and assumptions</h3>
<ul>
<li><b>Fields:</b> two-term (Kapchinskiy&ndash;Teplyakov) potential per cell,
U = V/2 [X (r/a)&sup2; cos2&theta; + A I0(kr) cos kz], vanes at &plusmn;V/2. Vane tips are the
two-term equipotentials (horizontal: U=+V/2, vertical: U=&minus;V/2) with circular transverse
radius &rho;. Higher multipoles are not in the dynamics; the 2D/3D solvers quantify them.</li>
<li><b>Design laws:</b> constant r0 (so constant focusing B), four sections
(radial matcher, shaper, gentle buncher, accelerator). With the number of cells fixed,
the accelerator modulation is root-solved so the output energy equals W_out.</li>
<li><b>Energy gain</b> per cell: &Delta;W = q (&pi;/4) A V cos&phi;s; cell length
&beta;&lambda;/2 at mid-cell with a correction for the change of &phi;s between cells.</li>
<li><b>Sparking:</b> Kilpatrick criterion f[MHz] = 1.64 E&sup2; e<sup>&minus;8.5/E</sup>;
peak surface field E_s &asymp; &kappa; V/r0 &middot; (r0/a)<sup>1/2</sup>, &kappa; from the 2D vane-tip solve.</li>
<li><b>Tracking:</b> z-stepped leapfrog in the time-dependent two-term fields including
the RF-defocusing I1 term; no RF magnetic field (&beta; &lt;&lt; 1); space charge from an rms-equivalent
uniform ellipsoid (bunch charge I/f); hard-edge losses on the vane tips; no fringe fields at
the RFQ entrance/exit; no image charges; no multipole (A03...) errors.</li>
<li><b>3D correction:</b> the 3D cell solves give A_real/A_two-term; applying it rescales
the accelerating term so the design (m_acc) and tracking use the field of real
circular-tip vanes. Vane shapes stay the two-term equipotentials.</li>
<li>This is a design / pre-study tool. Confirm a final design with a dedicated code
(e.g. PARMTEQ, TOUTATIS, TraceWin) and a full 3D RF cavity model.</li>
</ul>
"""


class Worker(QObject):
    progress = Signal(float, str)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self))
        except Exception:
            self.failed.emit(traceback.format_exc())


class PlotTab(QWidget):
    def __init__(self, nrows=1, ncols=1, figsize=(10, 7)):
        super().__init__()
        self.fig = Figure(figsize=figsize, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)
        self.extra = QHBoxLayout()
        lay.insertLayout(0, self.extra)

    def draw(self):
        self.canvas.draw_idle()


def dspin(val, lo, hi, dec=3, step=None, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi); w.setDecimals(dec); w.setValue(val)
    w.setSingleStep(step if step else max(10 ** -dec, (hi - lo) / 200))
    if suffix:
        w.setSuffix(" " + suffix)
    w.setKeyboardTracking(False)
    return w


def ispin(val, lo, hi, suffix=""):
    w = QSpinBox(); w.setRange(lo, hi); w.setValue(val)
    if suffix:
        w.setSuffix(" " + suffix)
    w.setKeyboardTracking(False)
    return w


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RFQ Designer")
        self.resize(1500, 950)
        self.design = None
        self.track_result = None
        self.res2d = None
        self.res3d = None
        self.history = []
        self._thread = None
        self._stop = threading.Event()

        splitter = QSplitter()
        self.setCentralWidget(splitter)
        splitter.addWidget(self._build_inputs())
        self.tabs = QTabWidget()
        splitter.addWidget(self.tabs)
        splitter.setSizes([380, 1120])
        self._build_tabs()

        self.progress = QProgressBar(); self.progress.setMaximumWidth(260)
        self.status = QLabel("Ready")
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.progress)
        self.r0.setValue(initial_guess(self.get_inputs()).r0_mm)
        self.on_generate()

    # ------------------------------------------------------------- inputs
    def _build_inputs(self):
        panel = QWidget(); v = QVBoxLayout(panel)
        d = DesignInputs()
        p = DesignParams()
        t = TrackSettings()

        g = QGroupBox("Ion / beam"); f = QFormLayout(g)
        self.species = QComboBox()
        self.species.addItems(list(ph.PRESETS.keys()) + ["Custom"])
        self.species.setCurrentText("Hg-202 4+")
        self.species.currentTextChanged.connect(self._on_species)
        self.mass = dspin(201.970644, 0.5, 300, 4, 1, "amu")
        self.charge = ispin(4, -10, 100, "e")
        self.w_in = dspin(2.0, 0.05, 1000, 3, 0.1, "keV/u")
        self.w_out = dspin(30.0, 0.1, 10000, 3, 1, "keV/u")
        self.current = dspin(0.5, 0, 200, 3, 0.1, "mA")
        self.emit = dspin(0.02, 0.0005, 5, 4, 0.005, "mm·mrad")
        self.dw = dspin(0.0, 0, 0.05, 4, 0.001)
        for lab, w in [("Species", self.species), ("Mass", self.mass), ("Charge state", self.charge),
                       ("W in", self.w_in), ("W out (target)", self.w_out), ("Beam current", self.current),
                       ("Norm. rms emittance", self.emit), ("Input ΔW/W rms", self.dw)]:
            f.addRow(lab, w)
        v.addWidget(g)

        g = QGroupBox("RF structure"); f = QFormLayout(g)
        self.ncells = ispin(300, 20, 5000, "cells")
        self.freq = dspin(27.0, 1, 1000, 3, 1, "MHz")
        self.volt = dspin(80.0, 1, 1000, 2, 1, "kV")
        self.brav = dspin(1.8, 0.5, 3.0, 2, 0.05, "× Kilpatrick")
        self.rho = dspin(0.85, 0.5, 1.5, 3, 0.05)
        self.mcap = dspin(3.0, 1.1, 4.0, 2, 0.1)
        for lab, w in [("Number of cells", self.ncells), ("RF frequency", self.freq),
                       ("Intervane voltage", self.volt), ("Max surface field", self.brav),
                       ("Vane tip ρ/r0", self.rho), ("Max modulation m", self.mcap)]:
            f.addRow(lab, w)
        self.acorr_label = QLabel("3D A-correction: off"); self.acorr_label.setWordWrap(True)
        f.addRow(self.acorr_label)
        v.addWidget(g)

        g = QGroupBox("Design parameters (optimizer varies these)"); f = QFormLayout(g)
        self.r0 = dspin(p.r0_mm, 0.3, 50, 3, 0.1, "mm")
        r0btn = QPushButton("r0 from rules"); r0btn.clicked.connect(self.on_r0_guess)
        row = QHBoxLayout(); row.addWidget(self.r0); row.addWidget(r0btn)
        f.addRow("Mean aperture r0", row)
        self.phis = dspin(p.phis_final_deg, -60, -10, 2, 1, "deg")
        self.nrms = ispin(p.n_rms, 0, 40, "cells")
        self.fsh = dspin(p.frac_shaper, 0.01, 0.6, 3, 0.01)
        self.fgb = dspin(p.frac_buncher, 0.05, 0.9, 3, 0.01)
        self.phsh = dspin(p.phis_shaper_deg, -89.9, -60, 2, 0.5, "deg")
        self.msh = dspin(p.m_shaper, 1.0, 1.6, 3, 0.01)
        self.pgb = dspin(p.p_buncher, 0.3, 3.0, 3, 0.05)
        for lab, w in [("Final φs", self.phis), ("Radial matcher", self.nrms),
                       ("Shaper fraction", self.fsh), ("Buncher fraction", self.fgb),
                       ("φs at shaper end", self.phsh), ("m at shaper end", self.msh),
                       ("Buncher φs ramp exponent", self.pgb)]:
            f.addRow(lab, w)
        v.addWidget(g)

        g = QGroupBox("Beam tracking"); f = QFormLayout(g)
        self.npart = ispin(t.n_particles, 50, 200000)
        self.steps = ispin(t.steps_per_cell, 4, 100, "/cell")
        self.sc = QCheckBox("Space charge"); self.sc.setChecked(True)
        self.alpha = dspin(t.alpha_in, -10, 10, 3, 0.1)
        self.betat = dspin(t.beta_in_m * 1e3, 0.1, 5000, 2, 5, "mm/mrad")
        for lab, w in [("Macro-particles", self.npart), ("Steps", self.steps), ("", self.sc),
                       ("Input Twiss α", self.alpha), ("Input Twiss β", self.betat)]:
            f.addRow(lab, w)
        v.addWidget(g)

        g = QGroupBox("Optimizer"); f = QFormLayout(g)
        self.method = QComboBox(); self.method.addItems(["nelder-mead", "differential-evolution"])
        self.maxev = ispin(150, 10, 5000, "evals")
        self.optmatch = QCheckBox("Match input beam"); self.optmatch.setChecked(True)
        f.addRow("Method", self.method); f.addRow("Budget", self.maxev); f.addRow("", self.optmatch)
        v.addWidget(g)

        g = QGroupBox("Run"); grid = QVBoxLayout(g)
        def btn(text, slot, tip=""):
            b = QPushButton(text); b.clicked.connect(slot); b.setToolTip(tip); return b
        r1 = QHBoxLayout()
        r1.addWidget(btn("Generate design", self.on_generate, "Build cell table from the current parameters"))
        r1.addWidget(btn("Track beam", self.on_track))
        grid.addLayout(r1)
        r2 = QHBoxLayout()
        r2.addWidget(btn("Match input", self.on_match, "Find input Twiss α, β"))
        self.optbtn = btn("Optimize design", self.on_optimize)
        r2.addWidget(self.optbtn)
        grid.addLayout(r2)
        r3 = QHBoxLayout()
        r3.addWidget(btn("2D vane-tip solve", self.on_solve2d, "Peak field factor κ and multipoles"))
        self.cell3d = ispin(100, 1, 5000, "")
        self.cell3d.setPrefix("cell ")
        r3.addWidget(self.cell3d)
        r3.addWidget(btn("3D cell solve", self.on_solve3d))
        grid.addLayout(r3)
        r4 = QHBoxLayout()
        r4.addWidget(btn("Apply 3D A-correction", self.on_acorr,
                         "3D-solve sample cells and rescale A in the dynamics to the real vane field"))
        r4.addWidget(btn("Clear correction", self.on_acorr_clear))
        grid.addLayout(r4)
        r5 = QHBoxLayout()
        self.stopbtn = btn("Stop", self.on_stop); self.stopbtn.setEnabled(False)
        r5.addWidget(self.stopbtn)
        r5.addWidget(btn("Export…", self.on_export, "Cell table CSV, vane profile CSV, design JSON"))
        r5.addWidget(btn("Save…", self.on_save)); r5.addWidget(btn("Load…", self.on_load))
        grid.addLayout(r5)
        v.addWidget(g)
        v.addStretch(1)

        scroll = QScrollArea(); scroll.setWidget(panel); scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)
        return scroll

    def _on_species(self, name):
        if name in ph.PRESETS:
            m, q = ph.PRESETS[name]
            self.mass.setValue(m); self.charge.setValue(q)

    def get_inputs(self) -> DesignInputs:
        corr = getattr(self, "_corr", ([], []))
        return DesignInputs(
            species_name=self.species.currentText(), mass_amu=self.mass.value(), charge=self.charge.value(),
            w_in_kev_u=self.w_in.value(), w_out_kev_u=self.w_out.value(), n_cells=self.ncells.value(),
            freq_mhz=self.freq.value(), voltage_kv=self.volt.value(), current_ma=self.current.value(),
            emit_n_rms_mm_mrad=self.emit.value(), dw_rel_in=self.dw.value(), bravery=self.brav.value(),
            rho_over_r0=self.rho.value(), m_cap=self.mcap.value(),
            a_corr_cells=list(corr[0]), a_corr_vals=list(corr[1]))

    def get_params(self) -> DesignParams:
        return DesignParams(r0_mm=self.r0.value(), phis_final_deg=self.phis.value(), n_rms=self.nrms.value(),
                            frac_shaper=self.fsh.value(), frac_buncher=self.fgb.value(),
                            phis_shaper_deg=self.phsh.value(), m_shaper=self.msh.value(),
                            p_buncher=self.pgb.value())

    def set_params(self, p: DesignParams):
        self.r0.setValue(p.r0_mm); self.phis.setValue(p.phis_final_deg); self.nrms.setValue(p.n_rms)
        self.fsh.setValue(p.frac_shaper); self.fgb.setValue(p.frac_buncher)
        self.phsh.setValue(p.phis_shaper_deg); self.msh.setValue(p.m_shaper); self.pgb.setValue(p.p_buncher)

    def get_track(self) -> TrackSettings:
        return TrackSettings(n_particles=self.npart.value(), steps_per_cell=self.steps.value(),
                             space_charge=self.sc.isChecked(), alpha_in=self.alpha.value(),
                             beta_in_m=self.betat.value() * 1e-3)

    def kappa(self):
        if self.res2d is not None and abs(self.res2d.rho / self.res2d.r0 - self.rho.value()) < 1e-6:
            return self.res2d.kappa
        return None

    # ------------------------------------------------------------- tabs
    def _build_tabs(self):
        self.summary = QTextBrowser()
        self.tabs.addTab(self.summary, "Summary")
        self.t_cells = PlotTab(); self.tabs.addTab(self.t_cells, "Cell parameters")
        self.t_vanes = PlotTab(); self.tabs.addTab(self.t_vanes, "Vanes")
        self.t_fields = PlotTab(); self.tabs.addTab(self.t_fields, "Fields")
        self.fcell = ispin(100, 1, 5000); self.fcell.setPrefix("cell ")
        self.fspan = ispin(6, 1, 200); self.fspan.setPrefix("show ")
        self.fspan.setSuffix(" cells")
        self.fcell.valueChanged.connect(self.plot_fields); self.fspan.valueChanged.connect(self.plot_fields)
        self.t_fields.extra.addWidget(QLabel("Field maps around")); self.t_fields.extra.addWidget(self.fcell)
        self.t_fields.extra.addWidget(self.fspan); self.t_fields.extra.addStretch(1)
        self.t_solve = PlotTab(); self.tabs.addTab(self.t_solve, "2D / 3D solver")
        self.t_beam = PlotTab(); self.tabs.addTab(self.t_beam, "Beam dynamics")
        self.t_phase = PlotTab(); self.tabs.addTab(self.t_phase, "Phase space")
        self.snap_combo = QComboBox(); self.snap_combo.currentIndexChanged.connect(self.plot_phase)
        self.t_phase.extra.addWidget(QLabel("Location")); self.t_phase.extra.addWidget(self.snap_combo)
        self.t_phase.extra.addStretch(1)
        self.table = QTableWidget(); self.tabs.addTab(self.table, "Cell table")
        opt = QWidget(); ol = QVBoxLayout(opt)
        self.t_opt = PlotTab(figsize=(8, 3)); ol.addWidget(self.t_opt, 2)
        self.optlog = QPlainTextEdit(); self.optlog.setReadOnly(True); ol.addWidget(self.optlog, 1)
        self.tabs.addTab(opt, "Optimizer")

    # ------------------------------------------------------------- background runs
    def run_bg(self, fn, on_done, label):
        """Run fn(worker) in a QThread.  All GUI updates go through bound slots of
        this window so Qt delivers them as queued calls in the GUI thread."""
        if self._thread is not None:
            QMessageBox.information(self, "Busy", "A calculation is already running.")
            return
        self._stop.clear()
        self._bg_label, self._bg_done = label, on_done
        self.status.setText(label); self.progress.setValue(0)
        self.stopbtn.setEnabled(True)
        th = QThread(self); wk = Worker(fn); wk.moveToThread(th)
        th.started.connect(wk.run)
        wk.progress.connect(self._bg_progress)
        wk.log.connect(self._bg_log)
        wk.done.connect(self._bg_ok)
        wk.failed.connect(self._bg_bad)
        self._thread, self._worker = th, wk
        th.start()

    def _bg_progress(self, f, m):
        self.progress.setValue(int(100 * f))
        self.status.setText(f"{self._bg_label}: {m}")

    def _bg_log(self, s):
        self.optlog.appendPlainText(s)

    def _bg_finish(self):
        th = self._thread
        if th is not None:
            th.quit(); th.wait()
        self._thread = None; self._worker = None
        self.stopbtn.setEnabled(False)

    def _bg_ok(self, res):
        self._bg_finish()
        self.progress.setValue(100)
        self.status.setText(f"{self._bg_label}: done")
        self._bg_done(res)

    def _bg_bad(self, tb):
        self._bg_finish()
        self.status.setText(f"{self._bg_label}: failed")
        QMessageBox.critical(self, "Error", tb[-3000:])

    def on_stop(self):
        self._stop.set()

    # ------------------------------------------------------------- actions
    def on_r0_guess(self):
        self.r0.setValue(initial_guess(self.get_inputs()).r0_mm)
        self.on_generate()

    def on_generate(self):
        try:
            self.design = generate(self.get_inputs(), self.get_params(), kappa=self.kappa())
        except Exception as e:
            QMessageBox.critical(self, "Design failed", str(e)); return
        self.track_result = None
        self.cell3d.setMaximum(self.design.n); self.fcell.setMaximum(self.design.n)
        if self.cell3d.value() > self.design.n:
            self.cell3d.setValue(self.design.n // 2)
        self.refresh_all()
        self.status.setText(f"Design: {self.design.n} cells, {self.design.length:.3f} m — {self.design.message}")

    def on_track(self):
        if self.design is None:
            self.on_generate()
        d = self.design; st = self.get_track(); stop = self._stop

        def job(w):
            return track(d, st, progress=lambda f: w.progress.emit(f, f"{int(100 * f)}%"), stop=stop.is_set)
        self.run_bg(job, self._tracked, "Tracking")

    def _tracked(self, r):
        self.track_result = r
        self.plot_beam(); self.fill_snapshots(); self.update_summary()
        self.tabs.setCurrentWidget(self.t_beam)

    def on_match(self):
        self.on_generate()
        d = self.design; st = self.get_track(); stop = self._stop

        def job(w):
            return match_input(d, st, progress=lambda f, m: w.progress.emit(f, m), stop=stop.is_set)

        def done(ab):
            self.alpha.setValue(ab[0]); self.betat.setValue(ab[1] * 1e3)
            self.status.setText(f"Matched: α={ab[0]:.3f}, β={ab[1] * 1e3:.2f} mm/mrad")
        self.run_bg(job, done, "Matching")

    def on_optimize(self):
        inp = self.get_inputs(); p0 = self.get_params(); st = self.get_track()
        method = self.method.currentText(); maxev = self.maxev.value(); domatch = self.optmatch.isChecked()
        stop = self._stop
        self.optlog.clear(); self.tabs.setCurrentIndex(self.tabs.count() - 1)

        def job(w):
            return optimize(inp, p0, st, method=method, max_evals=maxev, do_match=domatch,
                            progress=lambda f, m: w.progress.emit(f, m), stop=stop.is_set,
                            log=lambda s: w.log.emit(s))

        def done(res):
            p, st2, hist = res
            self.history = hist
            self.set_params(p)
            self.alpha.setValue(st2.alpha_in); self.betat.setValue(st2.beta_in_m * 1e3)
            self.on_generate(); self.plot_opt()
            self.optlog.appendPlainText("Applied best parameters. Run 'Track beam' for a full-resolution check.")
        self.run_bg(job, done, "Optimizing")

    def on_solve2d(self):
        r0 = self.r0.value() * 1e-3; rho = self.rho.value() * r0; V = self.volt.value() * 1e3

        def job(w):
            w.progress.emit(0.2, "solving")
            return fs.solve_2d(r0, rho, V, n_per_r0=90)

        def done(r):
            self.res2d = r
            self.on_generate(); self.plot_solver(); self.tabs.setCurrentWidget(self.t_solve)
        self.run_bg(job, done, "2D solve")

    def on_solve3d(self):
        if self.design is None:
            self.on_generate()
        d = self.design; c = self.cell3d.value() - 1

        def job(w):
            return fs.solve_cell_3d(d, c, progress=lambda f, m: w.progress.emit(f, m))

        def done(r):
            self.res3d = r; self.plot_solver(); self.tabs.setCurrentWidget(self.t_solve)
        self.run_bg(job, done, "3D cell solve")

    def on_acorr(self):
        self._corr = ([], [])
        self.on_generate()
        d = self.design

        def job(w):
            return fs.a_correction(d, progress=lambda f, m: w.progress.emit(f, m))

        def done(res):
            mean, cells, ratios = res
            self._corr = (cells, ratios)
            self.acorr_label.setText("3D A-correction: " + ", ".join(f"c{c + 1}:{r:.2f}" for c, r in zip(cells, ratios)))
            self.on_generate()
            self.status.setText(f"3D A-correction applied (mean {mean:.3f}); m_acc now {self.design.m_acc:.3f}")
        self.run_bg(job, done, "3D A-correction")

    def on_acorr_clear(self):
        self._corr = ([], [])
        self.acorr_label.setText("3D A-correction: off")
        self.on_generate()

    def on_export(self):
        if self.design is None:
            return
        base, _ = QFileDialog.getSaveFileName(self, "Export base name", "rfq_design", "All (*)")
        if not base:
            return
        base = base.rsplit(".", 1)[0] if base.endswith((".csv", ".json")) else base
        rows = self.design.table()
        with open(base + "_cells.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        z, xv, yv = profile(self.design, 40)
        with open(base + "_vane_profile.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["z_mm", "horizontal_tip_mm", "vertical_tip_mm"])
            for row in zip(z * 1e3, xv * 1e3, yv * 1e3):
                w.writerow([f"{v:.6f}" for v in row])
        out = self.design.to_dict()
        if self.track_result is not None:
            out["tracking"] = {k: float(v) for k, v in self.track_result.summary(self.design).items()}
        with open(base + "_design.json", "w") as fh:
            json.dump(out, fh, indent=2, default=float)
        self.status.setText(f"Exported {base}_cells.csv, _vane_profile.csv, _design.json")

    def on_save(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save project", "rfq_project.json", "JSON (*.json)")
        if not fn:
            return
        data = {"inputs": dataclasses.asdict(self.get_inputs()),
                "params": {k: v for k, v in dataclasses.asdict(self.get_params()).items()},
                "tracking": dataclasses.asdict(self.get_track())}
        with open(fn, "w") as fh:
            json.dump(data, fh, indent=2)

    def on_load(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load project", "", "JSON (*.json)")
        if not fn:
            return
        with open(fn) as fh:
            data = json.load(fh)
        i = data["inputs"]
        if i["species_name"] in ph.PRESETS or i["species_name"] == "Custom":
            self.species.setCurrentText(i["species_name"])
        self.mass.setValue(i["mass_amu"]); self.charge.setValue(i["charge"])
        self.w_in.setValue(i["w_in_kev_u"]); self.w_out.setValue(i["w_out_kev_u"])
        self.ncells.setValue(i["n_cells"]); self.freq.setValue(i["freq_mhz"]); self.volt.setValue(i["voltage_kv"])
        self.current.setValue(i["current_ma"]); self.emit.setValue(i["emit_n_rms_mm_mrad"])
        self.dw.setValue(i.get("dw_rel_in", 0)); self.brav.setValue(i["bravery"])
        self.rho.setValue(i["rho_over_r0"]); self.mcap.setValue(i.get("m_cap", 3.0))
        self._corr = (i.get("a_corr_cells", []), i.get("a_corr_vals", []))
        self.acorr_label.setText("3D A-correction: " + ("on" if self._corr[0] else "off"))
        self.set_params(DesignParams(**{k: v for k, v in data["params"].items() if k != "BOUNDS"}))
        t = data.get("tracking", {})
        if t:
            self.npart.setValue(t["n_particles"]); self.steps.setValue(t["steps_per_cell"])
            self.sc.setChecked(t["space_charge"]); self.alpha.setValue(t["alpha_in"])
            self.betat.setValue(t["beta_in_m"] * 1e3)
        self.on_generate()

    # ------------------------------------------------------------- plotting
    def refresh_all(self):
        self.plot_cells(); self.plot_vanes(); self.plot_fields(); self.fill_table()
        self.plot_beam(); self.plot_solver(); self.update_summary()

    def _shade_sections(self, ax, zfac=1.0):
        d = self.design
        for s in range(4):
            idx = np.nonzero(d.section == s)[0]
            if len(idx):
                ax.axvspan(d.z0[idx[0]] * zfac, (d.z0[idx[-1]] + d.L[idx[-1]]) * zfac,
                           color=SEC_COLORS[s], alpha=0.08, lw=0)

    def plot_cells(self):
        d = self.design; fig = self.t_cells.fig; fig.clear()
        if d is None:
            return
        z = (d.z0 + 0.5 * d.L)
        axs = fig.subplots(3, 2, sharex=True)
        mu = d.inputs.mass_amu
        ax = axs[0, 0]; ax.plot(z, d.w1 * 1e3 / mu, color="C0"); ax.set_ylabel("W [keV/u]")
        ax2 = ax.twinx(); ax2.plot(z, np.degrees(d.phis), color="C3"); ax2.set_ylabel("φs [deg]", color="C3")
        ax.set_title("Energy and synchronous phase")
        ax = axs[0, 1]; ax.plot(z, d.m, color="C2"); ax.set_ylabel("m"); ax.set_title("Modulation")
        ax = axs[1, 0]
        ax.plot(z, d.a * 1e3, label="a (min aperture)"); ax.plot(z, d.m * d.a * 1e3, label="m·a")
        ax.axhline(d.r0 * 1e3, color="k", ls=":", lw=1, label="r0")
        ax.set_ylabel("[mm]"); ax.set_ylim(0, max(3 * d.r0 * 1e3, 1)); ax.legend(fontsize=8); ax.set_title("Apertures")
        ax = axs[1, 1]
        ax.plot(z, np.degrees(d.sig_t0), label="σt0 transverse"); ax.plot(z, np.degrees(d.sig_l0), label="σl0 longitudinal")
        ax.set_ylabel("[deg/period]"); ax.legend(fontsize=8); ax.set_title("Zero-current phase advance")
        ax = axs[2, 0]; ax.plot(z, d.es_ratio, color="C4"); ax.axhline(d.inputs.bravery, color="r", ls="--", lw=1)
        ax.set_ylabel("E_s / E_Kilp"); ax.set_xlabel("z [m]"); ax.set_title("Peak surface field (bravery)")
        ax = axs[2, 1]; ax.plot(z, d.A, label="A (two-term)")
        if not np.allclose(d.A, d.A_eff):
            ax.plot(z, d.A_eff, label="A effective (3D-corrected)")
        ax.plot(z, d.L * 1e3 / max(d.L.max() * 1e3, 1e-9) * max(d.A.max(), 1e-3), ":", color="gray",
                label="cell length (scaled)")
        ax.set_ylabel("A"); ax.set_xlabel("z [m]"); ax.legend(fontsize=8); ax.set_title("Acceleration efficiency")
        for a_ in axs.flat:
            self._shade_sections(a_); a_.grid(alpha=0.3)
        self.t_cells.draw()

    def plot_vanes(self):
        d = self.design; fig = self.t_vanes.fig; fig.clear()
        if d is None:
            return
        z, xv, yv = profile(d, 24)
        gs = fig.add_gridspec(2, 3)
        ax = fig.add_subplot(gs[0, :])
        ax.plot(z * 1e3, xv * 1e3, color="C0", lw=0.8, label="horizontal vane tip (+V/2)")
        ax.plot(z * 1e3, -xv * 1e3, color="C0", lw=0.8)
        ax.plot(z * 1e3, yv * 1e3, color="C3", lw=0.8, label="vertical vane tip (−V/2)")
        ax.plot(z * 1e3, -yv * 1e3, color="C3", lw=0.8)
        self._shade_sections(ax, 1e3)
        ax.set_xlabel("z [mm]"); ax.set_ylabel("tip position [mm]")
        ax.set_ylim(-3 * d.r0 * 1e3, 3 * d.r0 * 1e3)
        ax.legend(fontsize=8, loc="upper right"); ax.set_title("Vane-tip modulation along the RFQ (zoom with the toolbar)")
        ax.grid(alpha=0.3)
        # zoom on the end of the RFQ (largest modulation)
        ax = fig.add_subplot(gs[1, :2])
        c1 = d.n - 1; c0 = max(0, d.n - 8)
        sel = (z >= d.z0[c0]) & (z <= d.z0[c1] + d.L[c1])
        ax.fill_between(z[sel] * 1e3, xv[sel] * 1e3, 3 * d.r0 * 1e3, color="C0", alpha=0.35)
        ax.fill_between(z[sel] * 1e3, -yv[sel] * 1e3, -3 * d.r0 * 1e3, color="C3", alpha=0.35)
        for i in range(c0, c1 + 1):
            ax.axvline(d.z0[i] * 1e3, color="gray", lw=0.5, ls=":")
        ax.set_ylim(-3 * d.r0 * 1e3, 3 * d.r0 * 1e3)
        ax.set_xlabel("z [mm]"); ax.set_ylabel("[mm]")
        ax.set_title("Last cells: horizontal vane (top, x) and vertical vane (bottom, y)")
        # cross section
        ax = fig.add_subplot(gs[1, 2]); ax.set_aspect("equal")
        rho = d.inputs.rho_over_r0 * d.r0
        th = np.linspace(0, 2 * np.pi, 200)
        i = d.n - 1
        R = 2.5 * d.r0 + rho
        for (cx, cy, col) in [(d.a[i] + rho, 0, "C0"), (-(d.a[i] + rho), 0, "C0"),
                              (0, d.m[i] * d.a[i] + rho, "C3"), (0, -(d.m[i] * d.a[i] + rho), "C3")]:
            ax.fill(cx + rho * np.cos(th), cy + rho * np.sin(th), color=col, alpha=0.5, lw=0)
            # vane body (half-width rho) out to the plot edge
            if cy == 0:
                x0 = cx; x1 = np.sign(cx) * 1.5 * R
                ax.fill([x0, x1, x1, x0], [-rho, -rho, rho, rho], color=col, alpha=0.5, lw=0)
            else:
                y0 = cy; y1 = np.sign(cy) * 1.5 * R
                ax.fill([-rho, -rho, rho, rho], [y0, y1, y1, y0], color=col, alpha=0.5, lw=0)
        ax.add_patch(matplotlib.patches.Circle((0, 0), d.r0, fill=False, ls=":", color="k"))
        ax.set_xlim(-R, R); ax.set_ylim(-R, R)
        ax.set_title(f"Cross-section at start of cell {i + 1}\n(x vane at a, y vane at m·a; dotted: r0)", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        self.t_vanes.draw()

    def plot_fields(self):
        d = self.design; fig = self.t_fields.fig; fig.clear()
        if d is None:
            return
        c = min(self.fcell.value(), d.n) - 1
        span = self.fspan.value()
        c0 = max(0, c - span // 2); c1 = min(d.n - 1, c0 + span - 1)
        axs = fig.subplots(2, 2)
        zz, xg, U = fs.two_term_map_longitudinal(d, c0, c1)
        ax = axs[0, 0]
        im = ax.contourf(zz * 1e3, xg * 1e3, U.T / 1e3, 41, cmap="RdBu_r")
        fig.colorbar(im, ax=ax, label="U [kV]")
        zp, xv, yv = profile(d, 30)
        sel = (zp >= d.z0[c0]) & (zp <= d.z0[c1] + d.L[c1])
        ax.plot(zp[sel] * 1e3, xv[sel] * 1e3, "k", lw=1); ax.plot(zp[sel] * 1e3, -xv[sel] * 1e3, "k", lw=1)
        ax.set_ylim(xg[0] * 1e3, xg[-1] * 1e3)
        ax.set_xlabel("z [mm]"); ax.set_ylabel("x [mm]"); ax.set_title(f"Potential, y = 0 plane, cells {c0 + 1}–{c1 + 1}")
        ax = axs[0, 1]
        zs, ez = [], []
        for i in range(c0, c1 + 1):
            zeta = np.linspace(0, d.L[i], 40)
            s = 1 if i % 2 == 0 else -1
            zs.append(d.z0[i] + zeta); ez.append(0.5 * d.inputs.V * d.A_eff[i] * s * d.k[i] * np.sin(d.k[i] * zeta))
        ax.plot(np.concatenate(zs) * 1e3, np.concatenate(ez) / 1e6)
        ax.set_xlabel("z [mm]"); ax.set_ylabel("Ez [MV/m] (peak, on axis)"); ax.set_title("On-axis accelerating field")
        ax.grid(alpha=0.3)
        for ax, frac, ttl in [(axs[1, 0], 0.0, "start"), (axs[1, 1], 0.5, "middle")]:
            g, Ut = fs.two_term_map_transverse(d, c, frac)
            im = ax.contourf(g * 1e3, g * 1e3, Ut / 1e3, 41, cmap="RdBu_r")
            ax.contour(g * 1e3, g * 1e3, Ut, levels=[-d.inputs.V / 2, d.inputs.V / 2], colors="k", linewidths=1.5, linestyles="solid")
            fig.colorbar(im, ax=ax, label="U [kV]")
            ax.set_aspect("equal"); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
            ax.set_title(f"Transverse potential, cell {c + 1} {ttl}\n(black: vane surfaces ±V/2)", fontsize=9)
        self.t_fields.draw()

    def plot_solver(self):
        fig = self.t_solve.fig; fig.clear()
        axs = fig.subplots(2, 3)
        r = self.res2d
        if r is not None:
            ax = axs[0, 0]
            im = ax.contourf(r.x * 1e3, r.y * 1e3, np.where(r.electrode, np.nan, r.U / 1e3), 41, cmap="RdBu_r")
            ax.contour(r.x * 1e3, r.y * 1e3, r.electrode.astype(float), levels=[0.5], colors="k")
            fig.colorbar(im, ax=ax, label="U [kV]"); ax.set_aspect("equal")
            ax.set_title("2D: potential (quadrant)", fontsize=9); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
            ax = axs[0, 1]
            im = ax.imshow(r.emag / 1e6, origin="lower", extent=[r.x[0] * 1e3, r.x[-1] * 1e3, r.y[0] * 1e3, r.y[-1] * 1e3],
                           cmap="inferno")
            fig.colorbar(im, ax=ax, label="|E| [MV/m]")
            ax.set_title(f"2D: |E|, κ = {r.kappa:.3f}, E_max = {r.e_max / 1e6:.2f} MV/m", fontsize=9)
            ax = axs[0, 2]; ax.axis("off")
            ek = ph.kilpatrick_field(self.freq.value() * 1e6)
            mp = r.multipoles
            txt = (f"r0 = {r.r0 * 1e3:.3f} mm, ρ = {r.rho * 1e3:.3f} mm\n"
                   f"κ = E_max r0/V = {r.kappa:.3f}\n"
                   f"peak at {mp['peak_angle_deg']:.0f}° from the axis line\n"
                   f"E_max = {r.e_max / 1e6:.2f} MV/m = {r.e_max / ek:.2f} × Kilpatrick\n\n"
                   f"Multipoles (U = V/2 Σ A0n (r/r0)^2n cos 2nθ):\n"
                   f"  A01 (quad)   = {mp['A01']:.4f}\n  A03 (12-pole) = {mp['A03']:.4f}\n"
                   f"  A05 (20-pole) = {mp['A05']:.4f}\n\n"
                   f"κ is now used for the E_s estimates.")
            ax.text(0, 1, txt, va="top", family="monospace", fontsize=9)
        else:
            axs[0, 0].text(0.5, 0.5, "Run '2D vane-tip solve'", ha="center"); [a.axis("off") for a in axs[0]]
        r3 = self.res3d
        if r3 is not None:
            ax = axs[1, 0]
            Uxz = np.where(r3.electrode[:, 0, :], np.nan, r3.U[:, 0, :])
            im = ax.contourf(r3.z * 1e3, r3.x * 1e3, Uxz.T / 1e3, 41, cmap="RdBu_r")
            fig.colorbar(im, ax=ax, label="U [kV]")
            ax.set_title(f"3D cell {r3.cell + 1}: potential, y=0 plane", fontsize=9)
            ax.set_xlabel("z [mm]"); ax.set_ylabel("x [mm]")
            ax = axs[1, 1]
            ax.plot(r3.z * 1e3, r3.ez_axis_3d / 1e6, label="3D solve")
            ax.plot(r3.z * 1e3, r3.ez_axis_two_term / 1e6, "--", label="two-term")
            ax.set_xlabel("z [mm]"); ax.set_ylabel("Ez [MV/m]"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
            ax.set_title("On-axis Ez (peak RF amplitude)", fontsize=9)
            ax = axs[1, 2]; ax.axis("off")
            txt = (f"Cell {r3.cell + 1}: a={r3.a * 1e3:.3f} mm, m={r3.m:.3f}, L={r3.L * 1e3:.2f} mm\n"
                   f"grid {r3.info['grid']}, h={r3.info['h_mm']:.3f} mm\n\n"
                   f"A  two-term = {r3.A_two_term:.4f}\nA  3D       = {r3.A_3d:.4f}"
                   f"  (ratio {r3.A_3d / max(r3.A_two_term, 1e-12):.3f})\n"
                   f"X  two-term = {r3.X_two_term:.4f}\nX  3D       = {r3.X_3d:.4f}\n\n"
                   f"E_max (grid) = {r3.e_max / 1e6:.2f} MV/m\n"
                   f"design estimate = {r3.info['Es_two_term_estimate_MV_m']:.2f} MV/m")
            ax.text(0, 1, txt, va="top", family="monospace", fontsize=9)
        else:
            axs[1, 0].text(0.5, 0.5, "Run '3D cell solve'", ha="center"); [a.axis("off") for a in axs[1]]
        self.t_solve.draw()

    def plot_beam(self):
        fig = self.t_beam.fig; fig.clear()
        r = self.track_result; d = self.design
        if r is None or d is None:
            ax = fig.add_subplot(); ax.axis("off")
            ax.text(0.5, 0.5, "Run 'Track beam'", ha="center"); self.t_beam.draw(); return
        axs = fig.subplots(3, 1, sharex=True)
        z = r.z_cell_end
        zp, xv, yv = profile(d, 12)
        ax = axs[0]
        ax.plot(zp, xv * 1e3, color="C0", lw=0.6, alpha=0.6, label="x vane tip")
        ax.plot(zp, -yv * 1e3, color="C3", lw=0.6, alpha=0.6, label="y vane tip (shown negative)")
        ax.plot(z, r.x_max * 1e3, color="C0", ls="--", lw=1, label="x max")
        ax.plot(z, -r.y_max * 1e3, color="C3", ls="--", lw=1, label="y max")
        ax.plot(z, 2 * r.x_rms * 1e3, color="C0", lw=1.5, label="2σx")
        ax.plot(z, -2 * r.y_rms * 1e3, color="C3", lw=1.5, label="2σy")
        ax.set_ylabel("[mm]"); ax.set_ylim(-2.5 * d.r0 * 1e3, 2.5 * d.r0 * 1e3)
        ax.legend(fontsize=7, ncol=3, loc="upper right"); ax.set_title("Beam envelopes")
        ax = axs[1]
        ax.plot(z, 100 * r.transmission, label="transmission")
        ax.axhline(100 * r.accelerated_frac, color="C2", ls="--", label=f"accelerated at exit ({100 * r.accelerated_frac:.1f}%)")
        ax.set_ylabel("[%]"); ax.set_ylim(0, 102); ax.legend(fontsize=8)
        ax2 = ax.twinx(); ax2.plot(z, r.phi_rms, color="C1", lw=1); ax2.set_ylabel("φ rms [deg]", color="C1")
        ax = axs[2]
        ax.plot(z, r.emit_x_n * 1e6, label="εx,n rms"); ax.plot(z, r.emit_y_n * 1e6, label="εy,n rms")
        ax.set_ylabel("[mm·mrad]"); ax.set_xlabel("z [m]"); ax.legend(fontsize=8)
        ax2 = ax.twinx(); ax2.plot(z, r.phi_ref_err, color="gray", lw=0.8)
        ax2.set_ylabel("ref. phase − design [deg]", color="gray")
        for a_ in axs:
            self._shade_sections(a_); a_.grid(alpha=0.3)
        self.t_beam.draw()

    def fill_snapshots(self):
        self.snap_combo.blockSignals(True); self.snap_combo.clear()
        r = self.track_result
        if r is not None:
            for k in sorted(r.snapshots):
                self.snap_combo.addItem(f"after cell {k}" if k else "entrance", k)
            self.snap_combo.setCurrentIndex(self.snap_combo.count() - 1)
        self.snap_combo.blockSignals(False)
        self.plot_phase()

    def plot_phase(self):
        fig = self.t_phase.fig; fig.clear()
        r = self.track_result
        if r is None or self.snap_combo.count() == 0:
            self.t_phase.draw(); return
        s = r.snapshots[self.snap_combo.currentData()]
        mu = self.design.inputs.mass_amu
        acc = s.get("accelerated", np.ones_like(s["x"], bool))
        axs = fig.subplots(2, 2)
        kw = dict(s=2, alpha=0.6, lw=0)
        for ax, (u, v, xl, yl, fx, fy) in zip(axs.flat, [
                ("x", "xp", "x [mm]", "x' [mrad]", 1e3, 1e3),
                ("y", "yp", "y [mm]", "y' [mrad]", 1e3, 1e3),
                ("dphi_deg", "w", "Δφ [deg]", "W [keV/u]", 1, 1e3 / mu),
                ("x", "y", "x [mm]", "y [mm]", 1e3, 1e3)]):
            ax.scatter(s[u][~acc] * fx, s[v][~acc] * fy, color="C3", label="not accelerated", **kw)
            ax.scatter(s[u][acc] * fx, s[v][acc] * fy, color="C0", label="accelerated", **kw)
            ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=0.3)
        axs[0, 0].legend(fontsize=8, markerscale=4)
        fig.suptitle(f"Phase space at z = {s['z']:.3f} m  ({len(s['x'])} particles)")
        self.t_phase.draw()

    def fill_table(self):
        d = self.design
        if d is None:
            return
        rows = d.table()
        keys = list(rows[0].keys())
        self.table.setRowCount(len(rows)); self.table.setColumnCount(len(keys))
        self.table.setHorizontalHeaderLabels(keys)
        for i, row in enumerate(rows):
            for j, k in enumerate(keys):
                v = row[k]
                txt = f"{v:.5g}" if isinstance(v, float) else str(v)
                self.table.setItem(i, j, QTableWidgetItem(txt))
        self.table.resizeColumnsToContents()

    def plot_opt(self):
        fig = self.t_opt.fig; fig.clear()
        if not self.history:
            return
        ax = fig.add_subplot()
        n = [h[0] for h in self.history]; J = np.array([h[1] for h in self.history])
        acc = [100 * h[2].get("accelerated", np.nan) for h in self.history]
        ax.plot(n, np.minimum.accumulate(J), label="best objective J")
        ax.plot(n, J, ".", ms=3, alpha=0.4, label="J per evaluation")
        ax.set_xlabel("evaluation"); ax.set_ylabel("J"); ax.set_ylim(min(J.min(), -1) - 0.05, 1.0)
        ax2 = ax.twinx(); ax2.plot(n, acc, ".", color="C2", ms=3, alpha=0.5); ax2.set_ylabel("accelerated [%]", color="C2")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        self.t_opt.draw()

    def update_summary(self):
        d = self.design
        if d is None:
            return
        s = d.summary()
        fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
        rows = "".join(f"<tr><td>{k}</td><td><b>{fmt(v)}</b></td></tr>" for k, v in s.items() if k != "message")
        col = "#2e7d32" if d.feasible and s["bravery_max"] <= d.inputs.bravery + 1e-6 else "#c62828"
        warn = []
        if s["bravery_max"] > d.inputs.bravery + 1e-6:
            warn.append(f"Peak surface field {s['bravery_max']:.2f}× Kilpatrick exceeds the limit "
                        f"{d.inputs.bravery:.2f}×: increase r0 or ρ/r0, or lower V.")
        sig = s["sigma_t0_acc_deg"]
        if np.isfinite(sig) and sig < 20:
            warn.append(f"Transverse focusing is weak (σt0 ≈ {sig:.0f}°/period; 30–50° is typical): "
                        "lower r0 (if the field limit allows), raise frequency, or use a higher charge state.")
        html = f"<h2>RFQ design</h2><p style='color:{col}'><b>{s['message']}</b></p>"
        html += "".join(f"<p style='color:#c62828'>⚠ {w}</p>" for w in warn)
        html += f"<table cellspacing=4>{rows}</table>"
        nsec = [int((d.section == i).sum()) for i in range(4)]
        html += "<p>Sections: " + ", ".join(f"{SECTION_NAMES[i]} {nsec[i]} cells" for i in range(4)) + "</p>"
        if self.track_result is not None:
            ts = self.track_result.summary(d)
            html += "<h3>Beam tracking</h3><table cellspacing=4>" + "".join(
                f"<tr><td>{k}</td><td><b>{v:.4g}</b></td></tr>" for k, v in ts.items()) + "</table>"
        html += ASSUMPTIONS
        self.summary.setHtml(html)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
