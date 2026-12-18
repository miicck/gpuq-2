"""gpuq-plot-training: live plot of a training run's per-batch log (batches.csv)."""

import argparse
import io
import os

import numpy as np

from gpuq.train import BATCH_LOG

METRICS = {
    "w1": "W1 (eV/state)",
    "w1_fermi": "|ΔN| integral, E_F ± 1 eV",
    "band_mae": "band-matched MAE (eV)",
    "band_rmse": "band-matched RMSE (eV)",
    "loss": "training loss",
    "epc_loss": "EPC loss (log lambda)",
    "lr": "learning rate",
    "sps": "throughput (structures/s)",
}


def y_limits(y: np.ndarray, percentile: float, log: bool, padding: float = 0.05):
    """Autoscale y limits: from 0 (or the lowest value on a log axis, where 0 can't be
    shown) up to a percentile, padded above only. None means autorange everything."""
    if log:
        y = np.log10(y[y > 0])
    if len(y) == 0:
        return None
    hi = float(np.percentile(y, percentile))
    lo = float(np.min(y)) if log else min(0.0, float(np.min(y)))
    if hi <= lo:
        return None
    return lo, hi + padding * (hi - lo)


class BatchLogReader:
    """
    Incremental reader of a batches.csv written by gpuq-train.

    The file is append-only, so each refresh parses only the bytes added since the last one, up to
    the last complete line. x is the number of training structures seen: training rows advance
    it by their batch size; validation rows sit at the current value.
    """

    def __init__(self, path: str):
        self.path = path
        self._offset = 0
        self._columns: list[str] | None = None
        self._seen = 0.0
        self._last_time = 0.0
        self.data = {flag: {"x": [], **{m: [] for m in METRICS}} for flag in (True, False)}

    def read(self) -> bool:
        """Parse newly appended lines; returns whether there were any."""
        if not os.path.exists(self.path):
            return False
        with open(self.path, "rb") as f:
            f.seek(self._offset)
            new = f.read()
        end = new.rfind(b"\n") + 1
        if end == 0:
            return False
        self._offset += end
        lines = new[:end].decode().splitlines()
        if self._columns is None:
            self._columns = lines.pop(0).strip().split(",")
        if not lines:
            return False
        rows = np.loadtxt(io.StringIO("\n".join(lines)), delimiter=",", ndmin=2)
        col = {c: rows[:, i] for i, c in enumerate(self._columns)}
        for r in range(len(rows)):
            n, train, t = col["structures"][r], col["is_training"][r] == 1, col["time"][r]
            d = self.data[train]
            if train:
                self._seen += n
                d["sps"].append(n / max(t - self._last_time, 1e-6))
                self._last_time = t
            else:
                d["sps"].append(np.nan)
                self._last_time = t  # don't count validation time against throughput
            d["x"].append(self._seen)
            for m in METRICS:
                if m != "sps":  # logs from before a column existed: NaN
                    d[m].append(col[m][r] if m in col else np.nan)
        return True

    def curve(self, training: bool, metric: str) -> tuple[np.ndarray, np.ndarray]:
        d = self.data[training]
        x, y = np.asarray(d["x"], dtype=float), np.asarray(d[metric], dtype=float)
        ok = ~np.isnan(y)  # e.g. steps without an EPC term
        return x[ok], y[ok]


def rolling(y: np.ndarray, n: int, statistic: str = "mean") -> np.ndarray:
    """Trailing rolling mean or median over n points (shorter at the start)."""
    if n <= 1 or len(y) == 0:
        return y
    if statistic == "median":
        pad = np.concatenate([np.full(n - 1, np.nan), y])
        win = np.lib.stride_tricks.sliding_window_view(pad, n)
        return np.nanmedian(win, axis=1)
    c = np.cumsum(np.insert(np.nan_to_num(y), 0, 0.0))
    k = np.arange(1, len(y) + 1)
    lo = np.maximum(k - n, 0)
    return (c[k] - c[lo]) / (k - lo)


class Window:
    """A pyqtgraph window: metric, smoothing and range controls above one plot."""

    def __init__(self, reader: BatchLogReader, title: str):
        import pyqtgraph as pg

        self.pg, self.reader = pg, reader
        self.app = pg.mkQApp(title)
        w = pg.QtWidgets
        self.widget = w.QWidget()
        self.widget.setWindowTitle(title)
        layout = w.QVBoxLayout(self.widget)
        controls = w.QHBoxLayout()
        layout.addLayout(controls)

        self.metric = w.QComboBox()
        for key, label in METRICS.items():
            self.metric.addItem(label, key)
        controls.addWidget(self.metric)
        controls.addWidget(w.QLabel("Rolling average:"))
        self.window = w.QComboBox()
        self.window.addItems(["1", "10", "100", "1000", "10000"])
        self.window.setCurrentText("100")
        controls.addWidget(self.window)
        self.statistic = w.QComboBox()
        self.statistic.addItems(["mean", "median"])
        controls.addWidget(self.statistic)
        controls.addWidget(w.QLabel("Last N structures:"))
        self.last_n = w.QLineEdit()
        self.last_n.setPlaceholderText("all")
        self.last_n.setValidator(pg.QtGui.QIntValidator(1, 2**31 - 1))
        self.last_n.setFixedWidth(100)
        controls.addWidget(self.last_n)
        self.autoscale = w.QCheckBox("Autoscale to percentile")
        self.autoscale.setChecked(True)
        controls.addWidget(self.autoscale)
        self.percentile = w.QLineEdit("99")
        self.percentile.setValidator(pg.QtGui.QDoubleValidator(0.0, 100.0, 3))
        self.percentile.setFixedWidth(50)
        controls.addWidget(self.percentile)
        self.log_y = w.QCheckBox("Log y")
        controls.addWidget(self.log_y)
        controls.addStretch()

        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "training structures seen")
        self.plot.addLegend()
        layout.addWidget(self.plot)
        self.train = self.plot.plot(pen=pg.mkPen((214, 39, 40), width=2), name="training")
        self.val = self.plot.plot(
            pen=pg.mkPen((31, 119, 180), width=2),
            symbol="o",
            symbolSize=6,
            symbolBrush=(31, 119, 180),
            name="validation",
        )
        # Without autoscale the view is left where it is (zoom/pan survive refreshes), except
        # that a new metric or y scale is fitted once, as the old view no longer applies.
        self.metric.currentIndexChanged.connect(self._refit)
        self.log_y.stateChanged.connect(self._refit)
        for c in (self.window, self.statistic):
            c.currentIndexChanged.connect(self.render)
        for c in (self.last_n, self.percentile):
            c.editingFinished.connect(self.render)
        self.autoscale.stateChanged.connect(self._autoscale_toggled)
        self.widget.resize(1200, 650)

    def render(self, *_):
        metric = self.metric.currentData()
        self.plot.setLabel("left", METRICS[metric])
        self.plot.setLogMode(y=self.log_y.isChecked())
        x, y = self.reader.curve(True, metric)
        xv, yv = self.reader.curve(False, metric)
        if self.last_n.text() and len(x):
            start = x[-1] - int(self.last_n.text())
            keep, keep_v = x >= start, xv >= start
            x, y, xv, yv = x[keep], y[keep], xv[keep_v], yv[keep_v]
        ys = rolling(y, int(self.window.currentText()), self.statistic.currentText())
        ok, okv = np.isfinite(y), np.isfinite(yv)
        self.train.setData(x[ok], ys[ok])
        self.val.setData(xv[okv], yv[okv])
        if not self.autoscale.isChecked():
            return
        self.plot.enableAutoRange(x=True)
        lo_hi = self._y_range(np.concatenate([ys[ok], yv[okv]]))
        if lo_hi is None:
            self.plot.enableAutoRange(y=True)
        else:
            self.plot.setYRange(*lo_hi, padding=0)

    def _autoscale_toggled(self, *_):
        if not self.autoscale.isChecked():
            self.plot.disableAutoRange()  # keep the current view
        self.render()

    def _refit(self, *_):
        self.render()
        if not self.autoscale.isChecked():
            self.plot.autoRange()  # one-off fit; refreshes then leave it alone

    def _y_range(self, y: np.ndarray):
        try:
            q = float(self.percentile.text())
        except ValueError:
            q = 99.0
        return y_limits(y, q, self.log_y.isChecked())

    def save(self, filename: str):
        from pyqtgraph.exporters import ImageExporter

        self.widget.show()
        self.app.processEvents()
        ImageExporter(self.plot.plotItem).export(filename)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", help=f"run directory (or path to its {BATCH_LOG})")
    p.add_argument("--refresh", type=float, default=10.0, help="seconds between re-reads")
    p.add_argument(
        "--save", default=None, help="render once to this image file and exit (no display needed)"
    )
    a = p.parse_args()
    path = a.run if a.run.endswith(".csv") else os.path.join(a.run, BATCH_LOG)
    if a.save:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    reader = BatchLogReader(path)
    reader.read()
    win = Window(reader, f"gpuq training: {os.path.abspath(path)}")
    win.render()
    if a.save:
        win.save(a.save)
        print(f"Wrote {a.save}")
        return

    win.widget.show()
    timer = win.pg.QtCore.QTimer()
    timer.timeout.connect(lambda: reader.read() and win.render())
    timer.start(int(a.refresh * 1000))
    win.app.exec()


if __name__ == "__main__":
    main()
