import os
import subprocess
import sys

import numpy as np
import pytest

from gpuq.plot_training import BatchLogReader, rolling

HEADER = "structures,is_training,loss,w1,w1_fermi,lr,time\n"


def test_reader_is_incremental_and_waits_for_whole_lines(tmp_path):
    path = tmp_path / "batches.csv"
    path.write_text(HEADER + "10,1,2.0,1.0,3.0,1e-4,1.0\n20,1,1.8,0.9,2.9,1e-4,2.0\n5,0,1.5")
    r = BatchLogReader(str(path))
    assert r.read()
    x, y = r.curve(True, "w1")
    assert x.tolist() == [10, 30] and y.tolist() == [1.0, 0.9]
    assert r.curve(False, "w1")[0].size == 0  # the partial validation line is not read yet
    with open(path, "a") as f:
        f.write(",0.7,2.5,1e-4,9.0\n10,1,1.7,0.8,2.8,1e-4,10.0\n")
    assert r.read()
    xv, yv = r.curve(False, "w1")
    assert xv.tolist() == [30] and yv.tolist() == [0.7]  # at the structures seen so far
    x, _ = r.curve(True, "w1")
    assert x.tolist() == [10, 30, 40]
    _, sps = r.curve(True, "sps")
    assert np.allclose(sps, [10.0, 20.0, 10.0])  # validation time is not counted
    assert not r.read()  # nothing new


def test_reader_handles_missing_file(tmp_path):
    assert not BatchLogReader(str(tmp_path / "nope.csv")).read()


def test_rolling_mean_and_median():
    y = np.array([1.0, 2.0, 3.0, 10.0])
    assert np.allclose(rolling(y, 2), [1.0, 1.5, 2.5, 6.5])
    assert np.allclose(rolling(y, 3, "median"), [1.0, 1.5, 2.0, 3.0])
    assert rolling(y, 1) is y


def test_save_renders_an_image_offscreen(tmp_path):
    pytest.importorskip("pyqtgraph")
    run = tmp_path / "run"
    run.mkdir()
    rows = [f"{8},1,{2 - i / 100},{1 - i / 200},{2.5},1e-4,{i}" for i in range(100)]
    (run / "batches.csv").write_text(HEADER + "\n".join(rows) + "\n64,0,1.0,0.5,2.0,1e-4,101\n")
    out = tmp_path / "plot.png"
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    cmd = [sys.executable, "-m", "gpuq.plot_training", str(run), "--save", str(out)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert out.exists() and out.stat().st_size > 1000


def test_y_limits_start_at_zero_unless_log():
    from gpuq.plot_training import y_limits

    y = np.array([2.0, 3.0, 4.0, 100.0])
    lo, hi = y_limits(y, 50, log=False, padding=0)
    assert lo == 0.0 and hi == 3.5
    lo, hi = y_limits(y, 100, log=True, padding=0)
    assert np.isclose(lo, np.log10(2.0)) and np.isclose(hi, 2.0)  # log axis can't show 0
    assert y_limits(np.array([]), 99, log=False) is None


def test_reader_reads_band_columns_and_fills_nan_for_old_logs(tmp_path):
    new = tmp_path / "new.csv"
    new.write_text(
        "structures,is_training,loss,w1,w1_fermi,band_mae,band_rmse,lr,time\n"
        "10,1,2.0,1.0,3.0,0.5,0.7,1e-4,1.0\n"
    )
    r = BatchLogReader(str(new))
    assert r.read()
    assert r.curve(True, "band_mae")[1].tolist() == [0.5]
    assert r.curve(True, "band_rmse")[1].tolist() == [0.7]
    old = tmp_path / "old.csv"
    old.write_text(HEADER + "10,1,2.0,1.0,3.0,1e-4,1.0\n")
    r = BatchLogReader(str(old))
    assert r.read()
    assert len(r.curve(True, "band_mae")[1]) == 0  # nothing to draw


def test_reader_skips_steps_without_an_epc_term(tmp_path):
    path = tmp_path / "b.csv"
    path.write_text(
        "structures,is_training,loss,w1,w1_fermi,band_mae,band_rmse,lr,epc_loss,time\n"
        "10,1,2.0,1.0,3.0,0.5,0.7,1e-4,0.3,1.0\n"
        "10,1,2.0,1.0,3.0,0.5,0.7,1e-4,nan,2.0\n"
        "10,1,2.0,1.0,3.0,0.5,0.7,1e-4,0.2,3.0\n"
    )
    r = BatchLogReader(str(path))
    assert r.read()
    x, y = r.curve(True, "epc_loss")
    assert x.tolist() == [10, 30] and y.tolist() == [0.3, 0.2]
    assert len(r.curve(True, "loss")[1]) == 3


def test_view_is_kept_on_refresh_without_autoscale(tmp_path, monkeypatch):
    pytest.importorskip("pyqtgraph")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from gpuq.plot_training import Window

    path = tmp_path / "batches.csv"
    rows = [f"8,1,{2 - i / 100},{1 - i / 200},2.5,1e-4,{i}" for i in range(100)]
    path.write_text(HEADER + "\n".join(rows) + "\n")
    reader = BatchLogReader(str(path))
    reader.read()
    win = Window(reader, "test")
    win.widget.show()  # pyqtgraph only auto-ranges a visible view
    win.render()
    win.autoscale.setChecked(False)
    win.plot.setXRange(100, 200, padding=0)
    win.plot.setYRange(0.3, 0.4, padding=0)
    with open(path, "a") as f:  # more data arrives, the plot refreshes
        f.write("\n".join(f"8,1,1.0,{5 + i},2.5,1e-4,{100 + i}" for i in range(50)) + "\n")
    reader.read()
    win.render()
    win.app.processEvents()
    (x0, x1), (y0, y1) = win.plot.viewRange()
    assert np.allclose([x0, x1, y0, y1], [100, 200, 0.3, 0.4])
    win.autoscale.setChecked(True)  # autoscale back on: the view follows the data again
    win.app.processEvents()  # pyqtgraph applies auto-ranging lazily
    (x0, x1), (y0, y1) = win.plot.viewRange()
    assert y0 <= 0 and y1 > 5 and x1 > 1000
