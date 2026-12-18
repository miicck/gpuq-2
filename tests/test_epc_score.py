from gpuq.epc_score import band_metrics, peak_memory_gib


def test_band_metrics_reads_final_row(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text(
        "step,epoch,time,lr,train_loss,train_w1,val_loss,val_w1,val_w1_fermi,train_sps,"
        "val_band_mae,val_band_rmse,val_epc_loss\n"
        "10,0.5,100,1e-4,1,1,0.5,0.6,2,100,0.4,0.5,0.2\n"
        "20,2.0,400,0,1,1,0.07,0.29,1.1,100,0.24,0.32,0.15\n"
    )
    m = band_metrics(str(log))
    assert m["val_loss"] == 0.07 and m["val_band_mae"] == 0.24 and m["step"] == 20
    assert m["time_per_epoch_s"] == 200


def test_peak_memory(tmp_path):
    out = tmp_path / "run.out"
    out.write_text("step 1 peak 15.4GiB S<floor\nstep 2 peak 16.8GiB S<floor\nval: loss 0.07\n")
    assert peak_memory_gib(str(out)) == 16.8
    assert peak_memory_gib(str(tmp_path / "missing.out")) is None
