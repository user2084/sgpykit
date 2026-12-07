"""One-off benchmark check: threaded umbridge server + sgpykit parallel."""
import subprocess
import sys
import time

import numpy as np
import umbridge

sys.path.insert(0, "..")   # locate sgpykit like the notebook does
import sgpykit as sg
from umbridge_testmodel import TestModelDelayVectorized

URL = "http://localhost:4240"


def bench():
    proc = subprocess.Popen([sys.executable, "umbridge_testmodel.py"])
    time.sleep(2)
    try:
        _run()
    finally:
        proc.terminate()


def _run():
    print(umbridge.supported_models(URL))
    f = TestModelDelayVectorized(URL, "forward")

    S, Sr, C = sg.create_sparse_grid_quick_preset(1, 3)
    n = Sr.knots.shape[1]
    print(f"{n} grid points")

    t0 = time.perf_counter()
    res_serial = sg.evaluate_on_sparse_grid(f, Sr)
    t_serial = time.perf_counter() - t0

    with sg.ParallelContext(backend="thread", max_workers=4, min_workload_size=2) as ctx:
        t0 = time.perf_counter()
        res_thread = sg.evaluate_on_sparse_grid(f, Sr, parallel_ctx=ctx)
        t_thread = time.perf_counter() - t0

    with sg.ParallelContext(backend="process", max_workers=4, min_workload_size=2) as ctx:
        t0 = time.perf_counter()
        res_proc = sg.evaluate_on_sparse_grid(f, Sr, parallel_ctx=ctx)
        t_proc = time.perf_counter() - t0

    assert np.allclose(res_serial.evals, res_thread.evals)
    assert np.allclose(res_serial.evals, res_proc.evals)
    print(f"serial:  {t_serial:.2f} s")
    print(f"thread:  {t_thread:.2f} s  (speedup {t_serial/t_thread:.2f})")
    print(f"process: {t_proc:.2f} s  (speedup {t_serial/t_proc:.2f})")
if __name__ == "__main__":
    bench()
