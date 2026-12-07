"""UM-Bridge testmodel with an artificial delay (0.1 s per evaluation).

- Server side: TestModelDelay uses UM-Bridge's native list-of-lists signature
  (serve_models calls the model with list-of-lists parameters — do NOT wrap
  the server model in the vectorized interface).
- Client side: TestModelDelayVectorized turns the HTTP model into the
  vectorized f that sgpykit's evaluate_on_sparse_grid expects (an (N, n_points)
  matrix in, an (s, n_points) array out). It lives in this module file (not a
  notebook cell) because it must be picklable: Python >= 3.14 multiprocessing
  uses the ForkServer start method, which re-imports __main__ in each worker,
  where notebook-cell classes do not exist.
"""

import time

import numpy as np
import umbridge


class TestModelDelay(umbridge.Model):

    def __init__(self):
        super().__init__("forward")

    def get_input_sizes(self, config):
        return [1]

    def get_output_sizes(self, config):
        return [1]

    def __call__(self, parameters, config={}):
        time.sleep(0.1)

        posterior = 2*parameters[0][0]
        return [[posterior]]

    def supports_evaluate(self):
        return True

    def gradient(self, out_wrt, in_wrt, parameters, sens, config):
        return [2*sens[0]]

    def supports_gradient(self):
        return True


class TestModelDelayVectorized:
    """Client-side vectorized wrapper around the delayed testmodel.

    Converts the (N, n_points) matrix expected by sgpykit into one UM-Bridge
    call per column. Picklable and lazily connecting, so it works both
    serially and inside sgpykit's ParallelContext(backend='process') worker
    processes.
    """

    def __init__(self, url, model_name="forward"):
        self.url = url
        self.model_name = model_name
        self._model = None           # created lazily, NOT pickled

    def __getstate__(self):
        # never pickle the live HTTP connection
        state = self.__dict__.copy()
        state["_model"] = None
        return state

    def __call__(self, pts):
        if self._model is None:
            self._model = umbridge.HTTPModel(self.url, self.model_name)
        return np.array(
            [self._model([list(p)])[0] for p in pts.T]
        ).T


if __name__ == "__main__":
    # only start the server when run as a script, NOT on import
    testmodel = TestModelDelay()
    # max_workers > 1 is the key to server-side concurrency: umbridge's
    # serve_models dispatches model evaluations to a ThreadPoolExecutor that
    # defaults to max_workers=1, i.e. requests are handled one at a time and
    # any client-side parallelisation (sgpykit's ParallelContext) is
    # serialised by the server. With max_workers=4 up to 4 evaluations run
    # concurrently (our model only sleeps, so threads are enough; a CPU-bound
    # model would need several server *processes* instead).
    umbridge.serve_models([testmodel], 4240, max_workers=4)
