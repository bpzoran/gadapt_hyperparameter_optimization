"""
Hyperparameter optimization of GAdapt (diversity mutation) over a suite of benchmark functions.

Every evaluation of a configuration is made of many independent single-threaded GAdapt runs that are distributed over worker
processes, so the BLAS libraries are limited to one thread per process. This has to happen before numpy is imported.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

__version__ = "0.1.0"
