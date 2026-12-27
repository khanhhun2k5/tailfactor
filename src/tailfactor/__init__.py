import hashlib
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

SOURCE = Path(__file__).resolve().parents[1]
compiled = [SOURCE / "tailfactor" / "kernels.py", SOURCE / "tailfactor" / "fast.py", SOURCE / "experiments" / "e4_real_factor.py"]
fingerprint = hashlib.sha256(b"".join(path.read_bytes() for path in compiled)).hexdigest()[:16]
os.environ["NUMBA_CACHE_DIR"] = str(Path.home() / ".cache" / "tailfactor" / f"numba_{fingerprint}")
