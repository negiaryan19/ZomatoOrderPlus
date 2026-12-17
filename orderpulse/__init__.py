"""OrderPulse: Delivery Risk Intelligence & Autonomous Order-Resolution Agent."""

import os
import platform

# Prevent HuggingFace tokenizer deadlocks across worker threads on Linux/macOS
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Prevent OpenMP thread-pool collisions between PyTorch, LightGBM, and FAISS on macOS arm64.
if platform.system() == "Darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

__version__ = "0.1.0"
