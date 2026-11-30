# ============================================================================
# file: serving/__init__.py
# Description: Serving module providing inference service, scheduler, and FastAPI app.
# ============================================================================

from lsmp.serving.inference_service import InferenceService
from lsmp.serving.scheduler import InferenceScheduler

try:
    from lsmp.serving.lsmp_writer_service import app
except ImportError:
    app = None

__all__ = [
    "InferenceService",
    "InferenceScheduler",
    "app",
]
