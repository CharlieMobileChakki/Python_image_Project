"""Automated Production Testing, Failure Diagnosis, and Visual Debugging Dashboard package."""
from app.core.test_lab.diagnosis import FAILURE_STAGES, diagnose_failure
from app.core.test_lab.manager import TestLabManager, get_test_lab_manager

__all__ = [
    "FAILURE_STAGES",
    "diagnose_failure",
    "TestLabManager",
    "get_test_lab_manager",
]

# Keep historical imports bound to the same module objects.
import sys as _sys

from app.core.test_lab import manager as lab_manager

_sys.modules[__name__ + ".lab_manager"] = lab_manager
