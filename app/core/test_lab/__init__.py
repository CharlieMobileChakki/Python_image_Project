"""Automated Production Testing, Failure Diagnosis, and Visual Debugging Dashboard package."""
from app.core.test_lab.diagnosis import FAILURE_STAGES, diagnose_failure
from app.core.test_lab.lab_manager import TestLabManager, get_test_lab_manager

__all__ = [
    "FAILURE_STAGES",
    "diagnose_failure",
    "TestLabManager",
    "get_test_lab_manager",
]
