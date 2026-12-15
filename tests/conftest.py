"""Prevent test application lifespans from opening a configured MongoDB database."""
import os

os.environ["MONGODB_ENVIRONMENT"] = "disabled"
