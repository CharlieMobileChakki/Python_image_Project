"""Arangtik Garment AI API package."""


# Keep historical imports bound to the same module objects.
import sys as _sys

from app.core.studio import routes as studio_routes
from app.core.studio import direct_cloth
from app.core.avatar import routes as avatar
from app.core.tryon import routes as virtual_tryon
from app.core.test_lab import routes as test_lab

_sys.modules[__name__ + ".studio_routes"] = studio_routes
_sys.modules[__name__ + ".direct_cloth"] = direct_cloth
_sys.modules[__name__ + ".avatar"] = avatar
_sys.modules[__name__ + ".virtual_tryon"] = virtual_tryon
_sys.modules[__name__ + ".test_lab"] = test_lab
