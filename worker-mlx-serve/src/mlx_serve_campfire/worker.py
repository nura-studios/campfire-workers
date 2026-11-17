"""The worker Campfire serves: ``MlxServeWorker``, for the profile that
``MLX_SERVE_MODEL`` (and ``MLX_SERVE_PROFILE``) select. See ``profiles.py``.

``campfire-cli meta`` and ``campfire-cli serve`` both import this module, and
Campfire gives both the worker's ``env:``, so the request schema it publishes
is the one the running worker validates against.
"""
from .profiles import from_env
from .runtime import build_worker

MlxServeWorker = build_worker(*from_env())
