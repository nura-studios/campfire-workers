"""The worker Campfire serves: ``LocalAIWorker``, for the profile that
``LOCALAI_MODEL`` (and ``LOCALAI_PROFILE``) select. See ``profiles.py``.

``campfire-cli meta`` and ``campfire-cli serve`` both import this module, and
Campfire gives both the worker's ``env:``, so the request schema it publishes
is the one the running worker validates against.
"""
from .profiles import from_env
from .runtime import build_worker

LocalAIWorker = build_worker(*from_env())
