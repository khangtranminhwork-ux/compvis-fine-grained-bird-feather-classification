"""Importing this package registers every model file in it.
To add a model: create models/<name>.py using `from registry import register`."""
import importlib
import pkgutil

from registry import available_models, build_model, register, resolve_names  # noqa: F401

for _m in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_m.name}")
