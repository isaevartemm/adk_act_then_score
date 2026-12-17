"""Load the ADK agent only when requested so offline scoring needs no agent key."""

from importlib import import_module


def __getattr__(name):
    if name == "agent":
        return import_module(".agent", __name__)
    raise AttributeError(name)
