"""wandb-compatible shim backed by openscience_track."""
from openscience_track import *  # noqa: F401,F403
from openscience_track import init as _init, log, finish, summary, config, Run  # noqa: F401
import openscience_track as _track


def init(*args, **kwargs):
    return _init(*args, **kwargs)


def __getattr__(name):
    if name == "run":
        return _track.run
    raise AttributeError(name)


class Table:  # tables are not tracked; keep scripts importing wandb.Table alive
    def __init__(self, *args, **kwargs):
        self.data = kwargs.get("data") or (args[1] if len(args) > 1 else [])
        self.columns = kwargs.get("columns") or (args[0] if args else [])


def Image(*args, **kwargs):  # noqa: N802
    return None


def login(*args, **kwargs):
    return True
