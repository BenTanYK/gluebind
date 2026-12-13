"""Driver-side logging.

A gluebind calculation is a long-lived, lightweight driver (a3fe-style) that may
run for days while it submits and waits on cluster jobs. This module gives the
driver a place to record what it is doing so a detached run (``nohup``) leaves a
readable trail.

Library convention: gluebind only ever *emits* to the ``"gluebind"`` logger (with
a :class:`~logging.NullHandler` so importing the package is silent). It does not
configure the root logger. :func:`add_file_handler` and
:func:`add_console_handler` are opt-in conveniences that
:meth:`~gluebind.runners.calculation.Calculation.run` calls to drop a
``gluebind.log`` into the run directory and to echo the same lines to stderr; an
application embedding gluebind can pass ``log_to_console=False`` and attach its
own handlers to the ``"gluebind"`` logger instead.
"""

from __future__ import annotations

import logging
import pathlib
import sys

LOGGER_NAME = "gluebind"

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

logging.getLogger(LOGGER_NAME).addHandler(logging.NullHandler())


def get_logger(name: str | None = None) -> logging.Logger:
    """Return the gluebind logger (or a ``gluebind.<name>`` child)."""
    return logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")


def add_file_handler(
    base_dir: str | pathlib.Path,
    *,
    logger_name: str = LOGGER_NAME,
    level: int = logging.INFO,
    filename: str = "gluebind.log",
) -> logging.Handler:
    """Attach a file handler under ``base_dir`` to a gluebind logger.

    ``logger_name`` defaults to the root ``"gluebind"`` logger; a per-calculation
    child (e.g. ``"gluebind.calc.<name>"``) keeps each run's log isolated while
    still propagating up to any handler on the root (so a ``CalcSet`` can hold one
    aggregate log). Idempotent: re-calling for the same file returns the existing
    handler rather than duplicating log lines (so a resumed run appends to one
    log). Returns the handler.
    """
    base_dir = pathlib.Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    path = (base_dir / filename).resolve()

    logger = logging.getLogger(logger_name)
    if logger.level == logging.NOTSET or logger.level > level:
        # ensure INFO records are emitted, without lowering an already-finer level
        logger.setLevel(level)
    for handler in logger.handlers:
        if getattr(handler, "_gluebind_path", None) == str(path):
            return handler

    handler = logging.FileHandler(path)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler.__dict__["_gluebind_path"] = str(path)
    logger.addHandler(handler)
    return handler


def add_console_handler(*, level: int = logging.INFO, stream=None) -> logging.Handler:
    """Attach a stderr handler to the root gluebind logger.

    Without one, nothing the driver logs reaches a terminal and a detached run
    leaves its progress only in ``gluebind.log``. Writes to **stderr** so a CLI
    command's own output on stdout stays clean to pipe.

    Always attached to the root ``"gluebind"`` logger, never to a per-run child
    the way :func:`add_file_handler` is. Children propagate to the root, so a
    handler on both would print every line twice - once per calculation in a
    ``CalcSet``. Separate run logs need separate *files*; they do not need
    separate consoles.

    Idempotent per stream: re-calling returns the existing handler rather than
    duplicating lines.
    """
    stream = sys.stderr if stream is None else stream
    logger = logging.getLogger(LOGGER_NAME)
    if logger.level == logging.NOTSET or logger.level > level:
        logger.setLevel(level)
    for handler in logger.handlers:
        if getattr(handler, "_gluebind_stream", None) is stream:
            return handler

    handler = logging.StreamHandler(stream)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler.__dict__["_gluebind_stream"] = stream
    logger.addHandler(handler)
    return handler
