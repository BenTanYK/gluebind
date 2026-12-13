"""Atomic file writes.

A result file is the record that a piece of work finished, and the caller
decides completion by finding it (never from the scheduler's job state). A
plain write leaves a window in which the file exists but holds only part of
what it should - so a job killed at the wrong moment would be read, ever
after, as a complete one. Writing through this module closes that window:
readers see either the whole new file or the whole old one.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import tempfile


def atomic_write_text(path: str | pathlib.Path, text: str) -> pathlib.Path:
    """Write ``text`` to ``path``, leaving no partial file behind.

    Writes a temporary file in the same directory, flushes it to the disk,
    then renames it over the target - a rename being the one step the
    filesystem will not split in half. The temporary file is staged alongside
    the target rather than in /tmp, since a rename is only atomic within one
    filesystem.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return path
