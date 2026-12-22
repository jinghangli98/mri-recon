"""Shared progress-bar helper (tqdm on stderr).

All long loops in the pipeline (GRAPPA slices / ky blocks, BART pics
iterations, sigpy solves) report through :func:`pbar` so they look the same
and obey one switch:

* bars go to **stderr**, so ``mri-recon ... > log.txt`` keeps a clean log;
* they are disabled automatically when stderr is not a TTY;
* ``MRI_RECON_PROGRESS=0`` disables them everywhere, ``MRI_RECON_PROGRESS=1``
  forces them on (e.g. under ``nohup`` with a terminal-emulating logger).

Use ``bar.write(...)`` (or :func:`write`) instead of ``print`` for messages
emitted while a bar is active, so the bar is not garbled.
"""
from __future__ import annotations

import os
import sys

from tqdm import tqdm


def enabled() -> bool:
    v = os.environ.get('MRI_RECON_PROGRESS', '').strip().lower()
    if v in ('0', 'false', 'no', 'off'):
        return False
    if v in ('1', 'true', 'yes', 'on'):
        return True
    try:
        return sys.stderr.isatty()
    except Exception:
        return False


def pbar_kwargs(desc: str = '', unit: str = 'it', leave: bool = True, **kw) -> dict:
    """tqdm keyword set shared by every bar (also handed to vendored ggrappa)."""
    kw.setdefault('file', sys.stderr)
    kw.setdefault('dynamic_ncols', True)
    kw.setdefault('mininterval', 0.5)
    kw.setdefault('disable', not enabled())
    kw.setdefault('bar_format',
                  '{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} '
                  '[{elapsed}<{remaining}, {rate_fmt}]')
    return dict(desc=desc, unit=unit, leave=leave, **kw)


def pbar(iterable=None, total=None, desc: str = '', unit: str = 'it',
         leave: bool = True, **kw) -> tqdm:
    return tqdm(iterable, total=total, **pbar_kwargs(desc, unit, leave, **kw))


def write(msg: str) -> None:
    """Print ``msg`` to stdout without corrupting an active bar."""
    tqdm.write(msg, file=sys.stdout)
