"""Top-level shim package to expose the internal `yuna.observability` package
as a top‑level ``observability`` module.

The project originally placed the observability code inside ``yuna/observability``
but many modules import it using ``import observability.<module>``.  When the
project is executed as a script (``python -m yuna.main``) the top‑level package
``observability`` does not exist, resulting in ``ModuleNotFoundError``.

This ``__init__`` file extends the package search path (``__path__``) to include
the actual location of the implementation.  By appending the absolute path to
``yuna/observability`` we make all submodules (``bus``, ``events``, ``logger``,
``metrics``, ``session`` and ``analyzer``) importable via the original import
style without duplicating any source files.
"""

import os

# Resolve the directory that contains the real implementation.
_implementation_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "yuna", "observability")
)

# Extend the package search path so that ``import observability.<module>`` works.
__path__.append(_implementation_dir)

# Export a helpful attribute for debugging.
__all__ = ["__path__"]
