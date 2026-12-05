"""Shared schemas, contracts and configuration for the Stoikov platform.

This package is the only code shared between ``stoikov-inference`` and
``stoikov-trading``. It contains no inference logic and no trading logic, so
it can be imported by either side without creating a dependency cycle.
"""

from .version import CONTRACT_VERSION, PLATFORM_VERSION

__all__ = ["CONTRACT_VERSION", "PLATFORM_VERSION"]
