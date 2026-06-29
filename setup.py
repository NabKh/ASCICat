"""Compatibility shim for legacy tooling.

Modern installs use ``pyproject.toml`` (PEP 517 / 518). This file exists
only so very old wrappers that still call ``python setup.py ...``
directly can find an entry point. All real configuration is in
``pyproject.toml``.
"""

from setuptools import setup

setup()
