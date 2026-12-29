"""Puts the engine's binary into the wheel.

ATTUNELLM_BINARY names it (default: this repository's release build), and
ATTUNELLM_PLATFORM the wheel's platform, such as manylinux_2_28_x86_64
(default: this machine's own, for a wheel that is used here).
"""

import os
import platform
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        default = Path(self.root).parent / "target" / "release" / "attunellm"
        binary = Path(os.environ.get("ATTUNELLM_BINARY", default))
        if not binary.is_file():
            raise FileNotFoundError(f"{binary}: build the engine first, or set ATTUNELLM_BINARY")
        name = os.environ.get("ATTUNELLM_PLATFORM")
        if not name:
            libc, number = platform.libc_ver()
            name = f"manylinux_{number.replace('.', '_')}_{platform.machine()}" if libc == "glibc" else "linux_x86_64"
        build_data["pure_python"] = False
        # Any Python 3: the engine is a program of its own.
        build_data["tag"] = f"py3-none-{name}"
        build_data["force_include"][str(binary)] = "attunellm/bin/attunellm"
        # What the engine contains: written by tools/third_party.py.
        others = Path(self.root) / "THIRD_PARTY_LICENSES.txt"
        if others.is_file():
            build_data["force_include"][str(others)] = "attunellm/THIRD_PARTY_LICENSES.txt"
