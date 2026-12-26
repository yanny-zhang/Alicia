"""Build the native feature generator for editable installs and Linux wheels."""

import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        subprocess.run(["make", "build/alicia_tensor"], check=True)
        super().run()
        if not self.editable_mode:
            package = Path(self.build_lib) / "alicia"
            self.copy_file("models/manifest.json", str(package))
            self.copy_file("build/alicia_tensor", str(package))


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        # The bundled C executable makes the wheel platform-specific.
        return True


setup(cmdclass={"build_py": BuildPy}, distclass=NativeDistribution)
