"""Fetch the model before hatchling builds a wheel, an editable one too."""

import subprocess
import sys
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class FetchModel(BuildHookInterface):
    def initialize(self, version, build_data):
        script = Path(self.root) / 'scripts' / 'fetch_model.py'
        subprocess.check_call([sys.executable, str(script)])
