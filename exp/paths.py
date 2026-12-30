"""Folders of the project.  Both can be moved with an environment variable."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get('SWEEPER_RUNS', os.path.join(ROOT, 'runs'))  # stored results of all scripts
ONE = os.path.join(RUNS, 'one')  # results of the scripts in exp/
os.makedirs(ONE, exist_ok=True)
sys.path.insert(1, os.path.join(ROOT, 'code'))
