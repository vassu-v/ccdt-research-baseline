"""e1_run.py with the fake datasets installed (used by test_e1_cpu.py for its subprocesses)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402,F401  (patches datasets.load_dataset)
import e1_run  # noqa: E402

e1_run.__file__ = os.path.abspath(__file__)     # so child processes also get the fakes
e1_run.main()
