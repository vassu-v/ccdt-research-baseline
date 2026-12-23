"""s1_run.py with the fake datasets installed (used by test_s1_cpu.py for its subprocesses)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402,F401
import s1_run  # noqa: E402

s1_run.__file__ = os.path.abspath(__file__)
s1_run.main()
