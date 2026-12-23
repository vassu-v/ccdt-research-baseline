"""e2_full.py with the fake datasets installed (used by test_e2_full_cpu.py for its subprocesses)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402,F401
import e2_full  # noqa: E402

e2_full.__file__ = os.path.abspath(__file__)
e2_full.main()
