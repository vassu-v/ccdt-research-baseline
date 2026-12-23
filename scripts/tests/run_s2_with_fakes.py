"""s2_swap.py with the fake datasets installed (used by test_s2_cpu.py for its subprocesses)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402,F401
import s2_swap  # noqa: E402

s2_swap.__file__ = os.path.abspath(__file__)
s2_swap.main()
