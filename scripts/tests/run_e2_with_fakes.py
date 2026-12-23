"""e2_run.py with the fake datasets installed (used by test_e2_run_cpu.py for its subprocesses)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import fakes  # noqa: E402,F401
import e2_run  # noqa: E402

e2_run.__file__ = os.path.abspath(__file__)
e2_run.S.__file__ = os.path.join(HERE, "run_s1_with_fakes.py")      # the reference arms' workers
e2_run.main()
