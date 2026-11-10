"""Run a command while keeping Windows awake, so a long queue survives the idle-sleep timer.

The request belongs to this process and ends with it; no power settings are changed. It does not
stop a sleep caused by closing the lid or pressing the power button.

Usage:  python -m src.keep_awake bash scripts/phase1.sh
"""

import ctypes
import shutil
import subprocess
import sys

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def main():
    if not ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        sys.exit("could not ask Windows to stay awake")
    program = shutil.which(sys.argv[1]) or sys.argv[1]  # a bare "bash" would otherwise resolve to WSL's in System32
    sys.exit(subprocess.run([program, *sys.argv[2:]]).returncode)


if __name__ == "__main__":
    main()
