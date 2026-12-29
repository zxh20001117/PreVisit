"""Tie a Linux evaluation subprocess to the launcher before executing it."""

import ctypes
import os
import sys

PR_SET_PDEATHSIG = 1


def main() -> int:
    parent, sig, *command = sys.argv[1:]
    expected_parent = int(parent)
    if os.getppid() != expected_parent:
        return 1

    prctl = ctypes.CDLL(None, use_errno=True).prctl
    prctl.argtypes = [ctypes.c_int, *([ctypes.c_ulong] * 4)]
    if prctl(PR_SET_PDEATHSIG, int(sig), 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))

    # Catch a launcher exit between the first parent check and prctl.
    if os.getppid() != expected_parent:
        return 1
    os.execvp(command[0], command)


if __name__ == "__main__":
    raise SystemExit(main())
