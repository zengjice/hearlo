import os
import select
import signal
import subprocess
import sys
import time


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


# The native test helper replaces every CoreAudio call, then blocks in its write.
parent_code = """
import signal, subprocess, sys
child = subprocess.Popen([sys.argv[1], '--block'], stdout=subprocess.PIPE, text=True)
print(child.stdout.readline().strip(), flush=True)
signal.pause()
"""
parent = subprocess.Popen([sys.executable, "-c", parent_code, sys.argv[1]],
                          stdout=subprocess.PIPE, text=True)
child_pid = None
try:
    if not select.select([parent.stdout], [], [], 5)[0]:
        raise RuntimeError("Permission helper did not reach the mocked write")
    line = parent.stdout.readline().split()
    if len(line) != 2 or line[0] != "waiting":
        raise RuntimeError("Invalid helper readiness evidence")
    child_pid = int(line[1])
    parent.kill()
    parent.wait(timeout=5)
    deadline = time.monotonic() + 5
    while alive(child_pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    if alive(child_pid):
        raise RuntimeError("Orphaned permission helper remained alive")
    print("PASS parent_kill_ends_blocked_permission_helper")
finally:
    if parent.poll() is None:
        parent.kill()
        parent.wait(timeout=5)
    if child_pid is not None and alive(child_pid):
        os.kill(child_pid, signal.SIGKILL)
