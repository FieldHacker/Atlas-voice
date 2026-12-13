import signal
import sys
from wakeword.listener import main as run_wakeword

running = True


def shutdown(sig, frame):
    global running
    print("Atlas room shutting down")
    running = False
    sys.exit(0)


signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)

print("Atlas room hub started")
run_wakeword()
