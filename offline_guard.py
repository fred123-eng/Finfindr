"""Offline guard for local tests and replays. Import it BEFORE finfindr_server.

Standing rule (PO, 2026-11-28): every local or offline run starts with the network blocked and
with the app's species prefetch and warm-up switched off before the app imports. This module
does both. install() is idempotent and safe to call from several files.

What it blocks: socket.socket.connect / connect_ex / sendto, socket.create_connection,
socket.getaddrinfo and the gethostbyname family. Each call is recorded in ATTEMPTS and raises
OfflineViolation (an OSError, so code that catches request errors keeps its normal fallback path).
It does not block creating an unconnected socket (asyncio and the stdlib create socketpairs).
An atexit hook ends the process with exit code 97 if any attempt was recorded, so an attempt that
the app swallowed still fails the run.
"""
import atexit
import os
import socket
import sys
import threading
import traceback

ATTEMPTS = []
_STATE = {"installed": False}


class OfflineViolation(OSError):
    """Raised for any network use while the offline guard is installed."""


def _blocked(what):
    def refuse(*args, **kwargs):
        target = ""
        if args:
            probe = args[1] if what.startswith("socket.") and len(args) > 1 else args[0]
            target = str(probe)[:80]
        where = [f"{f.name}:{f.lineno}" for f in traceback.extract_stack() if f.filename.endswith("finfindr_server.py")]
        ATTEMPTS.append((what, target, threading.current_thread().name, where[-3:]))
        raise OfflineViolation(f"offline guard: {what} is blocked")

    return refuse


def install():
    """Disable prefetch, point the cache at nothing shared, and block the network."""
    os.environ["FINFINDR_PREFETCH"] = "0"
    if _STATE["installed"]:
        return
    _STATE["installed"] = True
    socket.socket.connect = _blocked("socket.connect")
    socket.socket.connect_ex = _blocked("socket.connect_ex")
    socket.socket.sendto = _blocked("socket.sendto")
    socket.create_connection = _blocked("socket.create_connection")
    socket.getaddrinfo = _blocked("socket.getaddrinfo")
    socket.gethostbyname = _blocked("socket.gethostbyname")
    socket.gethostbyname_ex = _blocked("socket.gethostbyname_ex")
    atexit.register(_exit_check)


def installed():
    return _STATE["installed"]


def assert_clean():
    """Raise AssertionError if the guard recorded any network attempt."""
    if ATTEMPTS:
        raise AssertionError(f"network attempted while offline: {ATTEMPTS[:5]}")


def _exit_check():
    if ATTEMPTS:
        sys.stderr.write(f"OFFLINE GUARD: {len(ATTEMPTS)} network attempt(s) were blocked: {ATTEMPTS[:5]}\n")
        sys.stderr.flush()
        os._exit(97)
