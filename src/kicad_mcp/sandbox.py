"""The escape hatch: run trusted Python against the KiCad API in a worker process.

This exists so the server has complete API coverage from day one. Curated tools
cover the common paths; anything else is a script. It also means new curated
tools can be justified by observed use rather than guessed at.

A worker can be stopped at the deadline even when a native pcbnew call
hangs with the worker's GIL held. The server stays available for later calls.

Security posture, stated plainly: this is arbitrary local code execution with the
user's privileges. That is the deliberate trade for full API access, not an
oversight. Run the server only against KiCad instances and files you trust.
"""

from __future__ import annotations

import contextlib
import faulthandler
import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

from .errors import NotConnectedError, ToolInputError
from .session import SESSION, Session

_SCRIPT_LOCK = threading.Lock()


def _build_globals(session: Session = SESSION) -> dict[str, Any]:
    """Pre-import what scripts almost always need.

    `board` is fetched leniently: a script that only wants pcbnew or file parsing
    should not fail merely because the PCB editor happens to be closed.
    """
    from . import cli, generator, schematic, sexpr, symbols, units

    env: dict[str, Any] = {
        "__name__": "__kicad_mcp_script__",
        "sexpr": sexpr,
        "units": units,
        "schematic": schematic,
        "symbols": symbols,
        "generator": generator,
        "cli": cli,
    }

    try:
        import kipy

        env["kipy"] = kipy
    except Exception:  # noqa: BLE001 - optional
        env["kipy"] = None

    try:
        import pcbnew

        from .pcb_file import guard_pcbnew

        env["pcbnew"] = guard_pcbnew(pcbnew)
    except Exception:  # noqa: BLE001 - optional
        env["pcbnew"] = None

    # Why `kicad` or `board` is None is kept, not swallowed: a script that then
    # fails on "'NoneType' object has no attribute" needs the real reason.
    error: Exception | None = None
    try:
        env["kicad"] = session.connect()
    except Exception as exc:  # noqa: BLE001 - script may not need a live connection
        env["kicad"] = None
        error = exc

    try:
        env["board"] = session.board()
    except Exception as exc:  # noqa: BLE001
        env["board"] = None
        error = error or exc

    env["__connection_error__"] = error
    env["connection_error"] = None if error is None else str(error)
    env["board_commit"] = _board_commit(env["board"], error)
    return env


def _board_commit(board, error: Exception | None):
    """`with board_commit("message"):` -- every change inside is one undo step.

    The commit is dropped if the block raises, so a failing script cannot leave
    a commit open in KiCad.
    """

    @contextlib.contextmanager
    def board_commit(message: str = ""):
        if board is None:
            raise NotConnectedError(
                f"No board to commit to: {error or 'the PCB editor is not open'}"
            )
        from .pcb_live import begin_commit, end_commit
        commit = begin_commit(board)
        try:
            yield commit
        except BaseException:
            end_commit(board, commit, drop=True)
            raise
        end_commit(board, commit, message)

    return board_commit


def _connection_report(exc: Exception) -> dict:
    out = {"error": type(exc).__name__, "message": str(exc)}
    remedy = getattr(exc, "remedy", "")
    if remedy:
        out["remedy"] = remedy
    return out


def run_script(code: str, timeout: int = 30) -> dict:
    """Start one worker, enforce its deadline, and finish cleanup before the next call."""
    if timeout <= 0:
        raise ToolInputError("The script timeout must be positive.")
    if not _SCRIPT_LOCK.acquire(blocking=False):
        return {
            "ok": False,
            "error": "ScriptBusy",
            "message": "Another script is still running or being cleaned up.",
            "remedy": "Retry when the other script call returns.",
        }
    try:
        return _run_worker(code, timeout)
    finally:
        # A second script needs to wait until the first worker's KiCad commit is closed.
        _SCRIPT_LOCK.release()


def _worker_python() -> tuple[str, dict[str, str] | None]:
    if sys.platform == "win32" and os.path.normcase(sys.executable) != os.path.normcase(sys._base_executable):
        # CPython's Windows venv launcher starts another process. As in
        # multiprocessing's spawn code, launch the interpreter itself so
        # the subprocess timeout terminates the actual worker.
        return sys._base_executable, {**os.environ, "__PYVENV_LAUNCHER__": sys.executable}
    return sys.executable, None


def _output_tail(path: Path, limit: int) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as output:
        # UTF-8 uses at most four bytes per character. Bound the read even if
        # a program started by the script still has this file open.
        end = output.seek(0, os.SEEK_END)
        output.seek(max(0, end - 4 * limit))
        return output.read(4 * limit).decode("utf-8", errors="replace")[-limit:]


def _run_worker(code: str, timeout: int) -> dict:
    # KiCad associates commits with the client name. The server can reconnect
    # with the worker's name to drop its commit after the process exits.
    client_name = f"kicad-mcp-script-{uuid4().hex}"
    executable, env = _worker_python()
    with tempfile.TemporaryDirectory(prefix="kicad-mcp-script-", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        # File-backed input and output keep the timeout independent of pipe
        # writes at startup or a program inheriting an output pipe.
        (folder / "script.py").write_text(code, encoding="utf-8")
        result_file = folder / "result.json"
        document = folder / "document.pb"
        try:
            with (folder / "stderr").open("wb") as stderr:
                proc = subprocess.run(
                    [executable, "-m", "kicad_mcp.sandbox", client_name, str(folder), str(timeout)],
                    env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr,
                    timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except subprocess.TimeoutExpired:
            result = {
                "ok": False,
                "timed_out": True,
                "timeout_seconds": timeout,
                "message": f"Stopped the script worker after {timeout}s.",
                "remedy": "Raise the timeout or split the script into smaller steps.",
            }
        else:
            if proc.returncode == 0 and result_file.is_file():
                result = json.loads(result_file.read_text(encoding="utf-8"))
            else:
                result = {
                    "ok": False,
                    "message": f"The script worker exited without a result (exit code {proc.returncode}).",
                    "stderr": _output_tail(folder / "stderr", 4000),
                }
        finally:
            # A script can leave a commit open even when it returns normally.
            cleanup_error = _drop_interrupted_commit(client_name, document)
        if cleanup_error:
            result["cleanup_error"] = cleanup_error
        result["stdout"] = _output_tail(folder / "stdout", 8000 if result.get("timed_out") else 16000)
        return result


def _drop_interrupted_commit(client_name: str, document: Path) -> str | None:
    if not document.is_file():
        return None

    try:
        from kipy import KiCad
        from kipy.board import Commit
        from kipy.proto.common.types.base_types_pb2 import KIID

        from .pcb_live import end_commit

        board = KiCad(client_name=client_name, timeout_ms=1000).get_board()
        # The editor may have switched boards while the worker was running.
        if board._doc.SerializeToString() != document.read_bytes():
            return "The worker's PCB is no longer the active API document. Check KiCad before retrying."
        # KiCad accepts Drop without an ID for this document and API client.
        end_commit(board, Commit(KIID()), drop=True)
    except Exception as exc:  # noqa: BLE001 - cleanup failures must not hide the worker result
        if not any(message in str(exc) for message in ("does not has a commit in progress",
                                                       "does not have a commit in progress")):
            return f"Could not discard the worker's open KiCad commit: {exc}"
    return None


def _execute_script(code: str, session: Session = SESSION, document: Path | None = None,
                    stdout: TextIO | None = None) -> dict:
    """Execute in the calling process. The worker calls this after startup."""
    env = _build_globals(session)
    if document is not None and env["board"] is not None:
        document.write_bytes(env["board"]._doc.SerializeToString())
    stdout = stdout if stdout is not None else io.StringIO()
    result: dict[str, Any] = {}
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
            exec(code, env)  # noqa: S102 - arbitrary execution is the point
        result["ok"] = True
    except BaseException:  # the result should survive even a script calling sys.exit()
        result["ok"] = False
        result["traceback"] = traceback.format_exc()[-4000:]
        if env["__connection_error__"] is not None:
            result["live_connection"] = _connection_report(env["__connection_error__"])
    if "result" in env:
        try:
            result["result"] = repr(env["result"])[:8000]
        except Exception as exc:  # noqa: BLE001 - repr can fail on odd objects
            result["result"] = f"<unreprable: {exc}>"
    warning = _pcbnew_health(env)
    if warning:
        result["pcbnew_broken"] = warning
    return result


def _pcbnew_health(env: dict[str, Any]) -> dict | None:
    """Collect the script's board items before checking whether SWIG was damaged."""
    from . import pcb_file

    pcbnew = env.get("pcbnew")
    env.clear()
    gc.collect()
    if pcbnew is None or not pcb_file.pcbnew_poisoned(pcbnew):
        return None
    pcb_file._CACHE.clear()
    return {"message": "This script damaged pcbnew inside its worker process.",
            "remedy": "Use board.Delete(item) rather than board.Remove(item), then retry."}


if __name__ == "__main__":
    faulthandler.enable()
    name, directory, timeout = sys.argv[1:]
    # Let the parent's deadline win normally. Keep a watchdog for an orphaned worker.
    faulthandler.dump_traceback_later(float(timeout) + 1, exit=True)
    folder = Path(directory)
    # Persist output as it is written so it survives the worker being stopped.
    with io.TextIOWrapper((folder / "stdout").open("wb", buffering=0),
                          encoding="utf-8", errors="backslashreplace", newline="\n",
                          write_through=True) as stdout:
        response = _execute_script((folder / "script.py").read_text(encoding="utf-8"),
                                   Session(client_name=name), folder / "document.pb", stdout=stdout)
    (folder / "result.json").write_text(json.dumps(response), encoding="utf-8")
    faulthandler.cancel_dump_traceback_later()
    # Native wx threads can keep Python alive after plotting.
    os._exit(0)
