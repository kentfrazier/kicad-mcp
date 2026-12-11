"""run_kicad_script when the live connection is gone, and its commit helper.

A script that touches `board` while KiCad is unreachable used to die with
"'NoneType' object has no attribute ..." -- true, but it hides the reason the
board is None. The connection error has to reach the caller.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from kicad_mcp import sandbox, session
from kicad_mcp.errors import NotConnectedError


@pytest.fixture
def offline(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise NotConnectedError("Could not reach KiCad: Timed out")

    monkeypatch.setattr(sandbox.SESSION, "connect", refuse)
    monkeypatch.setattr(sandbox.SESSION, "board", refuse)


def test_a_script_failing_on_a_missing_board_says_why_the_board_is_missing(offline):
    out = sandbox._execute_script("board.get_shapes()")

    assert out["ok"] is False
    assert "Timed out" in out["live_connection"]["message"]
    assert out["live_connection"]["remedy"]


def test_the_connection_error_is_visible_to_the_script(offline):
    out = sandbox._execute_script("result = connection_error")

    assert "Timed out" in out["result"]


def test_a_script_that_succeeds_offline_carries_no_connection_noise(offline):
    out = sandbox._execute_script("result = 1 + 1")

    assert out["ok"] is True
    assert "live_connection" not in out


class FakeBoard:
    def __init__(self):
        self.log = []

    def begin_commit(self):
        self.log.append("begin")
        return "c1"

    def push_commit(self, commit, message=""):
        self.log.append(("push", commit, message))

    def drop_commit(self, commit):
        self.log.append(("drop", commit))


@pytest.fixture
def live(monkeypatch):
    board = FakeBoard()
    monkeypatch.setattr(sandbox.SESSION, "connect", lambda *a, **k: object())
    monkeypatch.setattr(sandbox.SESSION, "board", lambda: board)
    return board


def test_board_commit_pushes_one_undo_step(live):
    out = sandbox._execute_script("with board_commit('Move J1'):\n    pass")

    assert out["ok"] is True
    assert live.log == ["begin", ("push", "c1", "Move J1")]


def test_a_board_lookup_can_recover_after_the_initial_connection_fails(offline, monkeypatch):
    board = FakeBoard()
    monkeypatch.setattr(sandbox.SESSION, "board", lambda: board)

    out = sandbox._execute_script("with board_commit('Recovered'):\n    pass")

    assert out["ok"] is True
    assert board.log == ["begin", ("push", "c1", "Recovered")]


def test_board_commit_drops_the_commit_when_the_script_raises(live):
    out = sandbox._execute_script("with board_commit('x'):\n    raise ValueError('bad')")

    assert out["ok"] is False
    assert live.log == ["begin", ("drop", "c1")]


def test_board_commit_without_a_board_names_the_connection_error(offline):
    out = sandbox._execute_script("with board_commit('x'):\n    pass")

    assert "NotConnectedError" in out["traceback"]
    assert "Timed out" in out["traceback"]


class FakeKiCad:
    made = 0

    def __init__(self):
        FakeKiCad.made += 1
        self.alive = True

    def get_version(self):
        if not self.alive:
            raise ConnectionError("Error receiving reply from KiCad: Timed out")
        return "10.0.6"


def test_a_dead_cached_client_is_replaced_not_returned(monkeypatch):
    import kipy

    monkeypatch.setattr(kipy, "KiCad", FakeKiCad)
    s = session.Session()
    first = s.connect()
    first.alive = False

    second = s.connect()

    assert second is not first
    assert second.alive


@pytest.fixture
def worker_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("KICAD_API_SOCKET", f"ipc://{tmp_path / 'no-editor.sock'}")


def test_script_worker_returns_captured_output_and_result(worker_offline):
    result = sandbox.run_script("print('worker output'); result = 1 + 1")
    assert result == {"ok": True, "stdout": "worker output\n", "result": "2"}


def test_timed_out_worker_is_stopped_and_the_next_script_can_run(worker_offline):
    result = sandbox.run_script("import time\nprint('started', end='')\ntime.sleep(60)", timeout=4)

    assert not result["ok"]
    assert result["timed_out"]
    assert "Stopped the script worker" in result["message"]
    assert result["stdout"] == "started"
    assert sandbox.run_script("result = 2") == {"ok": True, "stdout": "", "result": "2"}


def _call_script_tool(timeout=30):
    from kicad_mcp.server import mcp

    response = asyncio.run(mcp.call_tool("run_kicad_script", {"code": "pass", "timeout": timeout}))
    assert not response.is_error
    return json.loads(response.content[0].text)


@pytest.mark.parametrize("timeout", [0, -1])
def test_tool_returns_immediate_timeout_without_starting_a_worker(monkeypatch, timeout):
    def unexpected(*args, **kwargs):
        pytest.fail("The worker started with an expired deadline.")

    monkeypatch.setattr(sandbox, "_run_worker", unexpected)
    result = _call_script_tool(timeout)
    assert result["ok"] is False
    assert result["timed_out"] is True
    assert result["timeout_seconds"] == timeout
    assert result["stdout"] == ""
    assert result["message"] and result["remedy"]


def test_worker_has_its_own_deadline(tmp_path, worker_offline):
    (tmp_path / "script.py").write_text("import time; time.sleep(30)", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "kicad_mcp.sandbox", "test-worker", str(tmp_path), "1"],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=15,
    )

    assert result.returncode != 0
    assert b"Timeout" in result.stderr
    assert not (tmp_path / "result.json").exists()


def test_script_stays_busy_until_worker_exit_and_commit_cleanup(monkeypatch):
    running = threading.Event()
    stop = threading.Event()
    cleaning = threading.Event()
    finish = threading.Event()

    def run(args, **kwargs):
        running.set()
        assert stop.wait(5)
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    def cleanup(client_name, document):
        cleaning.set()
        assert finish.wait(5)

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    monkeypatch.setattr(sandbox, "_drop_interrupted_commit", cleanup)

    def assert_busy():
        response = _call_script_tool()
        assert response["ok"] is False
        assert response["error"] == "ScriptBusy"
        assert response["message"] and response["remedy"]

    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(sandbox.run_script, "pass", timeout=1)
        try:
            assert running.wait(5)
            assert_busy()
            stop.set()
            assert cleaning.wait(5)
            assert_busy()
        finally:
            stop.set()
            finish.set()
        assert result.result(timeout=5)["timed_out"]

    assert sandbox.run_script("pass", timeout=1)["timed_out"]


def test_worker_uses_real_interpreter_in_windows_venv(monkeypatch):
    interpreter = r"C:\Python312\python.exe"
    launcher = r"C:\project\.venv\Scripts\python.exe"
    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    monkeypatch.setattr(sandbox.sys, "executable", launcher)
    monkeypatch.setattr(sandbox.sys, "_base_executable", interpreter)

    executable, environment = sandbox._worker_python()

    assert executable == interpreter
    assert environment["__PYVENV_LAUNCHER__"] == launcher


def test_normal_worker_exit_still_discards_an_open_commit(monkeypatch):
    cleaned = []

    def run(args, **kwargs):
        folder = Path(args[-2])
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert (folder / "script.py").read_text(encoding="utf-8") == "pass"
        (folder / "result.json").write_text('{"ok": true}', encoding="utf-8")
        (folder / "document.pb").touch()
        return subprocess.CompletedProcess(args, 0)

    def cleanup(client_name, document):
        assert document.is_file()
        cleaned.append(client_name)

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    monkeypatch.setattr(sandbox, "_drop_interrupted_commit", cleanup)

    assert sandbox.run_script("pass") == {"ok": True, "stdout": ""}
    assert len(cleaned) == 1
