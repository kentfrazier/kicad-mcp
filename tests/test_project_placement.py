"""Placement-only sessions check the active PCB before reading or editing it."""
import asyncio
import json
import os
import sys
from types import SimpleNamespace

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from kicad_mcp import access, pcb_live, server, transport
from kicad_mcp.errors import NoEditorOpenError


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "project"
    root.mkdir()
    monkeypatch.setattr(access.POLICY, "roots", [root])
    return root


def _call(instance, tool, **arguments):
    result = asyncio.run(instance.call_tool(tool, arguments))
    return result.structured_content or json.loads(result.content[0].text)


def _board(path):
    return SimpleNamespace(name=path.name, get_project=lambda: SimpleNamespace(path=str(path.parent)))


def _unexpected(*args, **kwargs):
    pytest.fail("an unchecked board must not be read or edited")


def test_switch_boards_and_refuse_a_stale_target(project, monkeypatch):
    first = project / "first.kicad_pcb"
    second = project / "nested" / first.name
    second.parent.mkdir()
    first.touch()
    second.touch()
    opened = _board(first)
    moves = []

    def place(live, placements, drag_tracks):
        moves.append(pcb_live.file_path(live))
        assert not drag_tracks
        return placements, 0

    monkeypatch.setattr(server.SESSION, "board", lambda: opened)
    monkeypatch.setattr(pcb_live, "summary", lambda live: {"name": live.name})
    monkeypatch.setattr(pcb_live, "place", place)
    monkeypatch.setattr(server.board_edit, "place_footprints", _unexpected)
    restricted = server.project_placement_server(project)
    placements = [{"reference": "J1", "x": 10, "y": 15}]

    target = _call(restricted, "get_board_summary")["board"]
    assert target == str(first)
    assert _call(restricted, "place_footprints", board=target, placements=placements) == {
        "board": target, "live": True, "placed": placements,
    }
    opened = _board(second)
    refused = _call(restricted, "place_footprints", board=target, placements=placements)
    assert refused["error"] == "ToolInputError"
    assert "does not match" in refused["message"]
    target = _call(restricted, "get_board_summary")["board"]
    assert target == str(second)
    assert _call(restricted, "place_footprints", board=target, placements=placements)["live"]
    assert _call(restricted, "place_footprints", board=target, placements=placements,
                 drag_tracks=True)["error"] == "ToolInputError"
    assert moves == [str(first), str(second)]


@pytest.mark.parametrize("location", ["sibling", "symlink", "unsaved", "relative", "wrong_type"])
def test_reads_and_placement_refuse_unverified_boards(project, monkeypatch, location):
    outside = project.with_name("project-other") / "board.kicad_pcb"
    outside.parent.mkdir()
    outside.touch()
    path = project / "board.kicad_pcb"
    if location == "sibling":
        path = outside
    elif location == "symlink":
        try:
            path.symlink_to(outside)
        except OSError:
            pytest.skip("the platform cannot create a symlink")
    elif location == "relative":
        path.touch()
        monkeypatch.chdir(project)
        path = path.relative_to(project)
    elif location == "wrong_type":
        path.mkdir()
    monkeypatch.setattr(server.SESSION, "board", lambda: _board(path))
    monkeypatch.setattr(pcb_live, "summary", _unexpected)
    monkeypatch.setattr(pcb_live, "footprints", _unexpected)
    monkeypatch.setattr(pcb_live, "nets", _unexpected)
    monkeypatch.setattr(pcb_live, "place", _unexpected)
    monkeypatch.setattr(server.board_edit, "place_footprints", _unexpected)
    restricted = server.project_placement_server(project)

    for tool in ("get_board_summary", "list_footprints", "list_nets"):
        assert _call(restricted, tool)["error"] == "ToolInputError"
    out = _call(restricted, "place_footprints", board=str(project / "intended.kicad_pcb"), placements=[])
    assert out["error"] == "ToolInputError"


def test_no_editor_preserves_the_connection_error_without_a_file_edit(project, monkeypatch):
    def no_editor():
        raise NoEditorOpenError("No PCB editor")

    monkeypatch.setattr(server.SESSION, "board", no_editor)
    monkeypatch.setattr(server.board_edit, "place_footprints", _unexpected)
    restricted = server.project_placement_server(project)
    out = _call(restricted, "place_footprints", board=str(project / "board.kicad_pcb"), placements=[])
    assert out["error"] == "NoEditorOpenError"


def test_scoped_lists_preserve_filters_and_report_which_board_they_read(project, monkeypatch):
    path = project / "board.kicad_pcb"
    path.touch()
    monkeypatch.setattr(server.SESSION, "board", lambda: _board(path))
    monkeypatch.setattr(pcb_live, "footprints", lambda live: [
        {"reference": "R3", "value": "10k"}, {"reference": "J1", "value": "10k"},
        {"reference": "R2", "value": "10k"}, {"reference": "R1", "value": "100"},
    ])
    monkeypatch.setattr(pcb_live, "nets", lambda live: [{"name": "GND"}, {"name": "VDD"}, {"name": "GN2"}])
    restricted = server.project_placement_server(project)

    footprints = _call(restricted, "list_footprints", reference="R*", value="10k", limit=1)
    assert footprints["count"] == 2 and footprints["items"][0]["reference"] == "R2"
    nets = _call(restricted, "list_nets", name="GN*", limit=1)
    assert nets["count"] == 2 and nets["items"] == [{"name": "GN2"}]
    assert footprints["board"] == nets["board"] == str(path)


@pytest.mark.parametrize("args, env, message", [
    ([], {}, "exactly one root"),
    (["--root", "a", "--root", "b"], {}, "exactly one root"),
    (["--root", "a", "--allow-script"], {}, "scripting enabled"),
    ([], {"KICAD_MCP_ROOTS": "a", "KICAD_MCP_ENABLE_SCRIPT": "1"}, "scripting enabled"),
])
def test_invalid_scope_cannot_start(args, env, message, capsys):
    with pytest.raises(SystemExit):
        transport.parse(["--live-placement-only", *args], env)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("via_env", [False, True])
def test_stdio_exposes_only_scoped_tools_and_refuses_unknown_selectors(project, via_env):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KICAD_MCP_")}
    env["KICAD_API_SOCKET"] = f"ipc://{project / 'absent.sock'}"
    args = ["-m", "kicad_mcp", "--live-placement-only"]
    if via_env:
        env["KICAD_MCP_ROOTS"] = str(project)
    else:
        args.extend(["--root", str(project)])

    async def verify():
        params = StdioServerParameters(command=sys.executable, args=args, env=env)
        async with stdio_client(params) as (receive, send):
            async with ClientSession(receive, send) as session:
                await session.initialize()
                tools = {tool.name: tool for tool in (await session.list_tools()).tools}
                assert set(tools) == {"get_board_summary", "list_footprints", "list_nets", "place_footprints"}
                place = tools["place_footprints"]
                assert set(place.input_schema["required"]) == {"board", "placements"}
                assert place.annotations.destructive_hint
                assert tools["get_board_summary"].annotations.read_only_hint
                for name, kwargs in [
                    ("get_board_summary", {"path": str(project / "other.kicad_pcb")}),
                    ("place_footprints", {"board": str(project / "other.kicad_pcb"), "placements": [],
                                          "path": str(project / "another.kicad_pcb")}),
                ]:
                    result = await session.call_tool(name, kwargs)
                    assert result.is_error and "Unexpected arguments" in result.content[0].text
                result = await session.call_tool("run_kicad_script", {"code": "result = 1"})
                assert result.is_error
                assert not (await session.list_resources()).resources
                assert not (await session.list_prompts()).prompts

    asyncio.run(verify())
