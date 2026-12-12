import subprocess
import sys

import pytest

from aureon.tools.code import make_code_tools, safe_env, shell_args
from aureon.tools.files import Workspace, make_file_tools
from tests.helpers import runner


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return Workspace(root)


@pytest.fixture
def files(ws):
    return runner(make_file_tools(ws))


@pytest.fixture
def code(ws):
    return runner(make_code_tools(ws, shell="" if sys.platform == "win32" else "sh", default_timeout=30))


def test_write_read_list_search(ws, files):
    assert files("write_file", path="app/main.py", content="print('hi')\nx = 1\n").ok
    read = files("read_file", path="app/main.py")
    assert read.ok and "1  print('hi')" in read.output and "(2 lines)" in read.output
    assert "main.py" in files("list_directory", path="app").output
    assert "app/main.py" in files("list_directory", recursive=True).output.replace("\\", "/")
    found = files("search_files", query="X = 1")
    assert found.ok and "main.py:2" in found.output
    assert "No matches" in files("search_files", query="nothing here").output


def test_read_pages_and_errors(ws, files):
    (ws.root / "long.txt").write_text("\n".join(f"line {i}" for i in range(1, 11)))
    page = files("read_file", path="long.txt", start_line=3, max_lines=2)
    assert "line 3" in page.output and "line 5" not in page.output and "start_line=5" in page.output
    assert not files("read_file", path="missing.txt").ok
    (ws.root / "blob.bin").write_bytes(b"\x00\x01\x02")
    assert "binary" in files("read_file", path="blob.bin").output
    assert not files("search_files", query="(", regex=True).ok


def test_edit_file_needs_unique_text(ws, files):
    (ws.root / "a.py").write_text("x = 1\nx = 1\n")
    assert "2 times" in files("edit_file", path="a.py", old_text="x = 1", new_text="y").output
    assert not files("edit_file", path="a.py", old_text="zzz", new_text="y").ok
    assert files("edit_file", path="a.py", old_text="x = 1", new_text="y = 2", replace_all=True).ok
    assert (ws.root / "a.py").read_text() == "y = 2\ny = 2\n"


def test_windows_line_endings_are_kept(ws, files):
    path = ws.root / "win.py"
    path.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert files("edit_file", path="win.py", old_text="a = 1\nb = 2", new_text="a = 3\nb = 4").ok
    assert path.read_bytes() == b"a = 3\r\nb = 4\r\n"
    assert files("write_file", path="win.py", content="c = 5\n").ok
    assert path.read_bytes() == b"c = 5\r\n"
    assert files("write_file", path="unix.py", content="x\n").ok
    assert (ws.root / "unix.py").read_bytes() == b"x\n"


def test_write_preview_is_a_diff(ws):
    tools = {t.name: t for t in make_file_tools(ws)}
    (ws.root / "a.txt").write_text("old\n")
    preview = tools["write_file"].preview_of({"path": "a.txt", "content": "new\n"})
    assert "-old" in preview and "+new" in preview
    assert tools["write_file"].target_of({"path": "a.txt"}) == str(ws.root / "a.txt")


def test_run_python_reports_output_and_failures(code):
    ok = code("run_python", code="print(6 * 7)")
    assert ok.ok and "42" in ok.output
    bad = code("run_python", code="raise SystemExit(3)")
    assert not bad.ok and "3" in bad.output


def test_run_python_times_out(code):
    result = code("run_python", code="import time\ntime.sleep(10)", timeout=1)
    assert not result.ok and "time limit" in result.output.lower()


def test_secrets_are_not_passed_to_child_processes(monkeypatch, code):
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")
    monkeypatch.setenv("AUREON_HARMLESS", "fine")
    env = safe_env()
    assert "GROQ_API_KEY" not in env and env.get("AUREON_HARMLESS") == "fine"
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "http.extraHeader")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "Authorization: secret")
    assert not any(k.startswith("GIT_CONFIG_") for k in safe_env())
    out = code("run_python", code="import os; print(os.environ.get('GROQ_API_KEY', 'gone'))").output
    assert "gone" in out


@pytest.mark.skipif(sys.platform == "win32", reason="uses the POSIX shell")
def test_run_command_in_workspace(ws, code):
    result = code("run_command", command="echo hello && pwd")
    assert result.ok and "hello" in result.output and str(ws.root) in result.output
    assert not code("run_command", command="exit 4").ok


def test_shell_args_for_windows_shells():
    assert shell_args("dir", "powershell")[:2] == ["powershell", "-NoProfile"]
    assert shell_args("dir", "cmd") == ["cmd", "/d", "/c", "dir"]


def test_run_tests_on_a_small_project(ws, code):
    proj = ws.root / "proj"
    proj.mkdir()
    (proj / "test_math.py").write_text("def test_add():\n    assert 1 + 1 == 2\n")
    passed = code("run_tests", path="proj")
    assert passed.ok and "All tests passed" in passed.output
    (proj / "test_math.py").write_text("def test_add():\n    assert 1 + 1 == 3\n")
    failed = code("run_tests", path="proj")
    assert not failed.ok and "1 failed" in failed.output


def test_git_info_reads_a_repo(ws, code):
    repo = ws.root / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.email=a@b.c", "-c", "user.name=T", "commit", "-q", "--allow-empty", "-m", "first commit")
    (repo / "new.txt").write_text("x")
    assert "new.txt" in code("git_info", path="repo").output
    assert "first commit" in code("git_info", path="repo", what="log").output
    assert not code("git_info", path="repo", what="show", ref="--output=x").ok
