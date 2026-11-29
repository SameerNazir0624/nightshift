import subprocess
import sys
import threading
import time

import pytest

from nightshift import runner
from nightshift.killswitch import KillSwitch, KillSwitchTriggered


def test_trigger_and_reset(tmp_path):
    ks = KillSwitch(tmp_path / ".kill")
    assert not ks.is_set()
    ks.trigger("test")
    assert ks.is_set() and (tmp_path / ".kill").exists()
    with pytest.raises(KillSwitchTriggered):
        ks.check()
    ks.reset()
    assert not ks.is_set()
    ks.check()  # does not raise


def test_sentinel_file_from_another_process_engages_it(tmp_path):
    ks = KillSwitch(tmp_path / ".kill")
    (tmp_path / ".kill").write_text("pulled by hand\n")
    with pytest.raises(KillSwitchTriggered, match="pulled by hand"):
        ks.check()


def test_runner_finishes_normally(tmp_path):
    res = runner.run([sys.executable, "-c", "print('hi')"], cwd=tmp_path, timeout_s=20)
    assert res.returncode == 0 and "hi" in res.stdout and not res.killed


def test_runner_times_out(tmp_path):
    start = time.monotonic()
    res = runner.run([sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path, timeout_s=0.5)
    assert res.timed_out and res.returncode is None
    assert time.monotonic() - start < 10


def test_kill_switch_cancels_a_running_tool_call(tmp_path):
    ks = KillSwitch(tmp_path / ".kill")
    threading.Timer(0.5, ks.trigger, args=("mid-run kill",)).start()
    start = time.monotonic()
    res = runner.run([sys.executable, "-c", "import time; time.sleep(30)"],
                     cwd=tmp_path, timeout_s=60, kill=ks)
    assert res.killed and res.returncode is None
    assert time.monotonic() - start < 10  # cancelled, not finished


def test_taskkill_nonzero_falls_back_to_proc_kill(tmp_path, monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, returncode=1, stdout=b"", stderr=b"access denied")

    monkeypatch.setattr(runner.os, "name", "nt")
    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    start = time.monotonic()
    res = runner.run([sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path, timeout_s=0.3)
    assert res.timed_out and res.returncode is None
    assert calls and calls[0][0] == "taskkill"
    assert time.monotonic() - start < 10


def test_prompt_termination_reaps_process(tmp_path):
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=str(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    start = time.monotonic()
    out, err = runner._terminate_and_collect(proc, timeout_s=2.0)
    assert time.monotonic() - start < 5
    assert proc.poll() is not None
    assert out == "" and err == ""
