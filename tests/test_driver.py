import functools
import http.server
import os
import shutil
import threading
from pathlib import Path

import pytest

from motage import project as proj
from motage import queue
from motage.flow.driver import FlowDriver
from motage.flow.errors import HardStop, ProfileLocked, UiDrift
from motage.flow.selectors import Selectors
from motage.schema import Shot

from .conftest import make_clip

FAKE = Path(__file__).parent / "fake_flow"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("site")
    shutil.copy(FAKE / "index.html", root / "index.html")
    make_clip(root / "clip.mp4", seconds=2)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *a, **k: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture
def driver_factory(tmp_path, server):
    drivers = []

    def make(query: str = "") -> FlowDriver:
        sel = Selectors.load(FAKE / "selectors.yaml")
        d = FlowDriver(sel, tmp_path / "profile", tmp_path / "debug", headless=True, pace=False,
                       base_url=f"{server}/index.html{query}")
        drivers.append(d.start())
        return d
    yield make
    for d in drivers:
        d.stop()


def test_run_submits_and_downloads(tmp_project, driver_factory):
    p = tmp_project(shots=[Shot(id="s01", prompt="a red fox in snow")], credit_budget=100)
    drv = driver_factory()
    summary = queue.run(p, drv, timeout_s=20)
    s = p.shot("s01")
    assert summary["submitted"] == ["s01"] and summary["generated"] == ["s01"]
    assert s.state == "generated" and len(s.takes) == 2
    assert all((p.dir / t.file).stat().st_size > 1000 for t in s.takes)
    from motage import credits
    assert p.credits_used == credits.cost_of(p.models.draft, "text", 2)
    assert "project=p1" in p.flow_project_url


def test_captcha_is_hard_stop(tmp_project, driver_factory):
    p = tmp_project(shots=[Shot(id="s01", prompt="x")], flow_project_url=None)
    drv = driver_factory("?captcha=1")
    p.flow_project_url = drv.base_url
    with pytest.raises(HardStop) as ei:
        queue.run(p, drv, timeout_s=5)
    assert ei.value.exit_code == 4
    assert p.shot("s01").state == "planned"  # nothing submitted


def test_renamed_button_is_ui_drift(tmp_project, driver_factory):
    p = tmp_project(shots=[Shot(id="s01", prompt="x")])
    drv = driver_factory("?drift=1")
    with pytest.raises(UiDrift) as ei:
        queue.run(p, drv, timeout_s=5)
    assert ei.value.key == "submit_button" and ei.value.exit_code == 3
    assert (ei.value.debug_dir / "screenshot.png").exists()
    assert (ei.value.debug_dir / "aria.yaml").exists()


class StubDriver:
    def __init__(self, clip: Path):
        self.clip, self.submits, self.downloads = clip, 0, []

    def open_project(self, url, title=""):
        return url or "stub://project"

    def submit(self, *a, **k):
        self.submits += 1
        return ["new-1", "new-2"]

    def wait_done(self, ids, timeout_s=0):
        return {i: "ready" for i in ids}

    def download(self, cid, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.clip, dest)
        self.downloads.append(cid)
        return dest


def test_resume_downloads_without_resubmitting(tmp_project, tmp_path):
    p = tmp_project(shots=[Shot(id="s01", prompt="x", state="submitted", pending_clip_ids=["c-1", "c-2"])])
    drv = StubDriver(make_clip(tmp_path / "c.mp4", 1))
    queue.run(p, drv)
    assert drv.submits == 0
    assert drv.downloads == ["c-1", "c-2"]
    assert p.shot("s01").state == "generated"
    assert proj.load("t1", p.dir.parent).shot("s01").pending_clip_ids == []


def test_chained_shot_waits_for_selection(tmp_project, tmp_path):
    p = tmp_project(shots=[Shot(id="s01", prompt="x"), Shot(id="s02", prompt="y", mode="frames", chain_from="s01")])
    drv = StubDriver(make_clip(tmp_path / "c.mp4", 1))
    summary = queue.run(p, drv)
    assert summary["waiting_chain"] == ["s02"] and drv.submits == 1


def test_profile_lock_detection(tmp_path):
    prof = tmp_path / "prof"
    prof.mkdir()
    (prof / "SingletonLock").symlink_to(f"host-{os.getpid()}")
    sel = Selectors.load(FAKE / "selectors.yaml")
    drv = FlowDriver(sel, prof, tmp_path / "dbg", headless=True, pace=False)
    with pytest.raises(ProfileLocked) as ei:
        drv.start()
    assert ei.value.exit_code == 2

    (prof / "SingletonLock").unlink()
    (prof / "SingletonLock").symlink_to("host-999999")
    from motage.flow.driver import _check_profile_unlocked
    _check_profile_unlocked(prof)  # stale lock should not raise
