"""Playwright driver for Google Flow (spec §5.2).

Every locator comes from flow_selectors.yaml. When a locator fails the driver
first checks for hard-stop conditions, then dumps evidence and raises UiDrift.
"""
from __future__ import annotations

import base64
import os
import random
import re
import time
from pathlib import Path

from .errors import FlowTimeout, HardStop, ProfileLocked, UiDrift
from .selectors import Selectors, build

ROLES = ["option", "menuitemradio", "menuitem", "radio", "tab", "button", "combobox"]

JS_IDS = """(tiles, cfg) => tiles.map(t => {
  const el = cfg.child ? t.querySelector(cfg.child) : t;
  if (!el) return null;
  let v = el.getAttribute(cfg.attr);
  if (v && cfg.regex) { const m = v.match(new RegExp(cfg.regex)); v = m ? (m[1] || m[0]) : null; }
  return v;
})"""

JS_STATE = """(tiles, cfg) => tiles.map(t => {
  if (cfg.failed && (t.querySelector(cfg.failed) ||
      (cfg.failed_text && new RegExp(cfg.failed_text, 'i').test(t.innerText || '')))) return 'failed';
  if (t.querySelector(cfg.ready)) return 'ready';
  return 'pending';
})"""

JS_FETCH = """async (url) => {
  const r = await fetch(url); const b = await r.arrayBuffer();
  let s = ''; const a = new Uint8Array(b);
  for (let i = 0; i < a.length; i += 0x8000) s += String.fromCharCode.apply(null, a.subarray(i, i + 0x8000));
  return btoa(s);
}"""


def _check_profile_unlocked(profile_dir: Path) -> None:
    lock = profile_dir / "SingletonLock"
    if not lock.is_symlink():
        return
    try:
        pid = int(os.readlink(lock).rsplit("-", 1)[-1])
    except ValueError:
        return
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    except PermissionError:
        pass
    raise ProfileLocked(
        f"Chrome (PID {pid}) is still using {profile_dir}. Quit that Chrome (Cmd+Q) and retry."
    )


class FlowDriver:
    def __init__(self, sel: Selectors, profile_dir: Path, debug_root: Path,
                 headless: bool = False, pace: bool = True, base_url: str | None = None,
                 real_keychain: bool = False):
        self.sel = sel
        self.real_keychain = real_keychain
        self.profile_dir = Path(profile_dir)
        self.debug_root = Path(debug_root)
        self.headless = headless
        self.pace = pace
        self.base_url = base_url or sel.base_url
        self._pw = None
        self.ctx = None
        self.page = None

    # ---------- lifecycle ----------
    def start(self) -> "FlowDriver":
        from playwright.sync_api import sync_playwright

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        _check_profile_unlocked(self.profile_dir)
        self._pw = sync_playwright().start()
        self.ctx = self._pw.chromium.launch_persistent_context(
            str(self.profile_dir), channel="chrome", headless=self.headless,
            accept_downloads=True, no_viewport=True,
            # The profile is signed in through a normal Chrome window (`motage login`), whose
            # cookies are encrypted with the real macOS keychain; Playwright's mock keychain can't read them.
            ignore_default_args=["--use-mock-keychain"] if self.real_keychain else None,
        )
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()
        self.page.set_default_timeout(int(self.sel.pacing.get("locator_timeout_ms", 15000)))
        return self

    def stop(self) -> None:
        if self.ctx:
            self.ctx.close()
        if self._pw:
            self._pw.stop()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ---------- primitives ----------
    def wait(self, lo: float | None = None, hi: float | None = None) -> None:
        if not self.pace:
            return
        lo = self.sel.pacing.get("min_delay_s", 1.5) if lo is None else lo
        hi = self.sel.pacing.get("max_delay_s", 4.0) if hi is None else hi
        time.sleep(random.uniform(lo, hi))

    def dump(self, step: str) -> Path:
        slug = re.sub(r"\W+", "_", step)
        d = self.debug_root / f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}"
        d.mkdir(parents=True, exist_ok=True)
        try:
            self.page.screenshot(path=str(d / "screenshot.png"), full_page=True)
            (d / "page.html").write_text(self.page.content(), encoding="utf-8")
            (d / "aria.yaml").write_text(self.page.locator("body").aria_snapshot(), encoding="utf-8")
            (d / "url.txt").write_text(self.page.url)
        except Exception as e:  # evidence is best-effort
            (d / "dump_error.txt").write_text(repr(e))
        return d

    def check_hard_stop(self) -> None:
        hs = self.sel.hard_stop
        url = self.page.url
        for pat in hs.get("url_patterns", []):
            if re.search(pat, url, re.I):
                raise HardStop(f"page redirected to {url}", self.dump("hard_stop"))
        for spec in hs.get("selectors", []):
            loc = build(self.page, spec)
            try:
                if loc.count() and loc.first.is_visible():
                    raise HardStop(f"blocking element detected ({spec})", self.dump("hard_stop"))
            except HardStop:
                raise
            except Exception:
                continue
        for frame in self.page.frames:
            for pat in hs.get("frame_url_patterns", []):
                if re.search(pat, frame.url or "", re.I):
                    raise HardStop(f"verification frame detected ({frame.url})", self.dump("hard_stop"))

    def find(self, key: str, step: str, timeout_ms: int | None = None, scope=None):
        scope = scope or self.page
        specs = self.sel.specs(key)
        if not specs:
            raise UiDrift(step, key, self.dump(f"{step}_unconfigured_{key}"))
        total = timeout_ms or int(self.sel.pacing.get("locator_timeout_ms", 15000))
        per = max(1000, total // len(specs))
        for spec in specs:
            loc = build(scope, spec).first
            try:
                loc.wait_for(state="visible", timeout=per)
                return loc
            except Exception:
                continue
        self.check_hard_stop()
        raise UiDrift(step, key, self.dump(step))

    def click(self, key: str, step: str) -> None:
        self.find(key, step).click()
        self.wait(0.4, 1.2)

    def choose(self, menu_key: str, group: str, value: str, step: str) -> None:
        """Open an optional menu and pick the option whose label maps from `value`."""
        label = self.sel.option(group, value)
        if not label:
            return
        if self.sel.has(menu_key):
            self.click(menu_key, step)
        pat = re.compile(re.escape(label), re.I)
        for role in ROLES:
            loc = self.page.get_by_role(role, name=pat)
            if loc.count() and loc.first.is_visible():
                loc.first.click()
                self.wait(0.4, 1.0)
                return
        loc = self.page.get_by_text(pat)
        if loc.count() and loc.first.is_visible():
            loc.first.click()
            self.wait(0.4, 1.0)
            return
        self.check_hard_stop()
        raise UiDrift(step, f"options.{group}.{value}", self.dump(step))

    # ---------- tiles ----------
    def _tiles(self):
        spec = self.sel.specs("result_tile")
        if not spec:
            raise UiDrift("tiles", "result_tile", self.dump("tiles_unconfigured"))
        return build(self.page, spec[0])

    def clip_ids(self) -> list[str]:
        cfg = self.sel.data.get("tile_id", {"attr": "data-clip-id"})
        ids = self._tiles().evaluate_all(JS_IDS, cfg)
        return [i for i in ids if i]

    def tile_states(self) -> dict[str, str]:
        cfg_id = self.sel.data.get("tile_id", {"attr": "data-clip-id"})
        cfg_st = self.sel.data.get("tile_state", {"ready": "video[src]"})
        tiles = self._tiles()
        ids = tiles.evaluate_all(JS_IDS, cfg_id)
        states = tiles.evaluate_all(JS_STATE, cfg_st)
        return {i: s for i, s in zip(ids, states) if i}

    def tile(self, clip_id: str):
        ids = self._tiles().evaluate_all(JS_IDS, self.sel.data.get("tile_id", {"attr": "data-clip-id"}))
        if clip_id not in ids:
            raise UiDrift("locate_tile", f"tile:{clip_id}", self.dump("locate_tile"))
        return self._tiles().nth(ids.index(clip_id))

    # ---------- high level ----------
    def open_project(self, url: str | None, title: str = "") -> str:
        target = url or self.base_url
        self.page.goto(target, wait_until="domcontentloaded")
        self.wait()
        self.check_hard_stop()
        if not url:
            before = self.page.url
            self.click("new_project_button", "new_project")
            deadline = time.time() + 30
            while self.page.url == before and time.time() < deadline:
                time.sleep(0.5)
            self.wait()
        self.find("prompt_input", "open_project")
        return self.page.url

    def _upload(self, files: list[Path], step: str) -> None:
        for f in files:
            if self.sel.has("add_ref_button"):
                with self.page.expect_file_chooser() as fc:
                    self.click("add_ref_button", step)
                fc.value.set_files(str(f))
            else:
                self.find("file_input", step, timeout_ms=5000).set_input_files(str(f))
            self.wait()
            if self.sel.has("upload_confirm"):
                try:
                    self.find("upload_confirm", step, timeout_ms=8000).click()
                except UiDrift:
                    pass
            self.wait()

    def submit(self, prompt: str, mode: str, model: str, aspect: str, takes: int,
               refs: list[Path] | None = None, first_frame: Path | None = None) -> list[str]:
        step = "submit"
        self.check_hard_stop()
        self.choose("mode_menu", "mode", mode, step)
        if self.sel.has("settings_button"):
            self.click("settings_button", step)
        self.choose("aspect_menu", "aspect", aspect, step)
        self.choose("outputs_menu", "outputs", str(takes), step)
        self.choose("model_menu", "model", model, step)
        if self.sel.has("settings_button"):
            self.page.keyboard.press("Escape")
            self.wait(0.3, 0.8)
        files = ([first_frame] if first_frame else []) + list(refs or [])
        if files:
            self._upload(files, step)
        before = set(self.clip_ids())
        box = self.find("prompt_input", step)
        box.click()
        box.fill(prompt)
        self.wait()
        self.click("submit_button", step)
        deadline = time.time() + float(self.sel.pacing.get("tile_appear_s", 60))
        new: list[str] = []
        while time.time() < deadline:
            self.check_hard_stop()
            new = [i for i in self.clip_ids() if i not in before]
            if len(new) >= takes:
                break
            time.sleep(1.0)
        if not new:
            raise UiDrift("submit_wait_tiles", "result_tile", self.dump("submit_wait_tiles"))
        self.wait()
        return new[:takes]

    def wait_done(self, ids: list[str], timeout_s: float = 420) -> dict[str, str]:
        deadline = time.time() + timeout_s
        while True:
            self.check_hard_stop()
            states = self.tile_states()
            cur = {i: states.get(i, "missing") for i in ids}
            if all(v in ("ready", "failed") for v in cur.values()):
                return cur
            if time.time() > deadline:
                raise FlowTimeout(f"generation not finished after {timeout_s}s: {cur}")
            time.sleep(float(self.sel.pacing.get("poll_s", 5)))

    def download(self, clip_id: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tile = self.tile(clip_id)
        if self.sel.has("download_button"):
            tile.hover()
            self.wait(0.3, 0.8)
            if self.sel.has("tile_menu_button"):
                self.find("tile_menu_button", "download", scope=tile).click()
                self.wait(0.3, 0.8)
            with self.page.expect_download(timeout=120_000) as dl:
                self.find("download_button", "download").click()
                if self.sel.has("download_option"):
                    self.find("download_option", "download").click()
            dl.value.save_as(str(dest))
            return dest
        media = tile.locator("video[src], img[src]").first
        src = media.get_attribute("src") or ""
        if not src:
            raise UiDrift("download", "media_src", self.dump("download"))
        if src.startswith("http"):
            resp = self.ctx.request.get(src)
            if not resp.ok:
                raise UiDrift("download", f"http {resp.status}", self.dump("download"))
            dest.write_bytes(resp.body())
        else:
            dest.write_bytes(base64.b64decode(self.page.evaluate(JS_FETCH, src)))
        return dest
