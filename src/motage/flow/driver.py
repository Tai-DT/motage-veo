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

ROLES = ["radio", "option", "menuitemradio", "menuitem", "tab", "button", "combobox"]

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
            # Plain Chrome login encrypts cookies with macOS keychain; mock keychain can't decrypt them.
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
                    try:
                        if not frame.frame_element().is_visible():
                            continue
                    except Exception:
                        pass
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

    def _dismiss_backdrops(self) -> None:
        self.check_hard_stop()
        for _ in range(3):
            bd = self.page.locator(".cdk-overlay-backdrop-showing")
            dlg = self.page.get_by_role("dialog")
            has_dlg = bool(dlg.count() and dlg.first.is_visible())
            if not bd.count() and not has_dlg:
                return
            self.page.keyboard.press("Escape")
            time.sleep(0.3)
            if has_dlg and dlg.count() and dlg.first.is_visible():
                close = dlg.first.get_by_role("button", name=re.compile("đóng|close|huỷ|cancel", re.I))
                if close.count() and close.first.is_visible():
                    close.first.click(force=True)
                    time.sleep(0.3)
            if bd.count():
                try:
                    bd.first.click(position={"x": 5, "y": 5}, force=True)
                    time.sleep(0.3)
                except Exception:
                    pass

    def click(self, key: str, step: str) -> None:
        loc = self.find(key, step)
        try:
            loc.click()
        except Exception:
            self.check_hard_stop()
            raise UiDrift(step, key, self.dump(step))
        self.wait(0.4, 1.2)

    def choose(self, menu_key: str, group: str, value: str, step: str) -> None:
        """Open an optional menu and pick the option whose label maps from `value`."""
        label = self.sel.option(group, value)
        if not label:
            return
        if self.sel.has(menu_key):
            self.click(menu_key, step)
        pat = re.compile(re.escape(label), re.I)
        for exact in (True, False):
            for role in ROLES:
                loc = self.page.get_by_role(role, name=label if exact else pat, exact=exact)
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

    def _pending_count(self) -> int:
        if not self.sel.has("pending_tile"):
            return 0
        return build(self.page, self.sel.specs("pending_tile")[0]).count()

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
    def _clear_overlays(self) -> None:
        if self.page.get_by_role("dialog").count() and self.sel.has("dismiss_modal"):
            dlg = self.page.get_by_role("dialog").first
            if dlg.is_visible():
                try:
                    self.find("dismiss_modal", "open_project", timeout_ms=2000, scope=dlg).click()
                except UiDrift:
                    self.page.keyboard.press("Escape")
                self.wait(0.5, 1.0)
        if self.sel.has("agent_panel_marker") and self.sel.has("close_agent_panel"):
            marker = build(self.page, self.sel.specs("agent_panel_marker")[0])
            if marker.count() and marker.first.is_visible():
                self.click("close_agent_panel", "close_agent_panel")
        if self.sel.has("agent_toggle"):
            tog = build(self.page, self.sel.specs("agent_toggle")[0])
            if tog.count() and tog.first.is_visible() and tog.first.get_attribute("aria-pressed") == "true":
                tog.first.click()
                self.wait(0.5, 1.0)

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
        self._clear_overlays()
        self.find("prompt_input", "open_project")
        return self.page.url

    def _upload_one(self, f: Path, trigger_key: str, step: str) -> None:
        if self.sel.has("upload_button"):
            self.click(trigger_key, step)
            with self.page.expect_file_chooser(timeout=10_000) as fc:
                self.find("upload_button", step).click()
            fc.value.set_files(str(f.resolve()))
            self.wait(1.0, 2.0)
            if self.sel.has("upload_agree_button"):
                agree = build(self.page, self.sel.specs("upload_agree_button")[0])
                if agree.count() and agree.first.is_visible():
                    agree.first.click()
                    self.wait(1.0, 2.0)
            # Wait for upload to finish so the newly uploaded option is selectable and Add is enabled.
            opt = self.page.get_by_role("option", name=re.compile(re.escape(f.name), re.I))
            deadline = time.time() + 45
            while time.time() < deadline:
                if opt.count():
                    txt = opt.first.inner_text()
                    if not re.search(r"đang tải|uploading", txt, re.I):
                        opt.first.click()
                        break
                time.sleep(0.5)
            if self.sel.has("upload_confirm"):
                btn = self.find("upload_confirm", step)
                deadline = time.time() + 30
                while not btn.is_enabled() and time.time() < deadline:
                    time.sleep(0.4)
                btn.click()
            self.wait()
            return
        if self.sel.has("add_ref_button"):
            with self.page.expect_file_chooser() as fc:
                self.click(trigger_key, step)
            fc.value.set_files(str(f))
        else:
            self.find("file_input", step, timeout_ms=5000).set_input_files(str(f))
        self.wait()

    def _upload(self, refs: list[Path], first_frame: Path | None, mode: str, step: str) -> None:
        if first_frame:
            key = "frames_start_button" if (mode == "frames" and self.sel.has("frames_start_button")) else "add_ref_button"
            self._upload_one(first_frame, key, step)
        for f in refs:
            self._upload_one(f, "add_ref_button", step)

    def submit(self, prompt: str, mode: str, model: str, aspect: str, takes: int,
               refs: list[Path] | None = None, first_frame: Path | None = None) -> list[str]:
        step = "submit"
        self.check_hard_stop()
        if self.sel.has("settings_button"):
            self._dismiss_backdrops()
            self.click("settings_button", step)
            self.choose("media_type_menu", "media_type", "image" if mode == "image" else "video", step)
            if mode != "image":
                self.choose("mode_menu", "mode", mode, step)
            self.choose("model_menu", "model", model, step)
            self.choose("aspect_menu", "aspect", aspect, step)
            self.choose("outputs_menu", "outputs", str(takes), step)
            self._dismiss_backdrops()
            # Ensure settings popover itself (which may not have a backdrop) is closed before typing.
            if self.page.get_by_role("radio").count():
                self.page.keyboard.press("Escape")
                time.sleep(0.3)
            self.wait(0.3, 0.8)
        else:
            self.choose("mode_menu", "mode", mode, step)
            self.choose("aspect_menu", "aspect", aspect, step)
            self.choose("outputs_menu", "outputs", str(takes), step)
            self.choose("model_menu", "model", model, step)

        self._upload(list(refs or []), first_frame, mode, step)

        before_ids = set(self.clip_ids())
        before_pending = self._pending_count()
        box = self.find("prompt_input", step)
        box.click()
        box.fill(prompt)
        self.wait(0.4, 1.0)
        self.click("submit_button", step)

        appear_deadline = time.time() + float(self.sel.pacing.get("tile_appear_s", 60))
        new: list[str] = []
        saw_pending = False
        while time.time() < appear_deadline:
            self.check_hard_stop()
            new = [i for i in self.clip_ids() if i not in before_ids]
            if len(new) >= takes:
                return new[:takes]
            if self._pending_count() > before_pending:
                saw_pending = True
                break
            time.sleep(1.0)
        if not new and not saw_pending:
            raise UiDrift("submit_wait_tiles", "result_tile", self.dump("submit_wait_tiles"))

        # Flow assigns media src/id only when pending tiles complete.
        ready_deadline = time.time() + float(self.sel.pacing.get("tile_ready_s", 420))
        while time.time() < ready_deadline:
            self.check_hard_stop()
            new = [i for i in self.clip_ids() if i not in before_ids]
            if len(new) >= takes:
                return new[:takes]
            if saw_pending and self._pending_count() <= before_pending:
                time.sleep(2.0)
                new = [i for i in self.clip_ids() if i not in before_ids]
                break
            time.sleep(float(self.sel.pacing.get("poll_s", 5)))
        if not new:
            raise FlowTimeout("submitted generation produced no completed clips")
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
            self._dismiss_backdrops()
            for attempt in range(2):
                self.page.mouse.move(10, 10)
                time.sleep(0.2)
                tile.scroll_into_view_if_needed()
                box = tile.bounding_box()
                if box:
                    self.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                else:
                    tile.hover()
                self.wait(0.5, 0.9)
                if not self.sel.has("tile_menu_button"):
                    break
                try:
                    menu_btn = self.find("tile_menu_button", "download", timeout_ms=4000, scope=tile)
                    break
                except UiDrift:
                    if attempt == 1:
                        raise
                    self._dismiss_backdrops()
            if self.sel.has("tile_menu_button"):
                for _ in range(3):
                    menu_btn.click(force=True)
                    time.sleep(0.5)
                    if menu_btn.get_attribute("aria-expanded") == "true" or self.page.get_by_role("menu").count():
                        break
                    if box:
                        self.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                        time.sleep(0.3)
                self.wait(0.3, 0.6)
            dl_btn = self.find("download_button", "download")
            if self.sel.has("download_option"):
                dl_btn.hover()
                self.wait(0.5, 0.8)
                with self.page.expect_download(timeout=120_000) as dl:
                    self.find("download_option", "download").click()
            else:
                with self.page.expect_download(timeout=120_000) as dl:
                    dl_btn.click()
            dl.value.save_as(str(dest))
            self.page.keyboard.press("Escape")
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
