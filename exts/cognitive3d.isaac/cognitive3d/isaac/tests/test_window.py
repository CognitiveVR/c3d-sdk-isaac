"""The window in Isaac Sim, clicked through as a user would, against the local stand-in for C3D (tests/fake_c3d.py, on
PYTHONPATH from tools/test_ext.sh, which also gives Kit an empty record and turns the OS keyring off)."""
import json
import os
import shutil
import time
from pathlib import Path

import omni.kit.test
import omni.kit.ui_test as ui_test
import omni.ui

REPO = Path(__file__).resolve().parents[5]
FIX = REPO / "tests" / "fixtures"
W = "Cognitive3D"
KEYS = ("C3D_DATA_HOST", "C3D_API_HOST", "C3D_PROJECT_ID", "C3D_ORG_API_KEY", "C3D_APPLICATION_API_KEY",
        "C3D_DEVELOPER_API_KEY")


def widgets(kind, name=None, text=None):
    """The window's widgets of this kind that can be seen, by name and the text they show."""
    out = ui_test.find_all(f"{W}//Frame/**/{kind}[*]")
    return [w for w in out if w.widget.visible and _shown(w.widget)
            and (name is None or w.widget.name == name) and (text is None or text in w.widget.text)]


def _shown(widget):
    """visible all the way up: a widget on the tab that isn't showing reports visible itself."""
    try:
        return widget.computed_width > 0 and widget.computed_height > 0
    except AttributeError:
        return True


def dump():
    """What the window holds, for a failing assertion."""
    out = []
    for kind in ("StringField", "Button", "Label"):
        for w in ui_test.find_all(f"{W}//Frame/**/{kind}[*]"):
            text = getattr(w.widget, "text", "")
            out.append(f"{kind}:{w.widget.name}:{w.widget.visible}:{w.widget.computed_width:.0f}:{text[:40]}")
    return out


async def to_uploads():
    """Uploads, the panel's one page while the Import tab is hidden: shown, its list redrawn now."""
    omni.ui.Workspace.get_window(W)._go("Uploads")
    await ui_test.human_delay(5)


async def open_settings():
    """Settings: the folded section at the foot of the Uploads page, opened."""
    await to_uploads()
    for f in ui_test.find_all(f"{W}//Frame/**/CollapsableFrame[*]"):
        if f.widget.name == "settings":
            f.widget.collapsed = False
    await ui_test.human_delay(5)


def frames(name, words=None):
    """The window's collapsible sections of this name (scene, file, settings...) that can be seen, by their title."""
    out = ui_test.find_all(f"{W}//Frame/**/CollapsableFrame[*]")
    return [f.widget for f in out if f.widget.name == name and f.widget.visible and _shown(f.widget)
            and (words is None or words in f.widget.title)]


async def unfold(name, words, seconds=10):
    assert await until(lambda: frames(name, words), seconds), f"no {name} section {words}"
    frames(name, words)[0].collapsed = False
    await ui_test.human_delay(5)


def boxes():
    """Settings > Uploads' models drop-down on boxes (its Apply sets the models too): no Isaac Sim child in a test."""
    widgets("ComboBox", "models")[0].widget.model.get_item_value_model().set_value(1)  # full, boxes, off


def menu_items(widget):
    """The MenuItems under a menu, at any depth."""
    out = []
    for child in omni.ui.Inspector.get_children(widget):
        out += [child] if isinstance(child, omni.ui.MenuItem) else menu_items(child)
    return out


def tip(name):
    """The tooltip of the icon frame with this name (an icon's tooltip sits on an unstyled frame)."""
    out = [f.widget for f in ui_test.find_all(f"{W}//Frame/**/Frame[*]") if f.widget.name == name and _shown(f.widget)]
    return out[0].tooltip if out else ""


def info(name):
    """The tooltip of the info icon with this name, or "" when it isn't shown."""
    icons = widgets("Image", name)
    return icons[0].widget.tooltip if icons else ""


async def until(cond, seconds):
    """Whether cond() comes true within the time, looked at once more at the end: one long frame (Kit compiling
    shaders, say) can outlast the time while what it waits for has already happened."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if cond():
            return True
        await ui_test.human_delay(5)
    return bool(cond())


async def click(kind, name=None, text=None, seconds=10):
    """Presses the first such button once it can be seen: its own clicked_fn, so the test doesn't depend on where Kit
    docks the window and what else lies over it."""
    assert await until(lambda: widgets(kind, name, text), seconds), f"no {kind} {name or ''} {text or ''} to click"
    widgets(kind, name, text)[0].widget.call_clicked_fn()
    await ui_test.human_delay(5)


async def type_into(name, text, seconds=10):
    assert await until(lambda: widgets("StringField", name), seconds), f"no field {name}"
    widgets("StringField", name)[0].widget.model.set_value(text)
    await ui_test.human_delay(2)


class TestWindow(omni.kit.test.AsyncTestCase):
    async def setUp(self):
        from fake_c3d import FakeC3D

        from cognitive3d.isaac.extension import get_instance

        self.fake = FakeC3D()
        self.saved = {k: os.environ.get(k) for k in KEYS}
        for k in KEYS:
            os.environ.pop(k, None)
        # a user's three keys, as environment variables: the project comes from the Developer Key
        os.environ.update({"C3D_DATA_HOST": self.fake.url, "C3D_API_HOST": self.fake.url,
                           "C3D_DEVELOPER_API_KEY": "d", "C3D_APPLICATION_API_KEY": "k", "C3D_ORG_API_KEY": "o"})
        self.ext = get_instance()
        self.ext.worker.poke()
        window = omni.ui.Workspace.get_window(W)
        if window is None or not window.visible:
            omni.ui.Workspace.show_window(W, True)  # as Window > Cognitive3D does; Kit's menu may not be ready yet
            await ui_test.human_delay(10)
            if omni.ui.Workspace.get_window(W) is None:
                await ui_test.menu_click(f"Window/{W}")
        await ui_test.human_delay(10)
        omni.ui.Workspace.get_window(W).refresh_now()
        await to_uploads()

    async def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.fake.close()

    async def test_a_folder_added_in_settings_uploads_and_shows_its_sessions(self):
        from cognitive3d_isaac.panel import Panel

        self.assertTrue(widgets("Label", "status_line"))
        runs = Path(os.environ["XDG_DATA_HOME"]).parent / "runs"
        shutil.rmtree(runs, ignore_errors=True)
        shutil.copytree(FIX / "episode_recorder" / "gen3", runs / "gen3")
        os.utime(next((runs / "gen3").glob("*.hdf5")), (0, 0))
        Panel().set_models("boxes")  # no Isaac Sim child run in a test

        await open_settings()
        self.assertTrue(await until(lambda: widgets("Label", "account", "Uploading to Robots (project 719); keys "
                                                                        "from environment variables"), 10),
                        [w.widget.text for w in widgets("Label", "account")])
        await type_into("session_name", "  gen3 pick ")
        boxes()
        await click("Button", "apply_uploads")
        self.assertTrue(widgets("Label", "message", 'models boxes; sessions named "gen3 pick"'), dump())
        await type_into("new_folder", str(runs))
        await click("Button", "add_folder")
        self.assertTrue(await until(lambda: widgets("Label", "waiting", "1 file is already in runs"), 10),
                        [w.widget.text for w in widgets("Label", "message") + widgets("Label", "folder")])
        await click("Button", "confirm_existing")
        self.assertTrue(await until(lambda: not widgets("Label", "waiting"), 5), dump())  # the question goes
        await click("Button", "copy_folder")  # the path beside it, for Episode Recorder's Output Dir
        try:
            from omni.kit import clipboard

            pasted = clipboard.paste()
        except Exception:  # noqa: BLE001 - no clipboard on a headless machine: the click didn't raise, that's all
            pasted = None
        if pasted is not None:
            self.assertEqual(pasted, str(runs))

        await to_uploads()
        ok = await until(lambda: widgets("Image", "file_uploaded"), 240)
        self.assertTrue(ok, [f.title for f in frames("file")] + list(self.ext.worker.lines)[-10:])
        self.assertEqual(len(self.fake.sessions), 3)
        self.assertEqual({s["properties"]["c3d.sessionname"] for s in self.fake.sessions.values()}, {"gen3 pick"})
        self.assertTrue(await until(lambda: widgets("Label", "status_line", "watching 1 folder"), 10), dump())
        # the scene on top: gen3, its version and model, its buttons; the file under it, its episodes under that
        # the scene's facts behind its info icon, its two open icons in its header
        self.assertTrue(await until(lambda: "version 1" in tip("scene_info_tip"), 10), dump())
        self.assertTrue(frames("scene", "gen3"), dump())
        self.assertIn("Episode Recorder · version 1 · gen3 (boxes) · 1 file · 3 sessions · last upload",
                      tip("scene_info_tip"))
        self.assertFalse(widgets("Label", "scene_info"))  # no line of facts under the name
        # what each level is, and how many: the scenes, a scene's files, a file's episodes
        self.assertEqual([w.widget.text for w in widgets("Label", "scenes_title")], ["Scenes (1)"])
        self.assertEqual([w.widget.text for w in widgets("Label", "scene_files")], ["1 file"])
        self.assertEqual([w.widget.text for w in widgets("Label", "file_episodes")], ["3 episodes"])
        # its View drop-down: View in Cognitive3D and, for Episode Recorder, View in Isaac Sim
        import webbrowser

        window = omni.ui.Workspace.get_window(W)
        scene = frames("scene", "gen3")[0]
        await widgets("ZStack", "scene_view")[0].click()  # a real click on the header's drop-down
        await ui_test.human_delay(5)
        self.assertFalse(scene.collapsed)  # it opened the menu, and didn't fold the scene
        items = {m.text: m for m in menu_items(window._menu)}
        self.assertEqual(list(items), ["View in Cognitive3D", "View in Isaac Sim"])
        opened, real_open = [], webbrowser.open
        webbrowser.open = opened.append
        stages = []
        window._open_stage = stages.append  # not Isaac Sim's File > Open in a test
        try:
            items["View in Cognitive3D"].call_triggered_fn()
            items["View in Isaac Sim"].call_triggered_fn()
        finally:
            webbrowser.open = real_open
            del window._open_stage
            window._menu.hide()
        self.assertEqual(len(opened), 1)
        self.assertIn("/v3/scenes/", opened[0])
        self.assertEqual(stages, [str(runs / "gen3" / "stage_snapshot.usd")])
        # first drawn before its upload: open, and the upload's end doesn't fold it
        self.assertFalse(frames("file", "gen3/episode_")[0].collapsed)
        window.folds.clear()  # the panel opened again: a file uploaded already is drawn folded
        window._redraw(window._uploads_frame, window._uploads)
        self.assertTrue(await until(lambda: frames("file", "gen3/episode_") and
                                    frames("file", "gen3/episode_")[0].collapsed, 5), dump())
        self.assertTrue(tip("file_uploaded_tip").startswith("Uploaded"))
        await unfold("file", "gen3/episode_")
        self.assertTrue(await until(lambda: len(widgets("Button", "episode_link")) == 3, 10), dump())
        self.assertEqual(len(widgets("Image", "episode_uploaded")), 3)  # each episode's own status
        self.assertEqual(widgets("Button", "episode_link")[0].widget.tooltip, "Replay in C3D Session Replay")
        self.assertFalse(widgets("Image", "action"))  # uploaded: nothing to press
        # while its scene's models are built, the scene says how far, and the file and its episodes wait
        p = Panel()
        [h] = [r["hash"] for r in p.record.listing() if "gen3/episode_" in r["path"]]
        before = p.record.file(h)
        p.record.put_sessions(h, None, [])  # nothing sent yet
        p.record.put_file(h, status="uploading", stage="building", progress="preparing 3/10")
        try:
            window.refresh_now()
            self.assertTrue(await until(lambda: widgets("Image", "scene_building"), 10), dump())
            self.assertEqual(tip("scene_building_tip"), "Building models: preparing 3 of 10")
            self.assertTrue(widgets("Image", "scene_building")[0].widget.source_url.endswith("data/icons/hammer.svg"))
            self.assertEqual(tip("file_queued_tip"), "Queued: waiting for its scene's models")
            self.assertEqual(len(widgets("Image", "episode_queued")), 3)
            self.assertEqual(widgets("Image", "episode_queued")[0].widget.width.value, 18)  # the clock: a bigger box
            # a change of state is made in place, so nothing blinks while Kit loads new icons: the list isn't built
            # again, and the same icons show the new state
            built = window.builds
            p.record.put_file(h, progress="preparing 4/10")
            window._next_refresh = 0.0  # the panel's own refresh (refresh_now() would build it all again)
            self.assertTrue(await until(lambda: tip("scene_building_tip") == "Building models: preparing 4 of 10", 10),
                            dump())
            p.record.put_file(h, stage="models", progress="1/2")
            window._next_refresh = 0.0
            self.assertTrue(await until(lambda: tip("scene_uploading_tip") == "Uploading models: 1 of 2", 10), dump())
            self.assertEqual(window.builds, built)
            p.record.put_sessions(h, before["scene"], [dict(x, listed=False) for x in before["sessions"]])
            p.record.put_file(h, stage="sent", progress=None)  # all sent: Cognitive3D lists them a minute later
            window.refresh_now()
            self.assertTrue(await until(lambda: widgets("Image", "file_processing"), 10), dump())
            self.assertFalse(widgets("Image", "scene_building"))
        finally:
            p.record.put_sessions(h, before["scene"], before["sessions"])
            for x in before["sessions"]:
                p.record.mark_listed(h, x["id"])
            p.record.put_file(h, status="uploaded", stage=None, progress=None)
            p.close()
        # the file's row ends with ⋮ (13 px of dots); its menu's Remove from list asks first, in Kit's modal
        # dialog; greyed out while the file uploads
        window.refresh_now()
        self.assertTrue(await until(lambda: widgets("Image", "file_more"), 10), dump())
        more = widgets("Image", "file_more")[0].widget
        self.assertEqual((more.width.value, more.height.value), (12, 15))  # 13 px of dots, in a narrow slot
        self.assertTrue(widgets("Image", "file_more")[0].widget.source_url.endswith("data/icons/more_vertical.svg"))
        self.assertEqual(tip("file_more_tip"), "More")
        file = frames("file", "gen3/episode_")[0]
        folded = file.collapsed
        await widgets("Image", "file_more")[0].click()  # a real click on the ⋮
        await ui_test.human_delay(5)
        self.assertEqual(file.collapsed, folded)  # it opened the menu, and didn't fold the file
        [item] = menu_items(window._menu)
        self.assertEqual((item.text, item.enabled), ("Remove from list", True))
        item.call_triggered_fn()
        window._menu.hide()
        await ui_test.human_delay(5)
        dialog = window._dialog
        self.assertTrue(dialog.window.visible and dialog.window.flags & omni.ui.WINDOW_FLAGS_MODAL)
        self.assertEqual(dialog.window.title, "Remove from list")
        self.assertRegex(dialog._widget._message_label.text, r"^Remove episode_.*\.hdf5 from the list\? The file "
                         r"stays in its folder, and its sessions stay in Cognitive3D\.$")
        dialog._on_cancel()  # Cancel: it stays
        await ui_test.human_delay(5)
        self.assertFalse(dialog.window.visible)
        self.assertTrue(frames("file", "gen3/episode_"))
        p = Panel()
        p.record.put_file(h, status="uploading", stage="sending")
        try:
            window.refresh_now()
            key = next(k for k in window._live if k[0] == "file" and "gen3/episode_" in k[1])
            self.assertTrue(await until(lambda: window._live[key]["data"].status == "uploading", 10), dump())
            window._file_menu(window._live[key]["data"])
            self.assertFalse(menu_items(window._menu)[0].enabled)
            window._menu.hide()
        finally:
            p.record.put_file(h, status="uploaded", stage=None)
            p.close()
        window.refresh_now()
        self.assertTrue(await until(lambda: window._live[key]["data"].status == "uploaded", 10), dump())
        await widgets("Image", "file_more")[0].click()
        await ui_test.human_delay(5)
        menu_items(window._menu)[0].call_triggered_fn()
        window._menu.hide()
        await ui_test.human_delay(5)
        window._dialog._on_okay()  # Remove: the file leaves the list, and its scene with it
        self.assertTrue(await until(lambda: not frames("file", "gen3/episode_") and not frames("scene", "gen3"), 10),
                        dump())
        p = Panel()
        self.assertEqual(p.record.file(h)["status"], "uploaded")  # what was uploaded stays as it was
        p.close()

    async def test_the_import_tab_imports_tagged_sessions_rebuilt_then_copied(self):
        import asyncio

        from cognitive3d_isaac.c3d import C3D
        from cognitive3d_isaac.state import Record
        from cognitive3d_isaac.uploader import Uploader

        work = Path(os.environ["XDG_DATA_HOME"]).parent
        src = work / "import_src"
        shutil.rmtree(src, ignore_errors=True)
        shutil.copytree(FIX / "episode_recorder" / "go2", src / "go2")  # a file no other test uploads from here
        record = Record(work / "elsewhere.sqlite3")  # uploaded from another computer: the panel's record hasn't seen it
        try:
            up = Uploader(C3D(self.fake.url, self.fake.url, 719, "d", "o", "k"), record, models="boxes",
                          cache=work / "import_cache", settle_s=0, poll_s=1, log=lambda m: None)
            res = up.upload(next((src / "go2").glob("*.hdf5")))
        finally:
            record.close()
        self.assertEqual(res.status, "uploaded", res.reason)
        for sid in res.sessions[:2]:
            self.fake.sessions[sid]["properties"]["c3d.session_tag.good"] = True
        omni.ui.Workspace.get_window(W).refresh_now()

        await open_settings()  # the organization key sits with the other two
        self.assertTrue(await until(lambda: widgets("Label", "org_key_state", "from an environment variable"), 15),
                        dump())
        from cognitive3d.isaac import window as window_module

        window_module.IMPORT_TAB = True  # hidden for now; its page still works behind the switch
        self.addCleanup(setattr, window_module, "IMPORT_TAB", False)
        omni.ui.Workspace.get_window(W)._go("Import")
        self.assertTrue(await until(lambda: widgets("ComboBox", "import_tag"), 15), dump())
        widgets("ComboBox", "import_tag")[0].widget.model.get_item_value_model().set_value(2)  # (none), test, good
        imports = work / "imports"
        shutil.rmtree(imports, ignore_errors=True)
        await type_into("import_out", str(imports))
        await click("Button", "import")
        ok = await until(lambda: len(widgets("Label", "import_row")) == 2, 120)
        self.assertTrue(ok, [w.widget.text for w in widgets("Label", "import_status")] + dump())
        self.assertEqual([w.widget.text for w in widgets("Label", "import_row")], ["Rebuilt", "Rebuilt"])
        self.assertTrue(widgets("Label", "import_status", "Imported 2 (0 copied, 2 rebuilt) into import-"))
        self.assertTrue(widgets("Button", "open_import"))

        await asyncio.sleep(1.1)  # the next import's folder is named by the second it starts
        await type_into("import_from", str(src))
        await click("Button", "import")
        ok = await until(lambda: [w.widget.text for w in widgets("Label", "import_row")] == ["Copied", "Copied"], 120)
        self.assertTrue(ok, [w.widget.text for w in widgets("Label", "import_status")] + dump())
        made = sorted(imports.glob("import-*"))
        self.assertEqual(len(made), 2)
        self.assertTrue(all((m / "import.json").is_file() for m in made))

    async def test_an_isaac_lab_file_from_your_own_task_goes_up_with_nothing_set(self):
        """A file whose task comes from the user's own package goes up with Task packages empty: the plugin
        finds the package that registers the task (tests/c3d_test_tasks, on the path as an installed package would
        be) and reads the task inside Isaac Sim."""
        import h5py

        from cognitive3d_isaac.panel import Panel

        runs = Path(os.environ["XDG_DATA_HOME"]).parent / "lab_runs"
        shutil.rmtree(runs, ignore_errors=True)
        runs.mkdir()
        path = runs / "reach_own_task.hdf5"
        shutil.copy(FIX / "isaac_lab" / "reach_ur10.hdf5", path)
        with h5py.File(path, "a") as f:
            args = json.loads(f["data"].attrs["env_args"])
            f["data"].attrs["env_args"] = json.dumps({**args, "env_name": "C3D-Test-Reach-UR10"})
        os.utime(path, (0, 0))
        p = Panel()
        p.set_models("boxes")  # no Isaac Sim child run in a test
        p.set_task_packages("")

        def row():
            return next((r for r in p.rows() if r.path == str(path)), None)

        try:
            await open_settings()
            await type_into("new_folder", str(runs))
            await click("Button", "add_folder")
            self.assertTrue(await until(lambda: widgets("Label", "waiting", "1 file is already in lab_runs"), 10),
                            dump())
            await click("Button", "confirm_existing")
            ok = await until(lambda: row() and row().status == "uploaded", 300)
            self.assertTrue(ok, [row(), *list(self.ext.worker.lines)[-10:]])
            self.assertEqual(p.task_packages(), [])
            mine = [s for s in self.fake.sessions.values()
                    if s["properties"].get("c3d.isaac.task") == "C3D-Test-Reach-UR10"]
            self.assertEqual(len(mine), row().episodes)
        finally:
            p.remove_folder(str(runs))
            p.close()

    async def test_check_shows_its_lines(self):
        await open_settings()
        await click("Button", "check")
        self.assertTrue(await until(lambda: len(widgets("Label", "check_level")) > 8, 60))
        lines = [w.widget.text for w in widgets("Label", "check_line")]
        self.assertTrue(any(line.startswith("Developer Key: valid for project 719") for line in lines), lines)
        self.assertTrue(any(line.startswith("Organization key: ") and line.endswith("for uploads and import")
                            for line in lines), lines)

    async def test_without_the_organization_key_nothing_uploads(self):
        os.environ.pop("C3D_ORG_API_KEY", None)
        self.ext.worker.poke()
        omni.ui.Workspace.get_window(W).refresh_now()
        await to_uploads()
        said = "Uploads need the organization key: enter it in Settings > API keys below."
        self.assertTrue(await until(lambda: widgets("Label", "keys_note", said), 15), dump())
        await open_settings()
        self.assertTrue(await until(lambda: widgets("StringField", "org_key"), 15), dump())
        self.assertIn("Nothing is uploaded without it", info("org_key_info"))

    async def test_saving_keys_says_when_this_computer_cant_keep_them(self):
        from cognitive3d_isaac.panel import Panel

        for k in KEYS:
            os.environ.pop(k, None)
        p = Panel()
        p.record.put_setting("account", {"data_host": self.fake.url, "api_host": self.fake.url})  # hosts, no keys
        p.close()
        omni.ui.Workspace.get_window(W).refresh_now()
        await open_settings()
        self.assertTrue(await until(lambda: widgets("Label", "account", "Uploads need the Developer Key, the "
                                                                        "Application Key and the organization key"),
                                    15), dump())
        self.assertFalse([w for w in widgets("StringField") if "host" in (w.widget.name or "")])  # Server: collapsed
        self.assertFalse(widgets("StringField", "project_key"))  # two keys, as C3D names them
        await type_into("developer_key", "d")
        await type_into("application_key", "k")
        await click("Button", "save_keys")
        self.assertTrue(await until(lambda: widgets("Label", "message", "can't keep them"), 20), dump())
        self.assertFalse(widgets("Label", "message", "C3D_DATA_HOST"))

    async def test_the_server_is_cognitive3ds_and_changes_only_behind_its_warning(self):
        from cognitive3d_isaac.panel import Panel

        for k in KEYS:
            os.environ.pop(k, None)
        p = Panel()
        p.record.put_setting("account", None)
        p.close()
        window = omni.ui.Workspace.get_window(W)
        window.refresh_now()
        await open_settings()
        frames = [f.widget for f in ui_test.find_all(f"{W}//Frame/**/CollapsableFrame[*]") if f.widget.name == "server"]
        self.assertEqual(len(frames), 1)
        self.assertTrue(frames[0].collapsed)  # only the title shows
        self.assertFalse(widgets("StringField", "api_host"))
        frames[0].collapsed = False

        def host():
            """(what the API host field shows, whether it can be typed in), read afresh: the section redraws."""
            f = widgets("StringField", "api_host")
            return (f[0].widget.model.get_value_as_string(), f[0].widget.enabled) if f else None

        def data():
            """The same for the data host, which is never typed in."""
            f = widgets("StringField", "data_host")
            return (f[0].widget.model.get_value_as_string(), f[0].widget.enabled) if f else None

        try:
            self.assertTrue(await until(lambda: host() == ("api.cognitive3d.com", False)
                                        and widgets("Button", "edit_server"), 10), dump())
            self.assertIn("Cognitive3D's own server", info("server_info"))
            self.assertEqual(data(), ("data.cognitive3d.com", False))
            self.assertIn("isn't recommended and will cause errors", widgets("Button", "edit_server")[0].widget.tooltip)
            icon = [i.widget for i in ui_test.find_all(f"{W}//Frame/**/Image[*]") if i.widget.name == "server_warning"]
            self.assertEqual(len(icon), 1)
            self.assertIn("isn't recommended", icon[0].tooltip)
            self.assertNotIn("color", icon[0].style or {})  # a tint colours the tooltip's text too: hard to read

            await click("Button", "edit_server")
            self.assertTrue(await until(lambda: host() == ("api.cognitive3d.com", True)
                                        and widgets("Button", "save_server"), 10), dump())
            self.assertFalse(widgets("Button", "edit_server"))
            self.assertEqual(data(), ("data.cognitive3d.com", False))  # still not typed in while editing
            await type_into("api_host", "example.com")
            self.assertEqual(data(), ("", False))  # not an API host: no data host
            await click("Button", "save_server")
            self.assertTrue(await until(lambda: widgets("Label", "message", "starts with api."), 10), dump())
            await type_into("api_host", "api.example.com")
            self.assertEqual(data(), ("data.example.com", False))  # follows the typing, before Save
            await click("Button", "save_server")
            self.assertTrue(await until(lambda: widgets("Label", "message", "Server saved: api.example.com. Keys are "
                                                                            "kept per server"), 10), dump())
            self.assertTrue(await until(lambda: host() == ("api.example.com", False)
                                        and data() == ("data.example.com", False), 10),
                            dump())
            p = Panel()
            self.assertEqual(p.server(), ("api.example.com", "data.example.com", "settings"))
            p.close()

            await click("Button", "edit_server")
            self.assertTrue(await until(lambda: host() == ("api.example.com", True), 10), dump())
            await type_into("api_host", "api.elsewhere.test")
            await click("Button", "cancel_server")
            self.assertTrue(await until(lambda: host() == ("api.example.com", False)
                                        and widgets("Button", "edit_server"), 10), dump())

            await click("Button", "edit_server")
            await click("Button", "default_server")
            self.assertTrue(await until(lambda: host() == ("api.cognitive3d.com", False)
                                        and "Cognitive3D's own server" in info("server_info"), 10), dump())

            os.environ.update({"C3D_DATA_HOST": self.fake.url, "C3D_API_HOST": self.fake.url})
            window.refresh_now()
            self.assertTrue(await until(lambda: host() == (self.fake.url, False) and data() == (self.fake.url, False)
                                        and "Set by environment variables" in info("server_info"), 10),
                            dump())
            self.assertFalse(widgets("Button", "edit_server"))
            self.assertFalse([w for w in widgets("Label") if "C3D_" in (w.widget.text or "")], dump())
        finally:
            frames[0].collapsed = True

    async def test_a_switch_to_another_project_asks_before_sending_what_went_to_the_old_one(self):
        from cognitive3d_isaac.panel import Panel

        where = Path(os.environ["XDG_DATA_HOME"]).parent / "switch"
        shutil.rmtree(where, ignore_errors=True)
        where.mkdir()
        path = where / "sent_before.hdf5"
        path.write_bytes(os.urandom(64))  # a file this stand-in has never had: nothing is found for it after the switch
        p = Panel()
        h = p.record.see(path, str(where))
        # each test has a stand-in of its own, so the worker has just switched the record to this one: earlier tests'
        # files ask the question already; leave them, so only what this test sends before the switch is asked about
        self.assertTrue(await until(lambda: p.record.target() == {"api": self.fake.url, "project": 719}, 30),
                        list(self.ext.worker.lines)[-10:])
        p.record.leave_switched()
        p.record.put_file(h, path=str(path), status="uploaded", scene_name="switch-test",
                          scene={"scene_id": "S-switch", "version": 1, "version_id": 1})
        p.record.put_sessions(h, None, [{"id": "isaac-sent-before-0", "episode": "0"}])
        p.close()
        window = omni.ui.Workspace.get_window(W)
        window.refresh_now()
        await to_uploads()
        self.assertTrue(await until(lambda: frames("scene", "switch-test")
                                    and widgets("ZStack", "scene_view"), 15), dump())  # its scene opens in C3D
        self.assertFalse(widgets("Label", "switched"))
        try:
            os.environ["C3D_PROJECT_ID"] = "718"  # another project: the worker switches the record to it
            self.ext.worker.poke()
            window.refresh_now()
            asked = "went to another server or project before. Upload"
            self.assertTrue(await until(lambda: widgets("Label", "switched", asked), 30),
                            dump() + list(self.ext.worker.lines)[-10:])
            self.assertIn("to project 718 too?", widgets("Label", "switched")[0].widget.text)
            views = widgets("ZStack", "scene_view")
            if views:  # an Episode Recorder scene still opens its stage here, but has no link into the other project
                await views[0].click()
                await ui_test.human_delay(5)
                self.assertNotIn("View in Cognitive3D", [m.text for m in menu_items(window._menu)])
                window._menu.hide()
            p = Panel()
            self.assertEqual(p.record.target(), {"api": self.fake.url, "project": 718})
            self.assertEqual(p.record.file(h)["status"], "new")
            p.close()
            await click("Button", "leave_switched")
            self.assertTrue(await until(lambda: not widgets("Label", "switched"), 10), dump())
            p = Panel()
            self.assertEqual((p.record.file(h)["status"], p.record.file(h)["hold"], p.record.due()),
                             ("new", "confirm", []))  # left: nothing goes, and Upload still sends it
            p.close()
        finally:
            os.environ.pop("C3D_PROJECT_ID", None)
            p = Panel()
            p.record.db.execute("delete from files where hash = ?", (h,))
            p.record.db.execute("delete from paths where hash = ?", (h,))
            p.close()
            shutil.rmtree(where, ignore_errors=True)

    async def test_the_search_narrows_the_list_to_scenes_files_and_episodes(self):
        """The search field at the right end of the Scenes header: a scene by its name with all its files, a
        file by its path, an episode by its name under its file, everything shown open; cleared, the list as it was."""
        from cognitive3d_isaac.panel import Panel

        where = Path(os.environ["XDG_DATA_HOME"]).parent / "search"
        shutil.rmtree(where, ignore_errors=True)
        where.mkdir()
        p = Panel()
        self.assertTrue(await until(lambda: p.record.target() == {"api": self.fake.url, "project": 719}, 30),
                        list(self.ext.worker.lines)[-10:])
        p.record.leave_switched()
        for scene, name, keys in (("search-alpha", "alpha_take.hdf5", ("srch_a0", "srch_a7")),
                                  ("search-beta", "beta_take.hdf5", ("srch_b1",))):
            path = where / name
            path.write_bytes(os.urandom(64))
            h = p.record.see(path, str(where))
            p.record.put_file(h, path=str(path), status="uploaded", scene_name=scene,
                              scene={"scene_id": f"S-{scene}", "version": 1, "version_id": 1})
            p.record.put_sessions(h, None, [{"id": f"isaac-{scene}-{k}", "episode": k} for k in keys])
        p.close()
        window = omni.ui.Workspace.get_window(W)
        window.refresh_now()
        await to_uploads()

        def shown():
            return ([f.title for f in frames("scene") if f.title.startswith("search-")],
                    [f.title for f in frames("file") if f.title.endswith("_take.hdf5")],
                    [w.widget.text for w in widgets("Label", "episode") if w.widget.text.startswith("srch_")])

        def title():
            return widgets("Label", "scenes_title")[0].widget.text

        try:
            self.assertTrue(await until(lambda: shown()[0] == ["search-beta", "search-alpha"]
                                        or shown()[0] == ["search-alpha", "search-beta"], 15), dump())
            self.assertEqual(shown()[2], [])  # uploaded files start folded
            [row] = [w.widget for w in ui_test.find_all(f"{W}//Frame/**/HStack[*]") if w.widget.name == "scenes_row"]
            field = widgets("StringField", "search")[0].widget
            self.assertLessEqual(abs(field.screen_position_x + field.computed_width
                                     - row.screen_position_x - row.computed_width), 2)  # at the right end
            from cognitive3d.isaac.window import SEARCH_WIDTH

            self.assertLessEqual(abs(field.computed_width - SEARCH_WIDTH), 2)  # its own width, not the whole row
            self.assertGreater(row.computed_width - field.computed_width, 100)
            self.assertTrue(widgets("Label", "search_hint", "Search") and widgets("Image", "search_icon"))
            all_title = title()

            # typed as a user does: a click on the field, through the hint drawn over it, then keys
            await widgets("StringField", "search")[0].click()
            await ui_test.emulate_char_press("BETA")  # a scene by its name, whatever the case: all its files
            await ui_test.human_delay(2)
            self.assertEqual(shown(), (["search-beta"], ["beta_take.hdf5"], ["srch_b1"]))  # open while searching
            self.assertRegex(title(), r"^Scenes \(1 of \d+\)$")
            self.assertFalse(widgets("Label", "search_hint"))

            await type_into("search", "alpha_take")  # a file by its path: all its episodes
            self.assertEqual(shown(), (["search-alpha"], ["alpha_take.hdf5"], ["srch_a0", "srch_a7"]))

            await type_into("search", " SRCH_A7 ")  # an episode by its name: the file's others left out
            self.assertEqual(shown(), (["search-alpha"], ["alpha_take.hdf5"], ["srch_a7"]))

            await type_into("search", "nothing-like-this")
            self.assertTrue(widgets("Label", "no_match", "Nothing matches \u201cnothing-like-this\u201d."), dump())
            self.assertEqual(shown(), ([], [], []))
            self.assertRegex(title(), r"^Scenes \(0 of \d+\)$")
        finally:
            await type_into("search", "")
        self.assertEqual(sorted(shown()[0]), ["search-alpha", "search-beta"])  # cleared: the list as it was
        self.assertEqual(shown()[2], [])  # folded again, as they were before the search
        self.assertEqual(title(), all_title)
        self.assertTrue(widgets("Label", "search_hint", "Search"))

    async def test_settings_help_is_behind_info_icons_and_the_warning_reads_plainly(self):
        await open_settings()
        notes = {"developer_key_info": "Organization Settings > Projects > ... on your project > Manage Keys",
                 "application_key_info": "It uploads the sessions", "org_key_info": "Nothing is uploaded without it",
                 "folders_info": "manual waits for Upload",
                 "models_info": "boxes: a box per body", "session_name_info": "Empty: each session's id",
                 "task_packages_info": "Your own Isaac Lab tasks are found by themselves"}
        self.assertTrue(await until(lambda: all(widgets("Image", n) for n in notes), 10), dump())
        for name, words in notes.items():
            self.assertIn(words, info(name), name)
            self.assertFalse([w for w in widgets("Label") if words in (w.widget.text or "")], name)  # off the page
        self.assertIn("keeps them in this computer's keyring", widgets("Button", "save_keys")[0].widget.tooltip)
        self.assertFalse(widgets("Button", "tab_Settings"))  # Settings is part of Uploads
        tabs = [b.widget.name for b in ui_test.find_all(f"{W}//Frame/**/Button[*]") if b.widget.name.startswith("tab_")]
        self.assertEqual(tabs, [])  # no tab row: Uploads is the one page, Import is hidden for now
        for name in [*notes, "server_warning"]:  # a tint would colour the tooltip's text too
            for i in ui_test.find_all(f"{W}//Frame/**/Image[*]"):
                if i.widget.name == name:
                    self.assertNotIn("color", i.widget.style or {}, name)

    async def test_settings_stay_at_the_foot_and_nothing_runs_off_a_narrow_panel(self):
        """Settings below the list's own scrolling area, not in it; open in a panel as narrow as a docked one
        (about 215 px), every field, button and label inside the panel's width."""
        window = omni.ui.Workspace.get_window(W)
        window.undock()
        window.width, window.height = 215, 800
        try:
            await open_settings()
            await ui_test.human_delay(20)
            scroll = [f.widget for f in ui_test.find_all(f"{W}//Frame/**/ScrollingFrame[*]")
                      if f.widget.name == "scenes_scroll"][0]
            settings = frames("settings")[0]
            self.assertGreaterEqual(settings.screen_position_y, scroll.screen_position_y + scroll.computed_height - 1)
            self.assertGreater(scroll.computed_height, 50)  # the list keeps its half while Settings is open
            right = scroll.screen_position_x + scroll.computed_width
            over = [f"{kind}:{w.widget.name}:{w.widget.screen_position_x + w.widget.computed_width:.0f}"
                    for kind in ("Button", "StringField", "ComboBox", "Label", "Image") for w in widgets(kind)
                    if w.widget.screen_position_x + w.widget.computed_width > right + 2]
            self.assertFalse(over, f"past the right edge at {right:.0f}: {over}")
        finally:
            window.width, window.height = 520, 600

    async def test_the_top_menu_the_eye_the_key_icons_and_the_copy_button(self):
        """A Cognitive3D menu in the top bar (the panel, the dashboard); each key field's eye shows or hides
        what's typed; each key's icon says valid, invalid or missing; the message line copies."""
        import webbrowser

        ext = self.ext
        self.assertEqual([m.name for m in ext._top_menu], ["Cognitive3D Panel", "Open Dashboard"])
        omni.ui.Workspace.get_window(W).visible = False  # Kit's menu helper destroys a hidden window, a little later
        await ui_test.human_delay(10)
        ext.show_panel()
        self.assertTrue(await until(lambda: omni.ui.Workspace.get_window(W) is not None
                                    and omni.ui.Workspace.get_window(W).visible, 10))
        opened, real_open = [], webbrowser.open
        webbrowser.open = opened.append
        try:
            ext.open_dashboard()
        finally:
            webbrowser.open = real_open
        self.assertEqual(opened, [self.fake.url])  # the stand-in serves the dashboard's host too

        await open_settings()
        await type_into("developer_key", "typed-key")
        field = widgets("StringField", "developer_key")[0].widget
        self.assertTrue(field.password_mode)
        await click("Button", "developer_key_eye")
        self.assertFalse(field.password_mode)
        self.assertEqual(widgets("Button", "developer_key_eye")[0].widget.tooltip, "Hide key")
        await click("Button", "developer_key_eye")
        self.assertTrue(field.password_mode)
        field.model.set_value("")

        window = omni.ui.Workspace.get_window(W)
        window.refresh_now()
        for kind in ("developer", "application", "org"):  # the keys from the environment, as setUp sets them
            self.assertTrue(await until(lambda k=kind: widgets("Image", f"{k}_key_valid"), 30), dump())
        os.environ.pop("C3D_ORG_API_KEY", None)
        window.refresh_now()
        self.assertTrue(await until(lambda: widgets("Image", "org_key_missing"), 30), dump())
        icon = [f.widget for f in ui_test.find_all(f"{W}//Frame/**/Frame[*]") if f.widget.name == "org_key_state"][0]
        self.assertTrue(icon.tooltip.startswith("Missing: "))

        window._say("Something to copy")
        self.assertTrue(await until(lambda: widgets("Button", "copy_message"), 5), dump())
        await click("Button", "copy_message")
        try:
            from omni.kit import clipboard

            self.assertEqual(clipboard.paste(), "Something to copy")
        except Exception:  # noqa: BLE001 - no clipboard on a headless machine: the click didn't raise, that's all
            pass
        window._say("")

    async def test_saved_keys_stay_in_their_fields_and_the_organization_key_saves_on_its_own(self):
        """The organization key saves before the project's two keys; each field then shows its saved key,
        hidden, with the eye to show it; Save sends only what changed, and an emptied field shows its key again."""
        from cognitive3d_isaac import account as A

        class Keyring:  # the OS keyring, as a dict (Kit's runs turn the real one off)
            store = {}

            def get_password(self, service, user):
                return self.store.get((service, user))

            def set_password(self, service, user, value):
                self.store[(service, user)] = value

            def delete_password(self, service, user):
                self.store.pop((service, user), None)

        kr, real = Keyring(), A.keyring_backend
        A.keyring_backend = lambda: (kr, None)
        try:
            for k in KEYS[2:]:  # the hosts stay the stand-in's; no key from a variable
                os.environ.pop(k, None)
            window = omni.ui.Workspace.get_window(W)
            window.refresh_now()
            await open_settings()
            fields = {n: widgets("StringField", n)[0].widget for n in ("developer_key", "application_key", "org_key")}
            self.assertTrue(await until(lambda: all(f.model.get_value_as_string() == "" for f in fields.values()), 15))

            await type_into("org_key", "o")
            await click("Button", "save_keys")
            self.assertTrue(await until(lambda: widgets("Label", "message", "Organization key saved: whether it reads "
                                                        "the project is checked once"), 20), dump())
            self.assertEqual(kr.store, {(A.SERVICE, f"{self.fake.url}/org"): "o"})

            await type_into("developer_key", "d")
            await type_into("application_key", "k")
            await click("Button", "save_keys")
            self.assertTrue(await until(lambda: widgets("Label", "message", "Keys saved: uploads go to Robots"), 20),
                            dump())
            self.assertNotIn("Organization key", window._message.text)  # unchanged: not sent again
            window.refresh_now()
            await ui_test.human_delay(10)
            self.assertEqual({n: f.model.get_value_as_string() for n, f in fields.items()},
                             {"developer_key": "d", "application_key": "k", "org_key": "o"})
            self.assertTrue(all(f.password_mode and not f.read_only for f in fields.values()))
            await click("Button", "org_key_eye")
            self.assertFalse(fields["org_key"].password_mode)
            await click("Button", "org_key_eye")

            fields["application_key"].model.set_value("")
            await click("Button", "save_keys")
            self.assertTrue(await until(lambda: widgets("Label", "message", "Nothing changed"), 10), dump())
            self.assertEqual(fields["application_key"].model.get_value_as_string(), "k")

            os.environ["C3D_ORG_API_KEY"] = "o"  # a key from a variable: shown, read-only, the variable not named
            window.refresh_now()
            self.assertTrue(await until(lambda: fields["org_key"].read_only, 10), dump())
            self.assertEqual(fields["org_key"].tooltip, "Set by an environment variable")
        finally:
            A.keyring_backend = real
            omni.ui.Workspace.get_window(W).refresh_now()

    async def test_the_uploads_list_is_built_when_its_data_changes_not_at_kits_next_draw(self):
        """In Isaac Sim's window Kit never drew the empty list, so a list left to its build_fn stayed blank.
        It's built at once: its content is there before any frame is drawn."""
        window = omni.ui.Workspace.get_window(W)
        window._uploads_frame.clear()
        self.assertEqual(omni.ui.Inspector.get_children(window._uploads_frame), [])
        window.refresh_now()
        window._refresh()  # no frame drawn in between
        self.assertTrue(omni.ui.Inspector.get_children(window._uploads_frame))
        await ui_test.human_delay(5)
        self.assertTrue(widgets("Label", "no_files") or widgets("Label", "keys_note") or frames("scene"), dump())
