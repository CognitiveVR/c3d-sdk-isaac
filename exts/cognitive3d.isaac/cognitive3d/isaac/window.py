"""Window > Cognitive3D: the Uploads page with its Settings, drawn from cognitive3d_isaac.panel (which holds the logic
and its tests). The Import tab is built but hidden for now (IMPORT_TAB). The uploads run in the
extension's worker; the window reads the record once a second.

The pages are built once and shown in turn. Each part that can change on its own is a frame of its own, redrawn only
when what it shows changed; a part with a field the user types in is never redrawn by the timer. Calls that wait on
C3D (saving keys, tags, Import, Check) run in a thread and land on the next update."""
import asyncio
import collections
import threading
import traceback
import time
import webbrowser
from pathlib import Path

import carb
import carb.eventdispatcher
import carb.settings
import omni.kit.app
import omni.ui as ui

COLORS = {"good": 0xFF4CAF50, "busy": 0xFF30A0E0, "idle": 0xFF808080, "bad": 0xFF3D3DE0}
QUIET = 0xFF9A9A9A
LEVEL = {"ok": ("OK", 0xFF4CAF50), "advisory": ("WARN", 0xFF30B0E0), "fatal": ("FAIL", 0xFF3D3DE0)}
ROW_HEIGHT = 22
SEARCH_WIDTH = 180  # the Scenes header's search field, at the row's right end
MODELS = ("full", "boxes", "off")
MODES = ("auto", "manual")
IMPORT_TAB = False  # the tab row, with Import, and the tag listing Import needs: hidden for now
DEVELOPER_KEY_HELP = ("It uploads scenes and robot models, and says which project uploads go to. In the Cognitive3D "
                      "dashboard: Organization Settings > Projects > ... on your project > Manage Keys (the Project "
                      "Keys dialog), or Manage Developer Key in the dashboard's top bar menu.")
APPLICATION_KEY_HELP = ("It uploads the sessions. In the Cognitive3D dashboard: Organization Settings > Projects > ... on "
                        "your project > Manage Keys (the Project Keys dialog).")
try:  # Isaac Sim's own panel look, as the Foxglove extension uses it
    from isaacsim.gui.components.ui_utils import get_style

    STYLE = get_style()
except ImportError:
    STYLE = {}


def _header(collapsed, title, icons=None):
    """Every collapsible section's header: a triangle and the title, cut short with an ellipsis rather than widening a
    narrow panel (Kit's own header never shortens its title, so one long file name pushed the whole list off-screen)."""
    with ui.HStack(height=ROW_HEIGHT, spacing=6):
        ui.Spacer(width=2)
        with ui.VStack(width=8):
            ui.Spacer()
            ui.Triangle(width=8, height=8, style={"background_color": 0xFFC0C0C0},
                        alignment=ui.Alignment.RIGHT_CENTER if collapsed else ui.Alignment.CENTER_BOTTOM)
            ui.Spacer()
        ui.Label(title, width=ui.Fraction(1), elided_text=True, tooltip=title)
        if icons:
            icons()
            ui.Spacer(width=4)


# every section as isaacsim.gui.components' CollapsableFrame builds it, with that header
FRAME = {"style": STYLE, "style_type_name_override": "CollapsableFrame", "build_header_fn": _header}
# Uploads: an episode's or a file's status icon, after Dropbox's file icons
STATE_ICON = {"uploaded": ("check_solid", COLORS["good"]), "uploading": ("sync", COLORS["busy"]),
              "processing": ("cloud", COLORS["busy"]), "queued": ("timeline_time", QUIET),
              "held": ("menu_minus", QUIET), "failed": ("times_circle", COLORS["bad"])}
# a scene while its models are built, then sent
SCENE_ICON = {"building": ("hammer", COLORS["busy"]), "uploading": ("sync", COLORS["busy"])}
ICON = 16
STATUS_ICON = 12
# every icon on a scene's, file's or episode's row draws this big, so none looks too big or too small beside the others
ROW_ICON = 13
# how much of its canvas a glyph fills, where it isn't nearly all: it gets a bigger box to draw as big as the others
GLYPH_FILL = {"timeline_time": 0.73, "timeline_play": 0.72, "hammer": 0.92, "more_vertical": 0.875}


MORE_WIDTH = 12  # a file's ⋮


def _box(glyph_name):
    """The box a row's glyph is drawn in, for it to draw ROW_ICON pixels."""
    return round(ROW_ICON / GLYPH_FILL.get(glyph_name, 1.0))


def _state_style(state):
    """A status icon's (glyph, colour, size) for one of STATES."""
    glyph_name, color = STATE_ICON.get(state, STATE_ICON["queued"])
    return glyph_name, color, _box(glyph_name)


def _set_icon(icon, glyph_name, color, size, tooltip, name):
    """Changes an icon (_header_icon's or _icon's (frame, image)) in place, so it doesn't blink as a new one does
    while Kit loads its image."""
    frame, image = icon
    if frame.tooltip != tooltip:
        frame.tooltip = tooltip
    frame.name = f"{name}_tip"
    image.name = name
    url = glyph(glyph_name)
    if image.source_url != url:
        image.source_url = url
    image.style = {"color": color} if color else {}
    image.width, image.height = ui.Pixel(size), ui.Pixel(size)


def _plural(n, noun):
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _shape(scenes):
    """What the uploads list holds, as far as its widgets go: its scenes, files and episodes, and which icons and
    buttons each has. While it stays the same, a change of state is made in place (a rebuild every second made every
    icon blink as Kit loaded it again)."""
    return tuple((s.name, s.state in SCENE_ICON, bool(s.link or (s.snapshot and s.recorder == "Episode Recorder")),
                  tuple((f.path, f.shown or f.name, f.action if f.action in ("Upload", "Retry") else None,
                         tuple(bool(e.link and e.state == "uploaded") for e in f.sessions + f.waiting))
                        for f in s.files))
                 for s in scenes)
ICON_BUTTON = 22
INDENT = 18


def _section(title, name, folded, on_fold, icons):
    """A collapsible section, as Settings' are, with icons at the right of its header. Kit's
    CollapsableFrame takes a click anywhere in its header for folding, and a button there never fires; an image's own
    mouse handlers do get the click, so header icons are images (_header_icon), and the fold their click also makes is
    undone here. icons(eat) draws them; each calls eat() when pressed."""
    state = {"eat": False, "frame": None}

    def eat():
        state["eat"] = True

    def changed(collapsed):
        if state["eat"]:  # a header icon's click, not a fold
            state["eat"] = False
            state["frame"].collapsed = not collapsed
            return
        on_fold(collapsed)

    frame = ui.CollapsableFrame(title, name=name, collapsed=folded, height=0, style=STYLE,
                                style_type_name_override="CollapsableFrame",
                                build_header_fn=lambda collapsed, t: _header(collapsed, t, lambda: icons(eat)))
    state["frame"] = frame
    frame.set_collapsed_changed_fn(changed)
    return frame


def _header_icon(image, tooltip, name, eat, action=None, color=None, size=ICON, width=ICON_BUTTON):
    """An icon in a _section's header, its tooltip on an unstyled frame so only the icon is tinted. With an
    action, a release over it after a press on it runs the action. -> (frame, image)"""
    pressed = []

    def press(x, y, button, _mod):
        eat()
        if button == 0:
            pressed.append(True)

    def release(x, y, button, _mod):
        if pressed and button == 0 and action is not None:
            pressed.clear()
            action()

    with ui.Frame(width=width, height=ROW_HEIGHT, tooltip=tooltip, name=f"{name}_tip") as frame:
        img = _centered(image, name, color, size, mouse_pressed_fn=press, mouse_released_fn=release)
    return frame, img


def _header_dropdown(text, name, eat, open_fn):
    """A small drop-down in a _section's header: its text and a down arrow; a click opens the menu open_fn shows."""
    pressed = []

    def press(x, y, button, _mod):
        eat()
        if button == 0:
            pressed.append(True)

    def release(x, y, button, _mod):
        if pressed and button == 0:
            pressed.clear()
            open_fn()

    with ui.ZStack(width=0, height=ROW_HEIGHT, name=name, mouse_pressed_fn=press, mouse_released_fn=release):
        ui.Rectangle(style={"background_color": 0xFF3A3A3A, "border_radius": 3})
        with ui.HStack(width=0, spacing=4):
            ui.Spacer(width=4)
            ui.Label(text, width=0, style={"color": 0xFFCCCCCC})
            with ui.VStack(width=7):
                ui.Spacer()
                ui.Triangle(width=7, height=5, alignment=ui.Alignment.CENTER_BOTTOM,
                            style={"background_color": 0xFFCCCCCC})
                ui.Spacer()
            ui.Spacer(width=4)


def _centered(image, name, color=None, size=ICON, **handlers):
    """A size-pixel image (or (width, height)), centred in the space it's given; its size can change in place.
    -> the image"""
    w, h = size if isinstance(size, tuple) else (size, size)
    with ui.HStack():
        ui.Spacer()
        with ui.VStack(width=0):
            ui.Spacer()
            img = ui.Image(image, width=w, height=h, name=name, style={"color": color} if color else {}, **handlers)
            ui.Spacer()
        ui.Spacer()
    return img


def _icon(glyph_name, tooltip="", name="", color=None, size=STATUS_ICON):
    """An icon with a tooltip. The tooltip sits on an unstyled frame, so only the icon is tinted.
    -> (frame, image)"""
    with ui.Frame(width=ICON_BUTTON, height=ROW_HEIGHT, tooltip=tooltip, name=f"{name}_tip" if name else "") as frame:
        img = _centered(glyph(glyph_name), name, color, size)
    return frame, img


def _count(n, noun, name):
    """A count in a header, muted, before its icons: "3 files", "1 episode". -> the label"""
    label = ui.Label(_plural(n, noun), width=0, name=name, style={"color": QUIET})
    ui.Spacer(width=4)
    return label


def _state_icon(state, why, kind):
    """A status icon (STATE_ICON), named <kind>_<state> (file_uploaded, episode_queued, ...), its tooltip why.
    -> (frame, image)"""
    glyph_name, color, size = _state_style(state)
    return _icon(glyph_name, why, f"{kind}_{state}", color, size)


def _icon_button(image, tooltip, name, clicked_fn, size=ICON + 2):
    """An icon that does something: a flat button, its tooltip saying what."""
    return ui.Button("", image_url=image, image_width=size, image_height=size, width=ICON_BUTTON,
                     height=ROW_HEIGHT, name=name, tooltip=tooltip, clicked_fn=clicked_fn,
                     style={"Button": {"background_color": 0x0, "padding": 1, "margin": 0},
                            "Button:hovered": {"background_color": 0xFF505050}})


KEY_KIND = {"developer_key": "developer", "application_key": "application", "org_key": "org"}
KEY_ICON = {"valid": ("check_solid", COLORS["good"], "Valid"), "invalid": ("times_circle", COLORS["bad"], "Invalid"),
            "missing": ("circle", QUIET, "Missing"), "unknown": ("question", QUIET, "Not checked"),
            "checking": ("circle", QUIET, "Checking")}


ICONS = Path(__file__).resolve().parents[2] / "data" / "icons"  # the extension's own: a hammer and ⋮, which Kit hasn't


def glyph(name):
    """One of the extension's own icons (data/icons), else one of Kit's (kit/resources/glyphs)."""
    own = ICONS / f"{name}.svg"
    if own.is_file():
        return str(own)
    import carb.tokens

    return carb.tokens.get_tokens_interface().resolve(f"${{glyphs}}/{name}.svg")


SERVER_WARNING = ("Changing this isn't recommended and will cause errors: your keys, uploads and Session Replay links "
                  "belong to this server. Change it only if Cognitive3D asks you to.")


class Cognitive3DWindow(ui.Window):
    def __init__(self, title, worker):
        super().__init__(title, width=520, height=600, dockPreference=ui.DockPreference.LEFT_BOTTOM)
        from cognitive3d_isaac import versions
        from cognitive3d_isaac.panel import Panel

        self.worker = worker
        self.panel = Panel()
        self.folds = {}  # ("scene", name) or ("file", path) -> folded, as the user left it
        self._shape = None  # the uploads list's shape when it was last built (_shape)
        self._live = {}  # ("scene", name) or ("file", path) -> {"data": its Scene or Row, its widgets to change}
        self.builds = 0  # how many times the uploads list was built (tests: a change of state builds nothing)
        self._key_states = {}  # Settings > API keys' status icons: kind -> (state, why), from Panel.key_states
        self._key_icons = {}
        self._menu = None  # a scene's Open drop-down while it's shown
        self._key_shown = {}  # key field -> the saved key it was last filled with ("" for none)
        self._key_tips = {}
        self._seen = {}  # part -> what it last showed
        self._next_refresh = 0.0
        self._pending = []  # (callback, result) from background calls, applied on the UI thread
        self._waiting = None  # (folder, [paths]) files already there, waiting for the one confirmation
        self._checks = None
        self._tags = None  # the organization's tags once listed, or why they couldn't be
        self._editing_server = False
        self._importing = False
        self._import_lines = collections.deque(maxlen=200)
        self._import_result = None  # (folder, importer.Report)
        self._query = ""  # what the Scenes header's search field holds, trimmed
        sim = versions.isaac_sim() or ""
        supported = carb.settings.get_settings().get("/exts/cognitive3d.isaac/supported_isaac_sim") or "6."
        self._version_note = "" if sim.startswith(supported) else (
            f"Made for Isaac Sim {supported}x; this is {sim or 'an unknown version'}. Uploads may not work as tested.")
        self._build()
        self._sub = carb.eventdispatcher.get_eventdispatcher().observe_event(
            event_name=omni.kit.app.GLOBAL_EVENT_UPDATE, on_event=self._on_update,
            observer_name="cognitive3d.isaac.window")
        self._docking = asyncio.ensure_future(self._dock())

    async def _dock(self):
        """Down the left edge of Isaac Sim's main window, its full height, as an editor's side bar (VS Code's, say);
        beside the Viewport if the main dock space isn't there."""
        await omni.kit.app.get_app().next_update_async()
        main = ui.Workspace.get_window("DockSpace")
        if main is not None:
            self.dock_in(main, ui.DockPosition.LEFT, 0.22)
        elif (viewport := ui.Workspace.get_window("Viewport")) is not None:
            self.dock_in(viewport, ui.DockPosition.LEFT, 0.33)
        await omni.kit.app.get_app().next_update_async()

    # -- plumbing

    def _later(self, fn, done):
        """Runs fn() in a thread; done(result_or_exception) runs on the UI thread at the next update."""
        def run():
            try:
                result = fn()
            except Exception as e:  # noqa: BLE001 - shown in the window
                result = e
            self._pending.append((done, result))
        threading.Thread(target=run, daemon=True).start()

    def _changed(self, part, value):
        if self._seen.get(part) == value:
            return False
        self._seen[part] = value
        return True

    def _on_update(self, _event):
        try:
            while self._pending:
                done, result = self._pending.pop(0)
                done(result)
            now = time.monotonic()
            if now < self._next_refresh or not self.visible:
                return
            self._next_refresh = now + 1.0
            self._refresh()
        except Exception as e:  # noqa: BLE001 - never stop the updates over one bad draw
            carb.log_error(f"[cognitive3d] window update failed: {e}")

    def _refresh(self):
        self._state.text = f"Uploads: {self.worker.state}"
        self._state.visible = self.worker.state not in ("watching", "stopped")
        self._status_line.text = self.panel.status_line()
        _, said = self.panel.account()
        acct = self.panel.account()[0]
        if self._changed("keys", hash((acct.api_host, acct.dev_key, acct.app_key, acct.read_key)) if acct else None):
            self._show_keys(acct)
            self._check_keys()
        if self._uploads_page.visible:
            every, scenes = self._scenes()
            self._title(every, scenes)
            top = self._changed("uploads_top", (said, self.panel.switched(), self.panel.ready()))
            if self._changed("uploads", tuple(scenes)) or top:
                if top or _shape(scenes) != self._shape:
                    self._redraw(self._uploads_frame, self._uploads)
                else:  # only states, counts and tooltips changed: in place, so nothing blinks
                    self._update_uploads(scenes)
        set_up = self.panel.set_up()
        if self._changed("set_up", set_up) and not set_up:
            self._settings_frame.collapsed = False  # keys or a folder missing: Settings opens by itself
            self._settings_folded(False)
        self._account_line.text = said
        org = self.panel.org_key()
        if self._changed("org_key", org):
            self._org_state.text = org[0] if org else ""
            self._org_state.visible = bool(org)
            if IMPORT_TAB and org and self._tags is None:
                self._load_tags()
        if self._importing and self._import_lines:
            self._import_status.text = f"Importing: {self._import_lines[-1]}"
        folders = tuple((f["path"], f["mode"], f["pattern"]) for f in self.panel.folders())
        if self._changed("folders", folders):
            self._folders_frame.rebuild()
        models = self.panel.models()
        if self._changed("models", models):
            self._models.model.get_item_value_model().set_value(MODELS.index(models))
        if not self._editing_server and self._changed("server", self.panel.server()):
            self._server_frame.rebuild()

    def refresh_now(self):
        """Read everything again at the next update, past the account cache (after a sign-in change elsewhere)."""
        self.panel._account = (0.0, None)
        self._seen.clear()
        self._next_refresh = 0.0

    def _say(self, text):
        self._message.text = text
        self._message_row.visible = bool(text)

    def _copy_message(self):
        self._copy(self._message.text)

    @staticmethod
    def _copy(text):
        """Labels can't be selected in Kit: a copy button puts their text on the clipboard (the message, a folder's
        path)."""
        try:
            from omni.kit import clipboard

            clipboard.copy(text)
        except ImportError:
            carb.log_warn(f"[cognitive3d] {text}")

    def _go(self, tab):
        if tab == "Import" and self._tags is None and self.panel.org_key():
            self._load_tags()
        for name, page in (("Uploads", self._uploads_page), ("Import", self._import_page)):
            page.visible = name == tab
            if name in self._tabs:  # no tab row without IMPORT_TAB
                self._tabs[name].checked = name == tab
        self._seen.pop("uploads", None)
        self._next_refresh = 0.0

    def destroy(self):
        self._sub = None
        if self.panel is not None:
            self.panel.close()
            self.panel = None
        super().destroy()

    # -- layout

    def _build(self):
        """Laid out for a narrow panel (docked beside the Viewport): everything stacks, every text wraps. Two tabs; the
        settings sit at the foot of Uploads, folded once set up, as the Foxglove extension's do. The tab row is built
        only with IMPORT_TAB: without it Uploads is the one page, and Import is built but never shown."""
        with self.frame:
            with ui.VStack(spacing=6):
                self._tabs = {}
                if IMPORT_TAB:
                    with ui.HStack(height=28, spacing=4):
                        self._tabs = {tab: ui.Button(tab, name=f"tab_{tab}", checked=tab == "Uploads",
                                                     clicked_fn=lambda t=tab: self._go(t))
                                      for tab in ("Uploads", "Import")}
                self._state = ui.Label("", name="worker_state", word_wrap=True, height=0, style={"color": QUIET})
                if self._version_note:
                    ui.Label(self._version_note, name="version_note", word_wrap=True, height=0,
                             style={"color": COLORS["busy"]})
                self._message_row = ui.HStack(height=0, spacing=4, visible=False)
                with self._message_row:
                    self._message = ui.Label("", name="message", word_wrap=True, height=0,
                                             style={"color": COLORS["busy"]})
                    ui.Button("", image_url=glyph("copy"), image_width=14, image_height=14, width=22, height=22,
                              name="copy_message", tooltip="Copy this message", clicked_fn=self._copy_message)
                off = ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF
                with ui.ZStack():
                    self._uploads_page = ui.VStack(spacing=6)
                    with self._uploads_page:
                        self._status_line = ui.Label(self.panel.status_line(), name="status_line", word_wrap=True,
                                                     height=0, style={"color": QUIET})
                        # the Scenes header, pinned above the list it searches: a field typed in is never redrawn
                        self._scenes_row = ui.HStack(height=ROW_HEIGHT, spacing=8, name="scenes_row")
                        with self._scenes_row:
                            self._scenes_title = ui.Label("Scenes", name="scenes_title", width=0)
                            ui.Spacer()
                            self._search_field()
                        self._scenes_scroll = ui.ScrollingFrame(name="scenes_scroll", horizontal_scrollbar_policy=off)
                        with self._scenes_scroll:
                            self._uploads_frame = ui.Frame(height=0)  # filled by _redraw, not a build_fn: see _redraw
                        self._redraw(self._uploads_frame, self._uploads)
                        # pinned at the foot: folded, its header; open, half the page, scrolling inside
                        folded = self.panel.set_up()
                        self._settings_frame = ui.CollapsableFrame("Settings", name="settings", collapsed=folded,
                                                                   height=0 if folded else ui.Fraction(1), **FRAME)
                        self._settings_frame.set_collapsed_changed_fn(self._settings_folded)
                        with self._settings_frame:
                            with ui.ScrollingFrame(name="settings_scroll", horizontal_scrollbar_policy=off):
                                self._settings()
                    self._import_page = ui.ScrollingFrame(visible=False, horizontal_scrollbar_policy=off)
                    with self._import_page:
                        self._import()

    @staticmethod
    def _redraw(frame, build):
        """Builds a frame's content now, rather than at Kit's next draw of it. In Isaac Sim's window Kit never draws
        an empty frame with no height, so a frame left to its build_fn stayed empty for good: the Uploads list was
        blank, its rebuild() asked for every second and never run. A failed build is logged, not silent."""
        frame.clear()
        with frame:
            try:
                build()
            except Exception:  # noqa: BLE001 - the rest of the window still works
                carb.log_error(f"[cognitive3d] couldn't draw part of the window:\n{traceback.format_exc()}")

    def _uploads(self):
        self._live = {}
        self.builds += 1
        with ui.VStack(spacing=6, height=0):
            if not self.panel.ready():
                ui.Label(self.panel.keys_note(), name="keys_note", word_wrap=True, height=0,
                         style={"color": COLORS["busy"]})
            ask = self.panel.switched()
            if ask:  # after a switch to another server or project: files sent to the old one, one question
                ui.Label(ask, name="switched", word_wrap=True, height=0, style={"color": COLORS["busy"]})
                with ui.HStack(height=ROW_HEIGHT, spacing=6):
                    ui.Button("Upload them", width=ui.Fraction(1), name="confirm_switched",
                              clicked_fn=self._confirm_switched)
                    ui.Button("Leave them", width=ui.Fraction(1), name="leave_switched", clicked_fn=self._leave_switched)
            every, scenes = self._scenes()
            self._title(every, scenes)
            if not every:
                ui.Label("No recordings yet. Add a folder in Settings below; finished recordings in it show here "
                         "within 30 s.", name="no_files", word_wrap=True, height=0, style={"color": QUIET})
            elif not scenes:
                ui.Label(f"Nothing matches \u201c{self._query}\u201d.", name="no_match", word_wrap=True, height=0,
                         style={"color": QUIET})
            for scene in scenes:
                self._scene(scene)
        self._shape = _shape(scenes)

    def _scenes(self):
        """(every scene, the ones the search shows, narrowed to what matches)."""
        from cognitive3d_isaac.panel import search

        scenes = self.panel.scenes()
        return scenes, search(scenes, self._query)

    def _title(self, every, shown):
        """The Scenes header: how many scenes there are, and while searching how many show; hidden
        while there are no recordings. "Not read yet" isn't a scene."""
        n = sum(1 for s in every if s.name)
        text = f"Scenes ({sum(1 for s in shown if s.name)} of {n})" if self._query else f"Scenes ({n})"
        if self._scenes_title.text != text:
            self._scenes_title.text = text
        self._scenes_row.visible = bool(every)

    def _search_field(self):
        """The Scenes header's search field, SEARCH_WIDTH wide at the row's right end: a magnifier and
        "Search" over it while it's empty. Each keystroke narrows the list at once."""
        with ui.ZStack(width=SEARCH_WIDTH, height=ROW_HEIGHT):
            self._search = ui.StringField(name="search", height=ROW_HEIGHT)
            with ui.HStack(spacing=4):
                ui.Spacer(width=4)
                with ui.VStack(width=12):
                    ui.Spacer()
                    icon = ui.Image(glyph("menu_search"), width=12, height=12, name="search_icon",
                                    style={"color": QUIET})
                    ui.Spacer()
                label = ui.Label("Search", name="search_hint", style={"color": QUIET})
        self._search_hint = (icon, label)  # hidden themselves, not their row: a hidden row's widgets keep their size
        self._search.model.add_value_changed_fn(lambda m: self._searched(m.get_value_as_string()))

    def _searched(self, text):
        for w in self._search_hint:
            w.visible = not text
        query = text.strip()
        if query != self._query:
            self._query = query
            self._redraw(self._uploads_frame, self._uploads)

    def _fold(self, key, folded):
        """A scene or file the user folded or opened, kept for the list without a search: while searching, everything
        shown is open, and folding then changes nothing for later."""
        if not self._query:
            self.folds[key] = folded

    def _update_uploads(self, scenes):
        """The list's widgets changed in place to these scenes, which have the shape it was built with."""
        for s in scenes:
            live = self._live.get(("scene", s.name or "\0unread"))
            if live is not None:
                live["data"] = s
                self._show_scene(live)
            for f in s.files:
                live = self._live.get(("file", f.path))
                if live is not None:
                    live["data"] = f
                    self._show_file(live)

    def _show_scene(self, live):
        s = live["data"]
        if live.get("status") and s.state in SCENE_ICON:
            image, color = SCENE_ICON[s.state]
            _set_icon(live["status"], image, color, _box(image), s.why, f"scene_{s.state}")
        if live.get("files"):
            live["files"].text = _plural(len(s.files), "file")
        if live.get("info"):
            live["info"][0].tooltip = self._scene_facts(s)

    def _show_file(self, live):
        f = live["data"]
        episodes = f.sessions + f.waiting
        if live.get("count"):
            live["count"].text = _plural(len(episodes), "episode")
        if live.get("status"):
            _set_icon(live["status"], *_state_style(f.state), f.why, f"file_{f.state}")
        for e, w in zip(episodes, live.get("episodes", [])):
            w["label"].text = e.episode or e.name
            w["label"].tooltip = f"{e.name} ({e.session_id})" if e.session_id else e.name
            _set_icon(w["icon"], *_state_style(e.state), e.why, f"episode_{e.state}")
        if live.get("empty"):
            live["empty"].text = f.why or "No episodes yet."

    def _scene(self, scene):
        """One C3D scene as a collapsible section: its name, a status icon while its models are built or sent, how
        many files it has, its facts behind info, and a View drop-down. Its files under it."""
        key = ("scene", scene.name or "\0unread")
        live = self._live[key] = {"data": scene}

        def icons(eat):  # Kit builds a header again when it folds: from the scene as it is now, kept in live
            s = live["data"]
            stage = s.snapshot if s.recorder == "Episode Recorder" else None
            live["status"] = None
            if s.state in SCENE_ICON:
                image, color = SCENE_ICON[s.state]
                live["status"] = _header_icon(glyph(image), s.why, f"scene_{s.state}", eat, color=color,
                                              size=_box(image))
            live["files"] = _count(len(s.files), "file", "scene_files")
            live["info"] = _header_icon(glyph("info"), self._scene_facts(s), "scene_info", eat)
            if s.link or stage:
                _header_dropdown("View", "scene_view", eat, lambda: self._view_menu(live["data"].link, stage))

        frame = _section(scene.name or "Not read yet", "scene", False if self._query else self.folds.get(key, False),
                         lambda folded, k=key: self._fold(k, folded), icons)
        with frame:
            with ui.VStack(height=0, spacing=2):
                for row in scene.files:
                    self._row(row)

    def _view_menu(self, link, stage):
        """A scene's View drop-down: View in Cognitive3D (its dashboard page) and, for Episode Recorder, View in Isaac
        Sim (its stage snapshot)."""
        self._menu = ui.Menu("View", name="view_menu")  # kept, so it lives while it's shown
        with self._menu:
            if link:
                ui.MenuItem("View in Cognitive3D", name="scene_link", triggered_fn=lambda u=link: webbrowser.open(u))
            if stage:
                ui.MenuItem("View in Isaac Sim", name="open_stage", triggered_fn=lambda p=stage: self._open_stage(p))
        self._menu.show()

    @staticmethod
    def _scene_facts(scene):
        n = len(scene.files)
        if not scene.name:
            return f"{n} file{'' if n == 1 else 's'}: still being written, or not looked at yet"
        parts = [scene.recorder] if scene.recorder else []
        parts.append(f"version {scene.version}" if scene.version else "not in Cognitive3D yet")
        if scene.models:
            parts.append(", ".join(scene.models))
        parts.append(f"{n} file{'' if n == 1 else 's'}")
        parts.append(f"{scene.sessions} session{'' if scene.sessions == 1 else 's'}")
        if scene.last_upload:
            t = time.localtime(scene.last_upload)
            same_day = time.strftime("%Y%m%d", t) == time.strftime("%Y%m%d")
            parts.append("last upload " + time.strftime("%H:%M" if same_day else "%b %d", t))
        return " · ".join(parts)

    def _open_stage(self, path):
        """View in Isaac Sim: the Episode Recorder's stage snapshot, by Isaac Sim's File > Open, which asks first about
        unsaved changes to the stage open now."""
        try:
            import omni.kit.window.file as file_window

            file_window.open_stage(path)
        except ImportError:
            import omni.usd

            omni.usd.get_context().open_stage(path)

    def _confirm_switched(self):
        self.panel.confirm_switched()
        self.worker.poke()
        self._next_refresh = 0.0

    def _leave_switched(self):
        self.panel.leave_switched()
        self._next_refresh = 0.0

    def _row(self, row):
        """One file as a nested collapsible section: its name, how many episodes it lists, Upload or Retry when one
        applies, and its status icon, its episodes' summed up as a Dropbox folder's. Its episodes under it, indented,
        each with Replay and its own status icon. Open at first unless it's uploaded when first drawn."""
        key = ("file", row.path)
        episodes = row.sessions + row.waiting
        live = self._live[key] = {"data": row, "episodes": []}

        def icons(eat):  # from the file as it is now, kept in live (Kit builds a header again when it folds)
            r = live["data"]
            eps = r.sessions + r.waiting
            live["count"] = _count(len(eps), "episode", "file_episodes") if eps else None
            if r.action in ("Upload", "Retry"):
                action = "upload" if r.action == "Upload" else "menu_refresh"
                _header_icon(glyph(action), r.action, "action", eat, lambda: self._act(live["data"]), size=_box(action))
            glyph_name, color, size = _state_style(r.state)
            live["status"] = _header_icon(glyph(glyph_name), r.why, f"file_{r.state}", eat, color=color, size=size)
            # ⋮ in a narrow slot (its canvas is 4:5, so the dots stay round): a 215 px panel has no room to spare
            _header_icon(glyph("more_vertical"), "More", "file_more", eat, lambda: self._file_menu(live["data"]),
                         size=(MORE_WIDTH, _box("more_vertical")), width=MORE_WIDTH)

        # decided when the file is first drawn, then only the user's clicks change it: a file that turns uploaded
        # while it's in view stays as it was
        # while searching, open
        folded = False if self._query else self.folds.setdefault(key, row.state == "uploaded")
        frame = _section(row.shown or row.name, "file", folded, lambda f, k=key: self._fold(k, f), icons)
        with frame:
            with ui.VStack(height=0, spacing=2):
                for ep in episodes:
                    with ui.HStack(height=ROW_HEIGHT, spacing=2):
                        ui.Spacer(width=INDENT)
                        label = ui.Label(ep.episode or ep.name, name="episode", elided_text=True,
                                         tooltip=f"{ep.name} ({ep.session_id})" if ep.session_id else ep.name)
                        if ep.link and ep.state == "uploaded":
                            _icon_button(glyph("timeline_play"), "Replay in C3D Session Replay", "episode_link",
                                         lambda u=ep.link: webbrowser.open(u), size=_box("timeline_play"))
                        else:
                            ui.Spacer(width=ICON_BUTTON)  # the status icons stay in one column
                        live["episodes"].append({"label": label, "icon": _state_icon(ep.state, ep.why, "episode")})
                        ui.Spacer(width=4)
                if not episodes:
                    with ui.HStack(height=0):
                        ui.Spacer(width=INDENT)
                        live["empty"] = ui.Label(row.why or "No episodes yet.", word_wrap=True, height=0,
                                                 style={"color": QUIET})

    def _eye(self, field, name):
        """The eye at a key field's right: shows what's typed, or hides it again."""
        button = ui.Button("", image_url=glyph("eye"), image_width=14, image_height=14, width=22, height=ROW_HEIGHT,
                           name=f"{name}_eye", tooltip="Show key")

        def toggle():
            field.password_mode = not field.password_mode
            button.image_url = glyph("eye" if field.password_mode else "eye_slash")
            button.tooltip = "Show key" if field.password_mode else "Hide key"

        button.set_clicked_fn(toggle)

    def _key_icon(self, kind):
        """A key's status icon: valid, invalid, missing, not checked (Cognitive3D didn't answer) or checking. The tooltip
        sits on the frame, with no colour style, so only the icon is tinted."""
        state, why = self._key_states.get(kind, ("checking", "asking Cognitive3D..."))
        name, color, says = KEY_ICON[state]
        self._key_icons[kind].tooltip = f"{says}: {why}"
        ui.Image(glyph(name), width=16, height=ROW_HEIGHT, name=f"{kind}_key_{state}", style={"color": color})

    def _check_keys(self):
        """Asks Cognitive3D about each key, off the UI thread: when the panel opens, the keys change, after Save and
        after Check."""
        self._key_states = {}
        for frame in self._key_icons.values():
            frame.rebuild()

        def states():
            from cognitive3d_isaac.panel import Panel

            p = Panel()
            try:
                return p.key_states()
            finally:
                p.close()

        def done(result):
            self._key_states = ({k: ("unknown", str(result)) for k in KEY_KIND.values()}
                                if isinstance(result, Exception) else result)
            for frame in self._key_icons.values():
                frame.rebuild()

        self._later(states, done)

    def _settings_folded(self, folded):
        """Settings pinned at the foot: folded, just its header; open, half the page (the list keeps the other)."""
        self._settings_frame.height = ui.Pixel(0) if folded else ui.Fraction(1)

    def _file_menu(self, row):
        """A file's ⋮ menu: Remove from list, greyed out while the file uploads."""
        self._menu = ui.Menu("More", name="file_menu")  # kept, so it lives while it's shown
        with self._menu:
            ui.MenuItem("Remove from list", name="remove_file", enabled=row.status != "uploading",
                        triggered_fn=lambda r=row: self._confirm_remove(r))
        self._menu.show()

    def _confirm_remove(self, row):
        """Kit's own confirmation, modal (Enter removes, Escape cancels): Remove takes the file off the list."""
        from omni.kit.window.popup_dialog import MessageDialog

        def remove(dialog):
            dialog.hide()
            try:
                self.panel.remove(row)
            except (ValueError, KeyError) as e:  # it started uploading meanwhile, or it's gone
                self._say(str(e).strip("'\""))
            self.worker.poke()
            self._next_refresh = 0.0

        self._dialog = MessageDialog(title="Remove from list", message=self.panel.remove_question(row),
                                     ok_label="Remove", cancel_label="Cancel", ok_handler=remove,
                                     cancel_handler=lambda dialog: dialog.hide())
        self._dialog.show()

    def _act(self, row):
        link = self.panel.act(row)
        if link:
            webbrowser.open(link)
        else:
            self.worker.poke()
        self._next_refresh = 0.0

    # -- Import

    def _import(self):
        heading = {"font_size": 16}
        quiet = {"color": QUIET}
        with ui.VStack(spacing=4, height=0):
            ui.Label("Import reads Cognitive3D with the organization key in Uploads > Settings > API keys.",
                     word_wrap=True,
                     height=0, style=quiet)
            ui.Spacer(height=4)
            ui.Label("Sessions", height=0, style=heading)
            self._tags_frame = ui.Frame(build_fn=self._tag_part, height=0)
            ui.Label("or Session Replay links or session ids, one per line:", word_wrap=True, height=0, style=quiet)
            self._links = ui.StringField(name="import_links", multiline=True, height=60)
            ui.Spacer(height=8)
            ui.Label("Save to", height=0, style=heading)
            self._import_out = ui.StringField(name="import_out", height=ROW_HEIGHT)
            self._import_out.model.set_value(self.panel.import_folder())
            with ui.HStack(height=ROW_HEIGHT, spacing=6):
                ui.Button("Browse...", name="browse_import_out",
                          clicked_fn=lambda: self._pick_folder(self._import_out, "Save imports in"))
                ui.Spacer()
            ui.Label("Each import goes in a new folder inside it: import-<date>-<time>.", word_wrap=True, height=0,
                     style=quiet)
            ui.Spacer(height=4)
            ui.Label("Look for original files in (optional)", height=0)
            self._import_from = ui.StringField(name="import_from", height=ROW_HEIGHT)
            self._import_from.model.set_value(self.panel.import_from())
            with ui.HStack(height=ROW_HEIGHT, spacing=6):
                ui.Button("Browse...", name="browse_import_from",
                          clicked_fn=lambda: self._pick_folder(self._import_from, "Original files"))
                ui.Spacer()
            ui.Label("An episode whose file is found there, or was uploaded from this computer, is copied from it; "
                     "the rest are rebuilt from Cognitive3D.", word_wrap=True, height=0, style=quiet)
            ui.Spacer(height=8)
            with ui.HStack(height=ROW_HEIGHT, spacing=6):
                ui.Button("Import", width=100, name="import", clicked_fn=self._start_import)
                ui.Spacer()
            self._import_status = ui.Label("", name="import_status", word_wrap=True, height=0,
                                           style={"color": COLORS["busy"]})
            self._results_frame = ui.Frame(build_fn=self._import_results, height=0)

    def _tag_part(self):
        with ui.VStack(spacing=4, height=0):
            tags = self._tags
            with ui.HStack(height=ROW_HEIGHT, spacing=6):
                ui.Label("Tag", width=36)
                if isinstance(tags, list) and tags:
                    self._tag_combo = ui.ComboBox(0, "(none)", *tags, name="import_tag")
                    self._tag_field = None
                else:
                    self._tag_combo = None
                    self._tag_field = ui.StringField(name="import_tag_text", height=ROW_HEIGHT)
                ui.Button("Refresh", width=80, name="refresh_tags", clicked_fn=self._load_tags)
            if isinstance(tags, str):
                ui.Label(tags, name="tags_note", word_wrap=True, height=0, style={"color": QUIET})
            elif tags == []:
                ui.Label("The organization has no tags yet: type one.", name="tags_note", word_wrap=True, height=0,
                         style={"color": QUIET})

    def _tag(self):
        if self._tag_combo is not None:
            i = self._tag_combo.model.get_item_value_model().as_int
            return self._tags[i - 1] if i > 0 else ""
        return self._tag_field.model.get_value_as_string().strip() if self._tag_field is not None else ""

    def _load_tags(self):
        self._tags = "Listing the organization's tags..."
        self._tags_frame.rebuild()

        def tags():
            from cognitive3d_isaac.panel import Panel

            p = Panel()
            try:
                return p.tags()
            finally:
                p.close()

        def done(result):
            self._tags = str(result) if isinstance(result, Exception) else list(result)
            self._tags_frame.rebuild()

        self._later(tags, done)

    def _start_import(self):
        if self._importing:
            return
        tag, links = self._tag(), self._links.model.get_value_as_string()
        out, look = self._import_out.model.get_value_as_string(), self._import_from.model.get_value_as_string()
        self._importing, self._import_result = True, None
        self._import_lines.clear()
        self._import_status.text = "Importing..."
        self._results_frame.rebuild()
        lines = self._import_lines

        def run():
            from cognitive3d_isaac.panel import Panel

            p = Panel()
            try:
                return p.import_sessions(tag=tag, links=links, out=out, look_in=look, log=lines.append)
            finally:
                p.close()

        def done(result):
            self._importing = False
            if isinstance(result, Exception):
                self._import_status.text = str(result)
                return
            self._import_result = result
            self._import_status.text = self.panel.import_summary(*result)
            self._results_frame.rebuild()

        self._later(run, done)

    def _import_results(self):
        with ui.VStack(spacing=2, height=0):
            if not self._import_result:
                return
            target, report = self._import_result
            for r in self.panel.import_rows(report):
                ui.Line(height=1, style={"color": 0x30FFFFFF})
                with ui.HStack(height=ROW_HEIGHT, spacing=4):
                    ui.Label(r.name, elided_text=True, tooltip=r.session, name="import_name")
                    with ui.VStack(width=10):
                        ui.Spacer()
                        ui.Circle(radius=4, width=10, height=10, style={"background_color": COLORS[r.color]})
                        ui.Spacer()
                    ui.Label(r.label, name="import_row", width=0)
                    ui.Spacer(width=10)  # clear of the scroll bar
                if r.why:
                    ui.Label(r.why, name="import_why", word_wrap=True, height=0, style={"color": QUIET})
            if report.manifest:
                ui.Spacer(height=4)
                with ui.HStack(height=ROW_HEIGHT, spacing=6):
                    ui.Button("Open folder", width=110, name="open_import",
                              clicked_fn=lambda t=target: webbrowser.open(Path(t).absolute().as_uri()))
                    ui.Spacer()
                ui.Label(f"Manifest: {report.manifest}", name="import_manifest", word_wrap=True, height=0,
                         style={"color": QUIET})

    # -- Settings

    def _settings(self):
        """Nested sections, as the Foxglove extension's Settings: API keys, Folders, Uploads, Server (folded), Check.
        Each row: a label (40% of the width, so a narrow panel keeps its fields), an info icon, the field."""
        from cognitive3d_isaac.account import ORG_KEY_HELP

        with ui.VStack(spacing=6, height=0):
            with ui.CollapsableFrame("API keys", name="keys", collapsed=False, height=0, **FRAME):
                with ui.VStack(spacing=4, height=0):
                    self._account_line = ui.Label(self.panel.account()[1], name="account", word_wrap=True, height=0,
                                                  style={"color": QUIET})
                    for label, name, tip in (("Developer Key", "developer_key", DEVELOPER_KEY_HELP),
                                             ("Application Key", "application_key", APPLICATION_KEY_HELP),
                                             ("Organization key", "org_key",
                                              f"Uploads{' and import' if IMPORT_TAB else ''} read Cognitive3D with "
                                              f"{ORG_KEY_HELP}. Nothing is "
                                              "uploaded without it: each upload first asks Cognitive3D what it holds "
                                              "of the file, so no session is made twice.")):
                        with self._field_row(label, tip, f"{name}_info"):
                            field = ui.StringField(password_mode=True, name=name, tooltip=tip, height=ROW_HEIGHT)
                            setattr(self, f"_{name}", field)
                            self._key_tips[name] = tip
                            self._eye(field, name)
                            kind = KEY_KIND[name]
                            self._key_icons[kind] = ui.Frame(width=18, name=f"{name}_state",
                                                             build_fn=lambda k=kind: self._key_icon(k))
                    self._org_state = ui.Label("", name="org_key_state", word_wrap=True, height=0, visible=False,
                                               style={"color": QUIET})
                    with ui.HStack(height=ROW_HEIGHT, spacing=6):
                        ui.Button("Save", width=80, name="save_keys", clicked_fn=self._save_keys,
                                  tooltip="Checks the keys you changed with Cognitive3D and keeps them in this "
                                          "computer's keyring")
                        ui.Spacer()
            with ui.CollapsableFrame("Folders", name="folders", collapsed=False, height=0, **FRAME):
                with ui.VStack(spacing=4, height=0):
                    self._folders_frame = ui.Frame(build_fn=self._folder_list, height=0)
                    with self._field_row("Add a folder", "A folder of finished recordings. auto uploads each one as "
                                         "it finishes; manual waits for Upload.", "folders_info"):
                        self._new_folder = ui.StringField(name="new_folder", height=ROW_HEIGHT)
                    with ui.HStack(height=ROW_HEIGHT, spacing=6):
                        ui.Button("Browse...", width=ui.Fraction(1), clicked_fn=self._browse)
                        self._new_mode = ui.ComboBox(0, *MODES, width=ui.Fraction(1), name="new_folder_mode")
                        ui.Button("Add", width=ui.Fraction(1), name="add_folder", clicked_fn=self._add)
                    self._waiting_frame = ui.Frame(build_fn=self._waiting_row, height=0)
            with ui.CollapsableFrame("Uploads", name="upload_options", collapsed=False, height=0, **FRAME):
                with ui.VStack(spacing=4, height=0):
                    with self._field_row("Models", "full: NVIDIA's converters. boxes: a box per body. off: no models.",
                                         "models_info"):
                        self._models = ui.ComboBox(MODELS.index(self.panel.models()), *MODELS, name="models")
                    with self._field_row("Session name", "The name each uploaded session gets in Cognitive3D. "
                                         "Empty: each session's id.", "session_name_info"):
                        self._session_name = ui.StringField(name="session_name", height=ROW_HEIGHT)
                        self._session_name.model.set_value(self.panel.session_name())
                    with self._field_row("Task packages", "Your own Isaac Lab tasks are found by themselves, "
                                         "and Isaac Lab's own need none. List a module here, e.g. my_tasks, only for "
                                         "a task whose id its code builds at run time.",
                                         "task_packages_info"):
                        self._task_packages = ui.StringField(name="task_packages", height=ROW_HEIGHT)
                        self._task_packages.model.set_value(", ".join(self.panel.task_packages()))
                    with ui.HStack(height=ROW_HEIGHT, spacing=6):
                        ui.Button("Apply", width=80, name="apply_uploads", clicked_fn=self._apply_uploads)
                        ui.Spacer()
            with ui.CollapsableFrame("Server", name="server", collapsed=True, height=0, **FRAME):
                self._server_frame = ui.Frame(build_fn=self._server_part, height=0)
            with ui.CollapsableFrame("Check", name="check_section", collapsed=False, height=0, **FRAME):
                with ui.VStack(spacing=4, height=0):
                    with ui.HStack(height=ROW_HEIGHT, spacing=6):
                        ui.Label("The keys, the project, the connection, the clock, Isaac Sim, the task packages and "
                                 "each folder", word_wrap=True, height=0, style={"color": QUIET})
                        ui.Button("Run", width=56, name="check", clicked_fn=self._check)
                    self._check_frame = ui.Frame(build_fn=self._check_lines, height=0)

    def _field_row(self, label, info, name):
        """A row as Isaac Sim's own panels lay them out: the label (40% of the width), its info icon, then what's opened
        inside the returned HStack."""
        row = ui.HStack(height=ROW_HEIGHT, spacing=4)
        with row:
            ui.Label(label, width=ui.Percent(40), alignment=ui.Alignment.LEFT_CENTER, tooltip=info, elided_text=True)
            self._info(info, name)
        return row

    def _heading(self, text, info, name, style=None):
        """A heading with an info icon whose tooltip holds its help, so the page shows only what's set."""
        with ui.HStack(height=0, spacing=4):
            ui.Label(text, width=0, height=0, style=style or {})
            self._info(info, name)
            ui.Spacer()

    @staticmethod
    def _info(text, name):
        import carb.tokens

        # no colour style: a widget's colour is its tooltip's too, and tinted text is hard to read on the tooltip
        ui.Image(carb.tokens.get_tokens_interface().resolve("${glyphs}/info.svg"), width=16, height=ROW_HEIGHT,
                 name=name, tooltip=text)

    def _server_part(self):
        """The API host, read-only until Edit (behind a warning); none to edit while the environment sets it."""
        import carb.tokens

        api_host, data_host, source = self.panel.server()
        editing = self._editing_server and source != "environment"
        with ui.VStack(spacing=4, height=0):
            ui.Spacer(height=2)
            note = {"environment": "Set by environment variables for this run.",
                    "default": "Cognitive3D's own server."}.get(source, "Keys are kept per server.")
            self._heading("API host", f"{note} The data host below, where uploads go, is the API host with data. in "
                          "place of api.", "server_info")
            with ui.HStack(height=ROW_HEIGHT, spacing=6):
                self._api_host = ui.StringField(name="api_host", height=ROW_HEIGHT, enabled=editing)
                self._api_host.model.set_value(api_host)
                if source != "environment" and not editing:
                    ui.Image(carb.tokens.get_tokens_interface().resolve("${glyphs}/Warning_Log.svg"), width=16,
                             height=ROW_HEIGHT, name="server_warning", tooltip=SERVER_WARNING)
                    ui.Button("Edit", width=56, name="edit_server", tooltip=SERVER_WARNING,
                              clicked_fn=self._edit_server)
            ui.Label("Data host", height=0)
            self._data_host = ui.StringField(name="data_host", height=ROW_HEIGHT, enabled=False)
            self._data_host.model.set_value(data_host)
            if editing:  # the data host follows what's typed; empty while it isn't an API host
                self._api_host.model.add_value_changed_fn(
                    lambda m: self._data_host.model.set_value(self._data_host_of(m.get_value_as_string())))
                with ui.HStack(height=ROW_HEIGHT, spacing=6):
                    ui.Button("Save", width=ui.Fraction(1), name="save_server", clicked_fn=self._save_server)
                    ui.Button("Cancel", width=ui.Fraction(1), name="cancel_server", clicked_fn=self._keep_server)
                    ui.Button("Default", width=ui.Fraction(1), name="default_server", clicked_fn=self._default_server)
                    ui.Spacer()

    @staticmethod
    def _data_host_of(text):
        from cognitive3d_isaac.account import SignInError, hosts_for

        try:
            return hosts_for(text)[1]
        except SignInError:
            return ""

    def _edit_server(self):
        self._editing_server = True
        self._server_frame.rebuild()

    def _keep_server(self):
        self._editing_server = False
        self._server_frame.rebuild()

    def _save_server(self, api_host=None):
        from cognitive3d_isaac.account import SignInError

        try:
            api_host, _ = self.panel.set_server(api_host or self._api_host.model.get_value_as_string())
        except SignInError as e:
            self._say(str(e))
            return
        self._editing_server = False
        self._server_frame.rebuild()
        acct, _ = self.panel.account()
        self._say(f"Server saved: {api_host}. " + (
            "Its saved keys are back." if acct and not acct.missing(plain=True) else
            "Keys are kept per server: enter this one's in API keys."))
        self.worker.poke()
        self._next_refresh = 0.0

    def _default_server(self):
        from cognitive3d_isaac.account import DEFAULT_HOSTS

        self._save_server(DEFAULT_HOSTS[1])

    def _apply_uploads(self):
        """Settings > Uploads' Apply: the models, the session name and the task packages, each checked first."""
        mode = MODELS[self._models.model.get_item_value_model().as_int]
        try:
            self.panel.set_session_name(self._session_name.model.get_value_as_string())
            self.panel.set_task_packages(self._task_packages.model.get_value_as_string())
        except ValueError as e:
            self._say(str(e))
            return
        self.panel.set_models(mode)
        name, names = self.panel.session_name(), self.panel.task_packages()
        self._session_name.model.set_value(name)
        self._task_packages.model.set_value(", ".join(names))
        self._say(f"Uploads from now on: models {mode}; "
                  + (f'sessions named "{name}"' if name else "sessions named by their ids") + "; "
                  + (f"Isaac Lab files read with the tasks from {', '.join(names)} (run Check to see they import; "
                     "Retry a file that failed because its task wasn't registered)." if names else
                     "Isaac Lab files read with Isaac Lab's own tasks only."))
        self.worker.poke()

    def _show_keys(self, acct):
        """Each key field shows its saved key, hidden (the eye shows it): when the panel opens, after Save, and when
        the keys change (another server, say). A field the user has typed in is left as typed. A key an environment
        variable sets is shown read-only, and the panel names no variable."""
        keys = {"developer_key": (acct.dev_key, acct.sources.get("developer")) if acct else (None, None),
                "application_key": (acct.app_key, acct.sources.get("application")) if acct else (None, None),
                "org_key": (acct.read_key, acct.sources.get("read")) if acct else (None, None)}
        for name, (key, source) in keys.items():
            field = getattr(self, f"_{name}")
            if field.model.get_value_as_string() == self._key_shown.get(name, ""):  # not typed in since
                field.model.set_value(key or "")
                self._key_shown[name] = key or ""
            env = source == "environment"
            field.read_only = env
            field.tooltip = "Set by an environment variable" if env else self._key_tips[name]

    def _save_keys(self):
        """One Save for the three keys: the ones changed from what the fields showed. The Developer Key and the
        Application Key go together when either changed, then the organization key when it changed. An emptied field
        keeps the saved key and shows it again."""
        typed = {}
        for name in KEY_KIND:
            field = getattr(self, f"_{name}")
            typed[name] = field.model.get_value_as_string().strip()
            if not typed[name] and self._key_shown.get(name):
                field.model.set_value(self._key_shown[name])
        changed = {n for n, v in typed.items() if v and v != self._key_shown.get(n, "")}
        if not changed:
            self._say("Nothing changed: type a new key over the one shown, then Save." if any(typed.values()) else
                      "Type a key first: the Developer Key and the Application Key together, and the organization key.")
            return
        dev_key, app_key = (typed[n] or self._key_shown.get(n, "") for n in ("developer_key", "application_key"))
        project = bool(changed & {"developer_key", "application_key"})
        org_key = typed["org_key"] if "org_key" in changed else ""
        self._say("Checking the keys with Cognitive3D...")
        saved = []  # the fields whose keys were kept, so they show as saved even if a later one is refused

        def save():
            from cognitive3d_isaac.panel import Panel

            p = Panel()  # its own connection: this runs off the UI thread
            said = []
            try:
                if project:
                    acct = p.save_keys(dev_key, app_key)
                    saved.extend(("developer_key", "application_key"))
                    said.append(f"Keys saved: uploads go to {acct.project_name} (project {acct.project_id}).")
                if org_key:
                    acct = p.save_org_key(org_key)
                    saved.append("org_key")
                    said.append(f"Organization key saved: it reads {acct.project_name or 'the project'}."
                                if acct.project_id is not None else "Organization key saved: whether it reads the "
                                "project is checked once the Developer Key and the Application Key are saved.")
                return " ".join(said)
            except Exception as e:  # noqa: BLE001 - what was saved before it is said too
                raise type(e)(" ".join([*said, str(e)])) from e
            finally:
                p.close()

        def done(result):
            for name in saved:  # the field holds the saved key now: shown, not typed
                self._key_shown[name] = getattr(self, f"_{name}").model.get_value_as_string()
            self._say(str(result))
            if not saved:
                return
            self._tags = None
            self.panel._account = (0.0, None)
            self.worker.poke()
            self._next_refresh = 0.0

        self._later(save, done)

    def _folder_list(self):
        with ui.VStack(spacing=4, height=0):
            folders = self.panel.folders()
            if not folders:
                ui.Label("None yet.", height=0, style={"color": QUIET})
            for f in folders:
                with ui.HStack(height=ROW_HEIGHT, spacing=6):
                    ui.Label(f["path"], name="folder", tooltip=f"{f['path']} ({f['pattern']})", elided_text=True,
                             width=ui.Fraction(1), height=ROW_HEIGHT)
                    ui.Button("", image_url=glyph("copy"), image_width=14, image_height=14, width=22, height=22,
                              name="copy_folder", tooltip="Copy the folder's path",
                              clicked_fn=lambda p=f["path"]: self._copy(p))
                with ui.HStack(height=ROW_HEIGHT, spacing=6):
                    combo = ui.ComboBox(MODES.index(f["mode"]), *MODES, width=70, name="folder_mode")
                    combo.model.add_item_changed_fn(
                        lambda m, _i, p=f["path"]: self._set_mode(p, MODES[m.get_item_value_model().as_int]))
                    ui.Spacer()
                    ui.Button("Remove", width=64, name="remove_folder",
                              clicked_fn=lambda p=f["path"]: self._remove(p))

    def _waiting_row(self):
        # always a container, even empty: a frame whose build adds nothing keeps what it showed before
        with ui.VStack(height=0, spacing=4):
            if not self._waiting:
                return
            folder, paths = self._waiting
            ui.Label(f"{len(paths)} file{'s are' if len(paths) > 1 else ' is'} already in {Path(folder).name}. "
                     "Upload them?", name="waiting", word_wrap=True, height=0, style={"color": COLORS["busy"]})
            with ui.HStack(height=ROW_HEIGHT, spacing=6):
                ui.Button("Upload them", width=ui.Fraction(1), name="confirm_existing", clicked_fn=self._confirm)
                ui.Button("Leave them", width=ui.Fraction(1), name="leave_existing", clicked_fn=self._leave)

    def _set_mode(self, path, mode):
        self.panel.set_mode(path, mode)
        self.worker.poke()

    def _remove(self, path):
        self.panel.remove_folder(path)
        self.worker.poke()
        self._next_refresh = 0.0

    def _browse(self):
        self._pick_folder(self._new_folder, "Folder to watch")

    def _pick_folder(self, field, title):
        from omni.kit.window.filepicker import FilePickerDialog

        def apply(filename, dirname):
            field.model.set_value(str(Path(dirname or "") / (filename or "")))
            dialog.hide()

        dialog = FilePickerDialog(title, apply_button_label="Choose", click_apply_handler=apply,
                                  click_cancel_handler=lambda *_: dialog.hide())
        dialog.show()

    def _add(self):
        path = self._new_folder.model.get_value_as_string().strip()
        mode = MODES[self._new_mode.model.get_item_value_model().as_int]
        try:
            waiting = self.panel.add_folder(path, mode)
        except (FileNotFoundError, ValueError) as e:
            self._say(str(e))
            return
        self._say("")
        self._new_folder.model.set_value("")
        self._waiting = (str(Path(path).absolute()), waiting) if waiting else None
        self._waiting_frame.rebuild()
        self.worker.poke()
        self._next_refresh = 0.0

    def _confirm(self):
        self.panel.confirm(self._waiting[1])
        self._waiting = None
        self._waiting_frame.rebuild()
        self.worker.poke()

    def _leave(self):
        self._waiting = None
        self._waiting_frame.rebuild()

    def _check_lines(self):
        with ui.VStack(spacing=2, height=0):
            if self._checks is None:
                return
            if isinstance(self._checks, str):
                ui.Label(self._checks, height=0, style={"color": QUIET})
                return
            for c in self._checks:
                tag, color = LEVEL[c.level]
                with ui.HStack(height=0, spacing=6):
                    ui.Label(tag, width=40, name="check_level", style={"color": color})
                    with ui.VStack(height=0):
                        ui.Label(f"{c.name}: {c.detail}", name="check_line", word_wrap=True, height=0)
                        if c.remedy and c.level != "ok":
                            ui.Label(c.remedy, word_wrap=True, height=0, style={"color": QUIET})

    def _check(self):
        self._checks = "Checking..."
        self._check_frame.rebuild()

        def check():
            from cognitive3d_isaac.panel import Panel

            p = Panel()
            try:
                return p.check()
            finally:
                p.close()

        def done(result):
            self._checks = f"Check failed: {result}" if isinstance(result, Exception) else result
            self._check_frame.rebuild()
            self._check_keys()

        self._later(check, done)
