"""The extension: Window > Cognitive3D and a Cognitive3D menu in the top bar (as Foxglove's: the panel, the dashboard),
and the background worker that watches folders and uploads.

The worker starts with the extension, so with Autoload on the uploads go on whether or not the window is open; an
upload a restart interrupted is picked up again (state.Record.resume)."""
import carb
import omni.ext
from omni.kit.menu.utils import MenuHelperExtensionFull

_INSTANCE = None


def get_instance():
    """The running extension (its worker and window), for tests."""
    return _INSTANCE


class Cognitive3DExtension(omni.ext.IExt, MenuHelperExtensionFull):
    WINDOW_NAME = "Cognitive3D"
    MENU_GROUP = "Window"

    def on_startup(self, ext_id: str) -> None:
        from cognitive3d_isaac.panel import Worker

        global _INSTANCE
        self._worker = Worker(log=lambda m: carb.log_info(f"[cognitive3d] {m}"))
        self._worker.start()
        _INSTANCE = self
        self.menu_startup(lambda: self._make_window(), self.WINDOW_NAME, self.WINDOW_NAME, self.MENU_GROUP)
        from omni.kit.menu.utils import MenuItemDescription, add_menu_items

        self._top_menu = [
            MenuItemDescription(name="Cognitive3D Panel", onclick_fn=self.show_panel),
            MenuItemDescription(name="Open Dashboard", onclick_fn=self.open_dashboard),
        ]
        add_menu_items(self._top_menu, self.WINDOW_NAME)

    def show_panel(self, *_):
        import omni.ui as ui

        ui.Workspace.show_window(self.WINDOW_NAME, True)

    def open_dashboard(self, *_):
        """The Cognitive3D dashboard of the server in Settings > Server."""
        import webbrowser

        from cognitive3d_isaac import account as A
        from cognitive3d_isaac.state import Record

        record = Record()
        try:
            api_host = A.hosts_now(record)[1]
        finally:
            record.close()
        webbrowser.open(A.dashboard_home(api_host))

    def _make_window(self):
        from .window import Cognitive3DWindow

        return Cognitive3DWindow(self.WINDOW_NAME, self._worker)

    @property
    def worker(self):
        return self._worker

    def on_shutdown(self) -> None:
        global _INSTANCE
        _INSTANCE = None
        from omni.kit.menu.utils import remove_menu_items

        remove_menu_items(self._top_menu, self.WINDOW_NAME)
        self.menu_shutdown()
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
