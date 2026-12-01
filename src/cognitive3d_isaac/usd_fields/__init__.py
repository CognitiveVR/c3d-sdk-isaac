"""Kit's own prim metadata (`hide_in_stage_window`, `no_delete`, on the stage snapshots Isaac Sim writes), registered
with the USD the plugin reads stages with outside Kit (usd-core), so a flattened copy keeps them instead of printing
"Failed copying metadata: Cannot set value for unknown field" once per prim and field. Inside Kit they are
registered already, and nothing is added."""
from pathlib import Path

FIELDS = ("hide_in_stage_window", "no_delete")
_done = False


def register():
    global _done
    if _done:
        return
    from pxr import Plug

    reg = Plug.Registry()
    known = {k for p in reg.GetAllPlugins() for k in (p.metadata.get("SdfMetadata") or {})}
    if not set(FIELDS) <= known:
        reg.RegisterPlugins(str(Path(__file__).parent))
    _done = True
