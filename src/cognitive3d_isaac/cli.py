"""The c3d-isaac command: upload, login, watch, list, status, doctor and import."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__

MODELS = ("full", "boxes", "off")  # models.build.MODES, without importing the builder for --help
RECIPES = ("basic", "full")


def _session_name(text):
    from .session.build import session_name

    try:
        return session_name(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _task_package(text):
    from .readers.isaac_lab_task import package_names

    try:
        names = package_names(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    if len(names) != 1:
        raise argparse.ArgumentTypeError("one module per --task-package")
    return names[0]


def parser():
    p = argparse.ArgumentParser(
        prog="c3d-isaac",
        description="Upload finished Isaac Sim Episode Recorder files and Isaac Lab recorder datasets to Cognitive3D "
                    "as robot sessions, and import sessions back as Isaac files.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")
    up = sub.add_parser(
        "upload", help="upload one finished file",
        description="Upload one finished file: its models, then each episode as a session. Cognitive3D is asked "
                    "first what it holds of the file (by its content), so no session is made twice: episodes it "
                    "has are not sent again. Done when C3D lists every session and holds every pose sample. Exit "
                    "codes: 0 uploaded, 1 failed, 2 not a recorder's file, 75 try again later. Keys come from "
                    "c3d-isaac login, or the environment: C3D_DEVELOPER_API_KEY, C3D_APPLICATION_API_KEY and "
                    "C3D_ORG_API_KEY (and C3D_DATA_HOST with C3D_API_HOST for other hosts). No upload goes "
                    "without the organization key.")
    up.add_argument("file", nargs="?", help="the file to upload")
    up.add_argument("--folder", help="upload every Not uploaded file in this folder instead (the one confirmation "
                                     "for files that were already there, and manual mode's Upload)")
    up.add_argument("--models", choices=MODELS, default="full",
                    help="full: NVIDIA's converters (default); boxes: a box per body; off: no models, an empty scene")
    up.add_argument("--recipe", choices=RECIPES, default="full",
                    help="what the replay recipe keeps: full (default: with velocities, so import rebuilds them) or "
                         "basic")
    up.add_argument("--session-name", type=_session_name, metavar="NAME",
                    help="the name every session from it gets in Cognitive3D (default: the panel's Session name "
                         "setting, else each session's id)")
    up.add_argument("--resend", action="store_true", help="send again even if it was sent or uploaded before")
    up.add_argument("--wait", type=float, default=900, metavar="SECONDS",
                    help="how long to wait for C3D to list the sessions (default 900)")
    up.add_argument("--task-package", action="append", default=[], type=_task_package, metavar="MODULE",
                    help="a module to import so an Isaac Lab task is registered, for one whose id its code builds at "
                         "run time: your own tasks are otherwise found by themselves (repeatable; default: the panel's "
                         "Task packages setting)")
    up.add_argument("--json", action="store_true", help="print the result as JSON")
    w = sub.add_parser(
        "watch", help="watch folders and upload finished files",
        description="Watch folders and upload each finished file. With a folder, add it (or change it) first. Without "
                    "one, watch every folder added before. Runs until stopped, so it can run as a service.")
    w.add_argument("folder", nargs="?")
    mode = w.add_mutually_exclusive_group()
    mode.add_argument("--auto", dest="mode", action="store_const", const="auto",
                      help="upload each finished file by itself (the default)")
    mode.add_argument("--manual", dest="mode", action="store_const", const="manual",
                      help="list finished files and wait for c3d-isaac upload --folder")
    w.add_argument("--pattern", help="which files, relative to the folder (default **/*.hdf5)")
    w.add_argument("--remove", action="store_true", help="stop watching the folder")
    w.add_argument("--existing", choices=("upload", "skip"),
                   help="files already in the folder: upload them, or leave them waiting (the default without a "
                        "terminal; in one, you're asked)")
    w.add_argument("--once", action="store_true", help="upload what is there and finished, then stop")
    w.add_argument("--scan-interval", type=float, default=30, metavar="SECONDS", help=argparse.SUPPRESS)
    w.add_argument("--models", choices=MODELS, default=None,
                   help="as for upload (default: the panel's Models setting, else full)")
    w.add_argument("--recipe", choices=RECIPES, default="full", help="as for upload")
    w.add_argument("--session-name", type=_session_name, metavar="NAME", help="as for upload")
    w.add_argument("--task-package", action="append", default=[], type=_task_package, metavar="MODULE",
                   help="as for upload")
    lg = sub.add_parser("login", help="save the project's two keys and the organization key",
                        description="Asks for the project's Developer Key and Application Key (in its settings in the "
                                    "Cognitive3D dashboard) and an organization API key with the Read role "
                                    "(Organization Settings > Manage API Keys), checks them with Cognitive3D, and "
                                    "keeps them in the OS keyring. Run it again to replace them. Uploads need all "
                                    "three: the organization key reads what Cognitive3D holds, so no session is "
                                    "made twice.")
    lg.add_argument("--org-key", action="store_true",
                    help="only replace the organization API key (Read role)")
    im = sub.add_parser(
        "import", help="import sessions from Cognitive3D back as Isaac files",
        description="Find sessions in Cognitive3D and write them back as the files they came from: each episode is "
                    "copied from its original file when that is found here, else rebuilt from the session. A manifest "
                    "beside the output says what came from where. Needs an organization API key (Read role): asked "
                    "once in a terminal, or c3d-isaac login --org-key, or C3D_ORG_API_KEY. Exit codes: 0 every "
                    "session found was imported, 1 any failed or none was found, 2 bad arguments.")
    im.add_argument("--tag", help="sessions with this tag in Cognitive3D")
    im.add_argument("--sessions", nargs="+", default=[], metavar="ID_OR_LINK",
                    help="Session Replay links or session ids")
    im.add_argument("--where", action="append", default=[], metavar="KEY=VALUE",
                    help="sessions whose property holds this value, e.g. outcome=aborted (repeatable; all must hold)")
    im.add_argument("--out", required=True, metavar="PATH",
                    help="a .hdf5 file for Isaac Lab episodes (Episode Recorder files go in <name>_episode_recorder/ "
                         "beside it), or a folder for both; nothing that exists is overwritten")
    im.add_argument("--from", dest="folders", action="append", default=[], metavar="FOLDER",
                    help="also look for original files here (repeatable; the files this plugin uploaded are known)")
    im.add_argument("--rebuild", action="store_true", help="rebuild every episode, even when its file is here")
    im.add_argument("--json", action="store_true", help="print the result as JSON")
    st = sub.add_parser("status", help="the project, the keys, the folders and what isn't uploaded",
                        description="Where each key comes from, each folder with its counts, and every file that isn't "
                                    "uploaded with why. With a file: its sessions, with Session Replay links.")
    st.add_argument("file", nargs="?")
    sub.add_parser("doctor", help="check the keys, the project, C3D's hosts, the clock, Isaac, the task packages and "
                                  "each folder",
                   description="Each check says what it found and what to do. Exit code 1 when any check fails.")
    ls = sub.add_parser("list", help="list the files the plugin knows, with their status",
                        description="Every file the plugin has seen, newest first: status, episodes, size, task or "
                                    "stage, and path, with the reason when it isn't uploaded.")
    ls.add_argument("folder", nargs="?", help="only files under this folder")
    ls.add_argument("--json", action="store_true", help="print the list as JSON")
    return p


def _signed_in(record, log, what):
    from .account import SignInError, load
    from .c3d import NotSignedIn

    try:
        return load(record).c3d(log=log)
    except (NotSignedIn, SignInError) as e:
        print(f"{what}: failed: {e}", file=sys.stderr)
        return None


def _print_result(res):
    print(f"{res.path.name}: {res.status}" + (f": {res.reason}" if res.reason else "")
          + (f" ({len(res.sessions)} sessions)" if res.sessions else ""))
    for n in res.notes:
        print(f"  note: {n}")


def upload(args):
    from .state import Record, TargetError
    from .uploader import EXIT, Uploader

    if (args.file is None) == (args.folder is None):
        print("c3d-isaac upload: give a file, or --folder", file=sys.stderr)
        return 2
    log = (lambda m: print(m, file=sys.stderr, flush=True)) if args.json else (lambda m: print(m, flush=True))
    record = Record()
    try:
        c3d = _signed_in(record, log, args.file or args.folder)
        if c3d is None:
            return EXIT["failed"]
        up = Uploader(c3d, record, models=args.models, recipe=args.recipe, wait_s=args.wait,
                      session_name=args.session_name or record.setting("session_name"),
                      task_packages=args.task_package or record.setting("task_packages") or (), log=log)
        if args.file:
            results = [up.upload(args.file, resend=args.resend)]
        else:
            results = upload_folder(record, up, args.folder, args.resend)
    except TargetError as e:
        print(f"c3d-isaac upload: {e}", file=sys.stderr)
        return EXIT["failed"]
    finally:
        record.close()
    if args.json:
        out = [r.as_dict() for r in results]
        print(json.dumps(out[0] if args.file else out, indent=2))
    else:
        for res in results:
            _print_result(res)
        if args.folder and not results:
            print(f"{args.folder}: nothing waiting to upload")
    return max((r.exit_code for r in results), default=0)


def upload_folder(record, up, folder, resend=False):
    """Every finished file under the folder that isn't uploaded, failed or skipped."""
    from .watcher import DEFAULT_PATTERN, files_in

    folder = Path(folder).absolute()
    saved = {f["path"]: f for f in record.folders()}
    pattern = saved.get(str(folder), {}).get("pattern", DEFAULT_PATTERN)
    results = []
    for path in files_in(folder, pattern):
        row = record.path_row(path)
        h = row["hash"] if row and row["hash"] else None
        file = record.file(h) if h else None
        if not resend and file and (file["status"] in ("uploaded", "failed", "skipped", "uploading")
                                    or file["hold"] == "removed"):  # taken off the list: by name only
            continue
        results.append(up.upload(path, resend=resend, folder=str(folder)))
    return results


def watch(args):
    import signal
    from datetime import datetime

    from .state import Record, TargetError
    from .uploader import Uploader
    from .watcher import DEFAULT_PATTERN, Watcher

    def log(m):
        print(f"{datetime.now():%H:%M:%S} {m}", flush=True)

    record = Record()
    try:
        if args.remove:
            if not args.folder:
                print("c3d-isaac watch --remove: which folder?", file=sys.stderr)
                return 2
            record.remove_folder(args.folder)
            print(f"{Path(args.folder).absolute()}: no longer watched")
            return 0
        c3d = _signed_in(record, log, "watch")
        if c3d is None:
            return 1
        up = Uploader(c3d, record, models=args.models or record.setting("models", "full"), recipe=args.recipe,
                      session_name=args.session_name or record.setting("session_name"),
                      task_packages=args.task_package or record.setting("task_packages") or (), settle_s=0, log=log)
        w = Watcher(record, up, scan_s=args.scan_interval, log=log)
        if args.folder:
            saved = {f["path"]: f for f in record.folders()}.get(str(Path(args.folder).absolute()), {})
            mode = args.mode or saved.get("mode", "auto")
            pattern = args.pattern or saved.get("pattern", DEFAULT_PATTERN)
            try:
                waiting = w.add(args.folder, mode, pattern)
            except FileNotFoundError as e:
                print(f"c3d-isaac watch: {e}", file=sys.stderr)
                return 1
            log(f"{Path(args.folder).absolute()}: watching {pattern}, {mode}")
            if waiting:
                choice = args.existing
                if choice is None and sys.stdin.isatty():
                    answer = input(f"{len(waiting)} file(s) are already here. Upload them? [y/N] ")
                    choice = "upload" if answer.strip().lower() in ("y", "yes") else "skip"
                if choice == "upload":
                    w.confirm(waiting)
                    log(f"{len(waiting)} file(s) already here: queued")
                else:
                    log(f"{len(waiting)} file(s) already here wait for confirmation: "
                        f"c3d-isaac upload --folder {args.folder}")
        folders = record.folders()
        if not folders:
            print("c3d-isaac watch: no folders yet; add one with c3d-isaac watch <folder>", file=sys.stderr)
            return 1
        for f in folders:
            if f["path"] != str(Path(args.folder or "").absolute()):
                log(f"{f['path']}: watching {f['pattern']}, {f['mode']}")
        signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            w.run(once=args.once)
        except KeyboardInterrupt:
            log("stopped")
        return 0
    except TargetError as e:
        print(f"c3d-isaac watch: {e}", file=sys.stderr)
        return 1
    finally:
        record.close()


def _size(n):
    if n is None:
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def list_files(args):
    from .state import Record

    record = Record()
    try:
        rows = record.listing(args.folder)
    finally:
        record.close()
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print("no files yet" + (f" under {args.folder}" if args.folder else ""))
        return 0
    width = max(len(r["label"]) for r in rows)
    for r in rows:
        episodes = "-" if r["episodes"] is None else f"{r['episodes']} ep"
        print(f"{r['label']:<{width}}  {episodes:>6}  {_size(r['size']):>8}  {r['title'] or '-'}  {r['path']}")
        if r["reason"] and r["status"] != "uploaded":
            print(f"{'':<{width}}  {r['reason']}")
    return 0


def login(args):
    import getpass

    from .account import SignInError
    from .account import login as save
    from .state import Record

    record = Record()
    try:
        if args.org_key:
            return 0 if _ask_org_key(record, getpass.getpass) else 1
        acct = save(record, ask_secret=getpass.getpass)
    except SignInError as e:
        print(f"c3d-isaac login: {e}", file=sys.stderr)
        return 1
    finally:
        record.close()
    print(f"Keys saved for {acct.project_name} (project {acct.project_id}), in the OS keyring: the Developer Key, "
          "the Application Key and the organization key.")
    return 0


def _ask_org_key(record, ask_secret):
    """Asks for the organization key, checks it reads the project, keeps it. -> the Account, or None (said why)."""
    from .account import ORG_KEY_HELP, SignInError, save_org_key

    print(f"Uploads and import read Cognitive3D with {ORG_KEY_HELP}.", file=sys.stderr)
    try:
        acct = save_org_key(record, ask_secret("Organization API key: "))
    except SignInError as e:
        print(f"c3d-isaac: {e}", file=sys.stderr)
        return None
    if acct.project_id is None:
        print("Organization key saved, in the OS keyring. Whether it reads the project is checked once the Developer "
              "Key and the Application Key are saved (c3d-isaac login, then c3d-isaac doctor).", file=sys.stderr)
    else:
        print(f"Organization key saved, in the OS keyring: it reads {acct.project_name or 'the project'} (project "
              f"{acct.project_id}).", file=sys.stderr)
    return acct


def import_sessions(args):
    import getpass

    from . import importer as I
    from .account import ORG_KEY_HELP, SignInError, load
    from .c3d import NotSignedIn, UploadError
    from .importer import find as F, write as W
    from .state import Record

    if not (args.tag or args.sessions or args.where):
        print("c3d-isaac import: say which sessions: --tag, --sessions or --where", file=sys.stderr)
        return 2
    try:
        F.session_ids(args.sessions)
        F.filters(args.tag, args.where)
    except F.FindError as e:
        print(f"c3d-isaac import: {e}", file=sys.stderr)
        return 2
    log = (lambda m: print(m, file=sys.stderr, flush=True)) if args.json else (lambda m: print(m, flush=True))
    record = Record()
    try:
        try:
            acct = load(record)
        except SignInError as e:
            print(f"c3d-isaac import: {e}", file=sys.stderr)
            return 1
        two = acct.missing(reads=False)
        if two:
            print(f"c3d-isaac import: no API keys: run c3d-isaac login, or set {', '.join(two)} (import reads the "
                  "project the Developer Key names)", file=sys.stderr)
            return 1
        if acct.read_key is None:
            if not sys.stdin.isatty():
                print(f"c3d-isaac import: needs {ORG_KEY_HELP}. Save it with c3d-isaac login --org-key, or set "
                      "C3D_ORG_API_KEY", file=sys.stderr)
                return 1
            acct = _ask_org_key(record, getpass.getpass)
            if acct is None:
                return 1
        try:
            report = I.run(acct.c3d(log=log), record, args.out, tag=args.tag, links=args.sessions, where=args.where,
                           folders=args.folders, rebuild=args.rebuild, log=log)
        except W.OutputExists as e:
            print(f"c3d-isaac import: {e}", file=sys.stderr)
            return 1
        except (NotSignedIn, UploadError) as e:
            print(f"c3d-isaac import: {e}", file=sys.stderr)
            return 1
    finally:
        record.close()
    if args.json:
        print(json.dumps({**report.as_dict(), "manifest": report.manifest}, indent=2))
    else:
        _print_import(report)
    return 0 if report.episodes and not report.failed else 1


def _print_import(report):
    for e in report.episodes:
        how = f"{e.how}: {e.why}" if e.why else f"{e.how} from {e.source}" if e.source else e.how
        print(f"{e.session}  {how}")
        print(f"  -> {e.output} ({e.written_as})")
        for n in e.notes:
            print(f"  note: {n}")
    for sid, why in report.skipped:
        print(f"{sid}  skipped: {why}")
    for sid, why in report.failed:
        print(f"{sid}  failed: {why}")
    if report.manifest:
        print(f"Imported {len(report.episodes)}, skipped {len(report.skipped)}, failed {len(report.failed)}. "
              f"Manifest: {report.manifest}")
    elif not report.episodes:
        print(f"Nothing imported (skipped {len(report.skipped)}).")


def status(args):
    from .account import KEY_NAME, SignInError, load, mask, replay_link
    from .state import Record

    record = Record()
    try:
        try:
            acct = load(record)
        except SignInError as e:
            acct = None
            print(f"Keys: {e}")
        if args.file:
            return _file_status(record, acct, args.file, replay_link)
        if acct is not None:
            where = f"{acct.project_name or 'project'} ({acct.project_id})" if acct.project_id else "no project"
            print(f"Project: {where} on {acct.api_host}" + ("" if not acct.missing() else
                                                             f"; missing {', '.join(acct.missing())}"))
            rows = [("developer", acct.dev_key, "developer"), ("application", acct.app_key, "application"),
                    (acct.read_kind or "org", acct.read_key, "read")]
            for kind, value, src in rows:
                shown = f"{mask(value)}, from the {acct.sources.get(src)}" if value else "not set"
                print(f"  {KEY_NAME[kind]:<17} {shown}")
            if not acct.read_key:
                print("  Uploads           stopped: they need the organization key (c3d-isaac login --org-key, or "
                      "C3D_ORG_API_KEY)")
        folders = record.folders()
        print("Folders:" if folders else "Folders: none watched (c3d-isaac watch <folder>)")
        for f in folders:
            counts = {}
            for r in record.listing(f["path"]):
                counts[r["label"]] = counts.get(r["label"], 0) + 1
            summary = ", ".join(f"{n} {k.lower()}" for k, n in sorted(counts.items())) or "no files yet"
            print(f"  {f['path']}  {f['mode']}, {f['pattern']}: {summary}")
        waiting = [r for r in record.listing() if r["status"] != "uploaded"]
        if waiting:
            print("Not uploaded:")
            for r in waiting:
                print(f"  {r['label']:<12} {r['path']}" + (f"\n  {'':<12} {r['reason']}" if r["reason"] else ""))
        return 0
    finally:
        record.close()


def _file_status(record, acct, path, link):
    row = record.path_row(path)
    if row is None or not row["hash"]:
        print(f"{path}: " + (row["note"] if row else "not seen yet (c3d-isaac upload it, or watch its folder)"))
        return 0
    file = record.file(row["hash"]) or {"status": "new"}
    from .state import STATUS_LABEL

    print(f"{path}: {STATUS_LABEL[file['status']]}" + (f": {file.get('reason')}" if file.get("reason") else ""))
    for s in record.sessions_of(row["hash"]):
        url = link(acct.api_host, acct.project_id, s["id"]) if acct and acct.project_id else ""
        print(f"  {s['name']}  {s['id']}" + (f"\n    {url}" if url else ""))
    return 0


def doctor(args):
    from . import doctor as D
    from .state import Record

    record = Record()
    try:
        checks = D.run(record)
    finally:
        record.close()
    print(D.render(checks))
    return D.exit_code(checks)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command is None:
        parser().print_help()
        return 0
    return {"upload": upload, "watch": watch, "list": list_files, "login": login, "status": status,
            "doctor": doctor, "import": import_sessions}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
