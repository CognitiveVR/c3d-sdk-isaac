"""A local stand-in for the C3D routes the uploader and the importer use, in a thread. It keeps every request, and acts
as C3D does where the plugin can tell: scenes and versions, models served through the API, sessions listed by id once
their events part has come (after `list_after` listing calls), the project's session listing filtered by session
properties (the dashboard's filters), the values a session property has (its field values, commonest
first), one session or several by id with the scene versions they visited, each session's stored pose blocks, a
re-sent block overwriting itself (scene version, manifest id, block start, seq), read back as C3D's pose blocks stream,
and its freeform JSON parts merged as C3D merges them. As C3D, it keeps a session's data per scene version: a
re-sent freeform part overwrites the one with its scene version and part number, and one into another version is
another copy. `script` holds replies to give first, per route: {"POST /v0/pose": [(503, b"", {}), ...]}. `faults`
breaks the connection instead, per route, in turn (FAULTS: before C3D acts on the request, or after); `every` answers
every n-th request with a reply of its own, before acting on it: (3, 429, {"Retry-After": "1"})."""
import gzip
import json
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cognitive3d_isaac.pose import parts as P
from cognitive3d_isaac.session import events as E


class Clock:
    """A clock and a sleep that only move when slept on."""

    def __init__(self, on_sleep=None):
        self.t, self.slept, self.on_sleep = 0.0, [], on_sleep

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s
        if self.on_sleep:
            self.on_sleep(s)


# close: the connection closes before C3D acts; reset: an RST, before; after: C3D acts, then the connection closes
# with no reply; half: C3D acts and the reply breaks off halfway; hang: C3D acts and never answers (hang_s)
FAULTS = ("close", "reset", "after", "half", "hang")


class FakeC3D:
    def __init__(self):
        self.requests = []  # (method, path with query, Authorization, body)
        self.script = {}
        self.faults = {}  # route prefix -> [fault, ...], used in turn
        self.every, self.counted = None, 0
        self.hang_s = 2.0
        self.scenes = {}
        self.sessions = {}  # id -> {"properties", "events", "scene", "version" (the first), "visits": [(scene, version)]}
        self.pose = {}  # id -> {(scene version id, manifest id): {(block start, seq): (samples, stored block)}}
        self.extra = 0  # samples C3D holds per object beyond those sent (one more block), as if the id had been used before
        self.cut_streams = 0  # pose blocks answers to break off before their end, first
        self.freeform = []  # the parts held, in the order they first came
        self.cameras = {}  # (session id, camera id, seq) -> the stored camera chunk
        self._freeform_at = {}  # (session id, scene version id, part) -> its index in freeform
        self.list_after, self.listings = 0, 0
        # sign-in: read key -> ("org", organization) or ("project", project); what each organization holds
        self.read_keys = {"o": ("org", 5)}
        self.orgs = {5: [{"id": 719, "name": "Robots"}]}
        self.data_keys = {719: [{"id": 1, "apiKey": "k", "valid": True, "createdAt": 1}]}
        self.dev_keys = {"d": (719, None)}  # developer key -> (its project, C3D's refusal words or None)
        self.tags = {5: [{"id": 1, "title": "test", "isDefault": True}, {"id": 2, "title": "good", "organizationId": 5}]}
        self.check_reads = False  # the session listing refuses a read key that can't read the project (403), as C3D
        self.date = None  # a Date header to answer with, as C3D's clock
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def date_time_string(self, timestamp=None):  # the Date header: C3D's clock, as the test sets it
                return fake.date or super().date_time_string(timestamp)

            def _reply(self, code, body=b"", headers=None):
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _handle(self, method):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                fake.requests.append((method, self.path, self.headers.get("Authorization"), body))
                route = f"{method} {self.path.split('?')[0]}"
                if fake.every:
                    fake.counted += 1
                    n, code, headers = fake.every
                    if fake.counted % n == 0:
                        return self._reply(code, b"", headers)
                for prefix, faults in fake.faults.items():
                    if route.startswith(prefix) and faults:
                        return self._fault(faults.pop(0), method, body)
                for prefix, replies in fake.script.items():
                    if route.startswith(prefix) and replies:
                        code, out, headers = replies.pop(0)
                        return self._reply(code, out, headers)
                code, out, *more = fake.answer(method, self.path, self.headers, body)
                self._reply(code, out, dict(more[0]) if more else {})

            def _fault(self, kind, method, body):
                self.close_connection = True
                if kind == "reset":
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                if kind in ("close", "reset"):
                    return
                code, out, *_ = fake.answer(method, self.path, self.headers, body)
                if kind == "half":
                    out = out or b"x" * 64
                    self.send_response(code)
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out[:len(out) // 2])
                elif kind == "hang":
                    time.sleep(fake.hang_s)

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # -- what was sent

    def posts(self, prefix=""):
        return [(p.split("?")[0], a, b) for m, p, a, b in self.requests if m == "POST" and p.startswith(prefix)]

    def routes(self):
        """The requests in order, as short names: scene, version, model, events, pose, camera, recipe, list, read."""
        out = []
        for m, p, _, _ in self.requests:
            path = p.split("?")[0]
            out.append("read" if m == "GET" else "scene" if path == "/v0/scenes" else "version" if path.startswith("/v0/scenes/")
                       else "model" if path.startswith("/v0/objects/") else "events" if "/capnp/events/" in path
                       else "pose" if path == "/v0/pose" else "camera" if path == "/v0/camera"
                       else "recipe" if "/freeformJson/" in path
                       else "list" if path.endswith("/multiQueries") else "read")
        return out

    def samples(self, sid, version_id=None):
        """{manifest id: pose samples held} for a session, as sent (without `extra`)."""
        out = {}
        for (v, mid), blocks in self.pose.get(sid, {}).items():
            if version_id is None or v == version_id:
                out[mid] = out.get(mid, 0) + sum(n for n, _ in blocks.values())
        return out

    def pose_stream(self, sid, version_id=None):
        """read-stream.md §3: one session's blocks, in the table's order (scene version, block start, manifest, seq)."""
        held = {k: dict(v) for k, v in self.pose.get(sid, {}).items() if version_id is None or k[0] == version_id}
        if self.extra:
            for blocks in held.values():
                start, seq = max(blocks)
                blocks[(start + 1, seq + 1)] = (self.extra, b"")
        rows = sorted((v, start, mid, seq, n, data) for (v, mid), blocks in held.items()
                      for (start, seq), (n, data) in blocks.items())
        out = [b"C3PS\x01\x00\x00\x00"]

        def record(kind, payload):
            out.append(struct.pack("<BI", kind, len(payload)) + payload)

        stamp = sid.split("_")[0]
        record(1, json.dumps({"sessionId": sid, "timestamp": int(stamp) if stamp.isdigit() else 0,
                              "manifest": {mid: {"versionId": v} for v, mid in held}, "sends": []}).encode())
        objects = {}
        for v, start, mid, seq, n, data in rows:
            if (v, mid) not in objects:
                objects[(v, mid)] = len(objects)
                record(2, struct.pack("<Iq", objects[(v, mid)], v) + mid.encode())
            record(3, struct.pack("<IiqiiB", objects[(v, mid)], 0, start, seq, n, 0) + data)
        record(4, struct.pack("<Iq", len(rows), sum(r[4] for r in rows)))
        record(5, struct.pack("<I", 1))
        if self.cut_streams:
            self.cut_streams -= 1
            out.pop()
        return b"".join(out)

    def _listed(self, sid):
        s = self.sessions[sid]
        visits = s.get("visits") or [(s["scene"], s["version"])]
        return {"sessionId": sid, "properties": s["properties"], "friendlyName": s["properties"].get("c3d.sessionname"),
                "sceneVisits": [{"versionId": self._version_id(sc, v), "order": k} for k, (sc, v) in enumerate(visits)]}

    def _matches(self, sid, filters):
        props = self.sessions[sid]["properties"]
        for f in filters:
            assert f["op"] == "eq" and f["field"]["fieldParent"] == "session"
            kind, have = f["field"]["nestedFieldName"], props.get(f["field"]["path"])
            if kind == "booleanSessionProp" and not isinstance(have, bool) or \
                    kind == "numericalSessionProp" and not isinstance(have, (int, float)) or \
                    kind == "textualSessionProp" and not isinstance(have, str) or have != f["value"]:
                return False
        return True

    def _version_id(self, scene_id, number):
        versions = self.scenes.get(scene_id, {}).get("versions", [])
        return versions[number - 1]["id"] if 0 < number <= len(versions) else 0

    # -- C3D's side

    @staticmethod
    def _files(headers, body):
        boundary = headers["Content-Type"].split("boundary=")[1].encode()
        out = {}
        for part in body.split(b"--" + boundary)[1:-1]:
            head, data = part.split(b"\r\n\r\n", 1)
            out[head.split(b'filename="')[1].split(b'"')[0].decode()] = data[:-2]
        return out

    def _reader(self, headers):
        h = headers.get("Authorization") or ""
        key = h[len("APIKEY:ORGANIZATION "):] if h.startswith("APIKEY:ORGANIZATION ") else h
        return self.read_keys.get(key)

    def _can_read(self, headers, project):
        who = self._reader(headers)
        if who is None:
            return False
        kind, ident = who
        return ident == project if kind == "project" else project in {p["id"] for p in self.orgs.get(ident, [])}

    @staticmethod
    def _developer(headers):
        h = headers.get("Authorization") or ""
        return h[len("APIKEY:DEVELOPER "):] if h.startswith("APIKEY:DEVELOPER ") else None

    def _project_name(self, pid):
        return {p["id"]: p["name"] for ps in self.orgs.values() for p in ps}.get(pid)

    def _account(self, raw_path, headers):
        path = raw_path.split("?")[0].split("/")[1:]
        who = self._reader(headers)
        if path == ["v0", "organizations", "apiKeys", "whoami"]:
            return (200, json.dumps({"organizationId": who[1]}).encode()) if who and who[0] == "org" else (401, b"")
        if path == ["v0", "projects", "apiKeys", "whoami"]:
            return (200, json.dumps({"projectId": who[1], "organizationId": 5}).encode()) \
                if who and who[0] == "project" else (401, b"")
        if path[:2] == ["v0", "organizations"] and len(path) == 4 and path[3] == "tags" and path[2].isdigit():
            org = int(path[2])
            if not (who and who == ("org", org)):
                return 403, b""
            return 200, json.dumps(self.tags.get(org, [])).encode()
        if path[:2] == ["v0", "organizations"] and len(path) == 3:
            org = int(path[2])
            if not (who and who == ("org", org)):
                return 403, b""
            return 200, json.dumps({"id": org, "name": "Org", "projects": self.orgs.get(org, [])}).encode()
        if path[:2] == ["v0", "projects"] and len(path) in (3, 5) and path[2].isdigit():
            pid = int(path[2])
            if not self._can_read(headers, pid):
                return 403, b""
            if len(path) == 3:
                names = {p["id"]: p["name"] for ps in self.orgs.values() for p in ps}
                return 200, json.dumps({"id": pid, "name": names.get(pid, f"project {pid}")}).encode()
            if path[3:] == ["apiKeys", "data"]:
                return 200, json.dumps(self.data_keys.get(pid, [])).encode()
        if path == ["v0", "subscriptions"]:  # the data host: a developer key's project
            key = self._developer(headers)
            if key not in self.dev_keys:
                return 401, b"Nonexistent API key."
            project, refusal = self.dev_keys[key]
            if refusal:
                return 401, refusal.encode()
            return 200, json.dumps({"projectId": project, "projectName": self._project_name(project),
                                    "organizationId": 5, "subscriptions": []}).encode()
        if path == ["v0", "applicationKey"]:  # the data host: a developer key's project's application key
            h = headers.get("Authorization") or ""
            key = h[len("APIKEY:DEVELOPER "):] if h.startswith("APIKEY:DEVELOPER ") else None
            if key not in self.dev_keys or self.dev_keys[key][1]:
                return 401, b""
            valid = [k for k in self.data_keys.get(self.dev_keys[key][0], []) if k.get("valid")]
            if not valid:
                return 404, b""
            return 200, json.dumps(max(valid, key=lambda k: k.get("createdAt") or 0)).encode()
        if path == ["v0", "apiKeys", "verify"]:
            h = headers.get("Authorization") or ""
            key = h[len("APIKEY:DEVELOPER "):] if h.startswith("APIKEY:DEVELOPER ") else None
            if key not in self.dev_keys:
                return 401, b"Nonexistent API key."
            project, refusal = self.dev_keys[key]
            if refusal:
                return 401, refusal.encode()
            want = raw_path.split("projectId=")[1] if "projectId=" in raw_path else None
            return (200, b"") if want is None or int(want) == project else (401, b"No project access.")
        return None

    def answer(self, method, raw_path, headers, body):
        path = raw_path.split("?")[0].split("/")[1:]
        if method == "GET" and path[-1] != "scenes" and path[:2] != ["v0", "versions"]:
            got = self._account(raw_path, headers)
            if got is not None:
                return got
        version = int(raw_path.split("version=")[1]) if "version=" in raw_path else None
        if method == "POST" and path[:2] == ["v0", "scenes"]:
            files = self._files(headers, body)
            if len(path) == 2:
                sid = f"scene-{len(self.scenes) + 1}"
                self.scenes[sid] = {"id": sid, "versions": []}
            else:
                sid = path[2]
            s = self.scenes[sid]
            s["sceneName"] = json.loads(files["settings.json"])["sceneName"]
            k = len(s["versions"]) + 1
            # each version's files gzipped, as C3D keeps them, served back through GET /v0/versions/<id>/files/
            s["versions"].append({"id": 1000 * len(self.scenes) + k, "versionNumber": k,
                                  "files": {f"scene/{f}": gzip.compress(d, mtime=0) for f, d in files.items()}})
            return 201, json.dumps(sid).encode() if len(path) == 2 else b""
        if method == "POST" and path[:2] == ["v0", "objects"]:
            v = self.scenes[path[2]]["versions"][version - 1]
            v["files"].update({f"objects/{path[3]}/{f}": gzip.compress(d, mtime=0)
                               for f, d in self._files(headers, body).items()})
            return 200, b""
        if method == "GET" and path[-1] == "scenes":
            if path == ["v0", "scenes"]:  # the data host, for a developer key: its project's scenes
                key = self._developer(headers)
                if key is None or key in self.dev_keys and self.dev_keys[key][1]:
                    return 401, b""
                project = self.dev_keys.get(key, (719, None))[0]
            else:
                project = int(path[2])
            return 200, json.dumps([{"id": s["id"], "sceneName": s["sceneName"], "projectId": project,
                                     "versions": [{"id": v["id"], "versionNumber": v["versionNumber"]}
                                                  for v in s["versions"]]} for s in self.scenes.values()]).encode()
        if method == "GET" and path[:2] == ["v0", "versions"]:
            vid, rest = raw_path.split("/versions/")[1].split("/files/")
            held = next((v["files"][rest] for s in self.scenes.values() for v in s["versions"]
                         if str(v["id"]) == vid and rest in v["files"]), None)
            return (200, held) if held is not None else (404, b"")
        if path[:3] == ["v0", "capnp", "events"]:
            problem = E.problem(body)
            if problem:
                return 400, problem.encode()
            msg = E.schema().EventsPayload.from_bytes_packed(body)
            sid = msg.header.sessionId
            s = self.sessions.setdefault(sid, {"properties": {}, "events": [], "scene": path[3], "version": version,
                                                "visits": []})
            if (path[3], version) not in s.setdefault("visits", []):
                s["visits"].append((path[3], version))
            for p in msg.header.properties:
                s["properties"].setdefault(p.key, getattr(p, p.which()))  # C3D keeps a re-sent session's first values
            s["events"] += [e.name for e in msg.events if e.name not in s["events"]]
            return 200, b""
        if path == ["v0", "pose"]:
            try:
                msg = P.schema().PosePayload.from_bytes_packed(body)
            except Exception:
                return 400, b"malformed payload"
            objs = self.pose.setdefault(msg.sessionId, {})
            vid = self._version_id(msg.sceneId, msg.sceneVersion)
            for b in msg.blocks:
                objs.setdefault((vid, b.manifestId), {})[(b.startUs, b.seq)] = (b.sampleCount, bytes(b.data))
            return 200, b""
        if path == ["v0", "camera"]:  # camera format 2.0, checked as the gateway checks it
            from cognitive3d_isaac.session import camera as CAM

            problem = CAM.problem(body)
            if problem:
                return 400, problem.encode()
            msg = CAM.schema().CameraPayload.from_bytes_packed(body)
            self.cameras[(msg.sessionId, msg.cameraId, msg.seq)] = body  # a resend replaces, as C3D keeps one per seq
            return 200, b""
        if path[:2] == ["v0", "freeformJson"]:
            doc = json.loads(body)
            key = (doc.get("sessionid"), self._version_id(path[2], version), doc.get("part"))
            if key in self._freeform_at:
                self.freeform[self._freeform_at[key]] = doc
            else:
                self._freeform_at[key] = len(self.freeform)
                self.freeform.append(doc)
            return 200, b""
        if path[-1] == "multiQueries":
            self.listings += 1
            q = json.loads(body)
            listed = self.listings > self.list_after
            return 200, json.dumps({i: ({"sessionId": i, "sceneId": self.sessions[i]["scene"],
                                         "properties": self.sessions[i]["properties"],
                                         "events": [{"name": n} for n in self.sessions[i]["events"]]}
                                        if listed and i in self.sessions else None)
                                    for i in q["sdkSessionIds"]}).encode()
        if path[-1] == "paginatedListQueries":
            q = json.loads(body)
            if self.check_reads and not self._can_read(headers, int(q["entityFilters"]["projectId"])):
                return 403, b"Forbidden"
            rows = [self._listed(i) for i in self.sessions if self._matches(i, q.get("sessionFilters") or [])]
            page, limit = int(q.get("page", 0)), int(q.get("limit", 10))
            return 200, json.dumps({"results": rows[page * limit:(page + 1) * limit], "count": len(rows),
                                    "pages": -(-len(rows) // limit), "currentPage": page}).encode()
        if path[-1] == "slicerFieldValuesQueries":
            q = json.loads(body)
            if self.check_reads and not self._can_read(headers, int(q["entityFilters"]["projectId"])):
                return 403, b"Forbidden"
            prop, counts = q["field"]["path"], {}
            for s in self.sessions.values():
                v = s["properties"].get(prop)
                if isinstance(v, str):
                    counts[v] = counts.get(v, 0) + 1
            ranked = sorted(counts, key=lambda v: (-counts[v], v))
            return 200, json.dumps(ranked[:int(q.get("maxTerms", 256))]).encode()
        if path[-1] == "multiProjectSessionQueries":
            q = json.loads(body)
            return 200, json.dumps({i: self._listed(i) for i in q["sdkSessionIds"] if i in self.sessions}).encode()
        if path[-1] == "singleProjectSessionQueries":
            sid = json.loads(body)["sessionId"]
            if sid not in self.sessions:
                return 404, b"Session not found."
            return 200, json.dumps(self._listed(sid)).encode()
        if path[-1] == "jsonRequests":
            sid, kind = path[-2], json.loads(body)["jsonType"]
            if kind != "FREEFORM_JSON":
                return 404, b""
            from cognitive3d_isaac.session.recipe import merge

            parts = [d for d in self.freeform if d.get("sessionid") == sid]
            return (200, json.dumps(merge(parts)).encode()) if parts else (404, b"")
        if path[-1] == "multiplayerPoseBlocks":
            q = json.loads(body)
            ids = q.get("sessionIds") or []
            if len(ids) != 1:
                return 400, b"sessionIds must contain one session id."
            return 200, self.pose_stream(ids[0], q.get("sceneVersionId")), {"Content-Type": "application/octet-stream"}
        return 404, b""
