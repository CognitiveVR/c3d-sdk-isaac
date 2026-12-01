"""C3D's routes, all through one retry rule. The keys come from account.py: the Developer Key for scenes and models
(and the project's scene list), the Application Key for session data (events, pose, camera chunks, freeform JSON), and the
organization key (or a project key in the environment) for reading C3D: what it holds of a file before an upload
(known.py), the upload readback, and import.

Retries: network errors, 408, 429 and 5xx (500, 502, 503, 504) go again with the same body, after 2 s doubling to
60 s with jitter, or after a 429's Retry-After (at most 5 min). After 10 min in all, TryLater: the file waits for the
next try. 401 and 403: KeyRejected. Any other 4xx: C3DRefused with C3D's own words, which fails the file.

Sending a request again is safe for session data and models: C3D keeps them by session, scene version and time, part
or file name, so a second copy overwrites the first. Making a scene or a scene version is not: when the reply to one
is lost (the connection broke after C3D acted, or timed out), C3D is asked whether it was made before it's sent again.
"""
import email.utils
import http.client
import json
import random
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

RETRY = (408, 429, 500, 502, 503, 504)


class UploadError(Exception):
    def __init__(self, msg, status=None):
        super().__init__(msg)
        self.status = status


class NotSignedIn(UploadError):
    pass


class C3DRefused(UploadError):
    """C3D said no (a 4xx): the file fails with C3D's reason."""


class KeyRejected(C3DRefused):
    pass


class TryLater(UploadError):
    """C3D or the network still failing after the retry budget: the file is tried again later, not failed."""


def _org_header(key):
    return key if key.startswith(("orgkey-", "projectkey-")) else f"APIKEY:ORGANIZATION {key}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


class C3D:
    """developer_key: scenes and models; data_key: session data; api_key: reads (the uploader refuses to go without
    one; the account checks can make a client without it)."""

    def __init__(self, ingest_url, api_url, project_id, developer_key, api_key=None, data_key=None, *, timeout=600,
                 budget_s=600, first_s=2, cap_s=60, retry_after_cap_s=300, sleep=time.sleep, clock=time.monotonic,
                 rand=random.random, log=None):
        self.ingest, self.api = ingest_url.rstrip("/"), api_url.rstrip("/")
        self.project, self.timeout = int(project_id), timeout
        self._dev = {"Authorization": f"APIKEY:DEVELOPER {developer_key}"}
        self._read = {"Authorization": _org_header(api_key)} if api_key else None
        self._data = {"Authorization": f"APIKEY:DATA {data_key}"} if data_key else None
        self.budget_s, self.first_s, self.cap_s, self.retry_after_cap_s = budget_s, first_s, cap_s, retry_after_cap_s
        self.sleep, self.clock, self.rand, self.log = sleep, clock, rand, log or (lambda m: None)

    # -- the retry rule

    def _route(self, method, url):
        return f"{method} {url.split('?')[0].replace(self.ingest, '').replace(self.api, '')}"

    def _retry_after(self, value):
        if not value:
            return None
        try:
            s = float(value)
        except ValueError:
            try:
                s = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError):
                return None
        return min(self.retry_after_cap_s, max(0.0, s))

    def _send(self, method, url, headers, body=None, content_type=None, redirects=True, allow=(), landed=None):
        """-> (status, body). Raises C3DRefused, KeyRejected or TryLater as the module docstring says. landed: for a
        request not safe to send twice, asked after a failure whether it took effect anyway: what to return as the
        body when it did, else None."""
        h = dict(headers)
        if content_type:
            h["Content-Type"] = content_type
        route, start, attempt = self._route(method, url), self.clock(), 0
        opener = urllib.request.build_opener() if redirects else urllib.request.build_opener(_NoRedirect)
        while True:
            wait = None
            try:
                with opener.open(urllib.request.Request(url, data=body, method=method, headers=h),
                                 timeout=self.timeout) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                if (not redirects and 300 <= e.code < 400) or e.code in allow:
                    return e.code, b""
                text = e.read()[:400].decode(errors="replace").strip()
                why = f"{route}: HTTP {e.code}" + (f": {text}" if text else "")
                if e.code in (401, 403):
                    raise KeyRejected(f"{why} (the key was rejected)", e.code) from None
                if e.code not in RETRY:
                    raise C3DRefused(why, e.code) from None
                if e.code == 429:
                    wait = self._retry_after(e.headers.get("Retry-After"))
                status = e.code
            except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
                why, status = f"{route}: {getattr(e, 'reason', None) or e}", None
            if landed is not None and status != 429:
                try:
                    got = landed()
                except UploadError:
                    got = None
                if got is not None:
                    self.log(f"{route}: the reply was lost, but Cognitive3D had acted on it")
                    return 200, got
            if wait is None:
                wait = min(self.cap_s, self.first_s * 2 ** attempt) * (0.5 + 0.5 * self.rand())
            if self.clock() - start + wait > self.budget_s:
                raise TryLater(f"{why} (still failing after {attempt + 1} tries)", status)
            self.log(f"retrying in {wait:.0f} s: {why}")
            self.sleep(wait)
            attempt += 1

    # -- scenes and models (developer key)

    @staticmethod
    def _multipart(paths):
        boundary = uuid.uuid4().hex
        chunks = []
        for p in map(Path, paths):
            chunks += [f"--{boundary}\r\n".encode(),
                       f'Content-Disposition: form-data; name="{p.name}"; filename="{p.name}"\r\n'.encode(),
                       b"Content-Type: application/octet-stream\r\n\r\n", p.read_bytes(), b"\r\n"]
        chunks.append(f"--{boundary}--\r\n".encode())
        return b"".join(chunks), f"multipart/form-data; boundary={boundary}"

    def create_scene(self, paths, name=None):
        """POST /v0/scenes -> the new scene's id (version 1). name: the scene's name, which no scene of the project
        has yet; after a lost reply, a scene that has it now is this one."""
        body, ct = self._multipart(paths)
        landed = None
        if name is not None:
            def landed():
                sid = self.find_scene(name)
                return sid.encode() if sid else None
        _, out = self._send("POST", f"{self.ingest}/v0/scenes", self._dev, body, ct, landed=landed)
        return out.decode().strip().strip('"')

    def new_version(self, scene_id, paths):
        """POST /v0/scenes/<id>: a new version from these files (201, no body). After a lost reply, a scene with more
        versions than before has it."""
        body, ct = self._multipart(paths)
        before = self.scene(scene_id)
        had = len(before["versions"]) if before else None

        def landed():
            now = self.scene(scene_id) if had is not None else None
            return b"" if now and len(now["versions"]) > had else None

        self._send("POST", f"{self.ingest}/v0/scenes/{scene_id}", self._dev, body, ct, landed=landed)

    def upload_model(self, scene_id, version, mesh, paths):
        """POST /v0/objects/<scene>/<mesh>?version=: a model's files (Session Replay loads <mesh>/<mesh>.gltf)."""
        body, ct = self._multipart(paths)
        self._send("POST", f"{self.ingest}/v0/objects/{scene_id}/{mesh}?version={int(version)}", self._dev, body, ct)

    # -- session data (data key)

    def _data_key(self):
        if self._data is None:
            raise NotSignedIn("no API keys: no application key")
        return self._data

    def send_events(self, scene_id, version, body):
        """POST /v0/capnp/events/<scene>?version=: one packed EventsPayload."""
        self._send("POST", f"{self.ingest}/v0/capnp/events/{scene_id}?version={int(version)}", self._data_key(), body,
                   "application/octet-stream")

    def send_pose(self, body):
        """POST /v0/pose: one packed PosePayload (its header names the scene and version)."""
        self._send("POST", f"{self.ingest}/v0/pose", self._data_key(), body, "application/octet-stream")

    def send_camera(self, body):
        """POST /v0/camera: one packed CameraPayload, camera format 2.0 (its header names the scene and version)."""
        self._send("POST", f"{self.ingest}/v0/camera", self._data_key(), body, "application/octet-stream")

    def send_freeform(self, scene_id, version, doc):
        """POST /v0/freeformJson/<scene>?version=: one freeform JSON part."""
        self._send("POST", f"{self.ingest}/v0/freeformJson/{scene_id}?version={int(version)}", self._data_key(),
                   json.dumps(doc).encode(), "application/json")

    # -- the project's scenes (developer key, on the data host)

    def scenes(self):
        _, out = self._send("GET", f"{self.ingest}/v0/scenes", self._dev)
        return [s for s in json.loads(out) if s.get("projectId", self.project) == self.project]

    def scene(self, scene_id):
        return next((s for s in self.scenes() if s["id"] == scene_id), None)

    def find_scene(self, name):
        return next((s["id"] for s in self.scenes() if (s.get("sceneName") or s.get("name")) == name), None)

    def latest_version(self, scene_id):
        """-> (version number, version id) of the scene's newest version."""
        s = self.scene(scene_id)
        if s is None:
            raise UploadError(f"scene {scene_id} isn't in project {self.project}")
        v = max(s["versions"], key=lambda v: int(v["versionNumber"]))
        return int(v["versionNumber"]), v["id"]

    # -- the readback (an organization or project key)

    @property
    def can_read(self):
        return self._read is not None

    def _reads(self):
        if self._read is None:
            raise NotSignedIn("no organization or project API key: C3D's session listing can't be read")
        return self._read

    def served(self, version_id, path):
        """HTTP status of a stored file read through the API as Session Replay reads it (never the CDN route here)."""
        status, _ = self._send("GET", f"{self.api}/v0/versions/{version_id}/files/{path}", self._reads(), redirects=False,
                               allow=(404,))
        return status

    def version_file(self, version_id, path):
        """A version's stored file through the API, as C3D keeps it (gzipped), or None when it has none."""
        status, out = self._send("GET", f"{self.api}/v0/versions/{version_id}/files/{path}", self._reads(),
                                 redirects=False, allow=(404,))
        return out if status == 200 else None

    def sessions_by_id(self, scene_id, version_id, ids, chunk=50):
        """POST /v0/datasets/sessions/multiQueries -> {session id: its listing, or None while C3D doesn't list it}."""
        out = {}
        ids = list(ids)
        for k in range(0, len(ids), chunk):
            body = json.dumps({"projectId": self.project, "sceneId": scene_id, "versionId": int(version_id),
                               "sdkSessionIds": ids[k:k + chunk]}).encode()
            _, raw = self._send("POST", f"{self.api}/v0/datasets/sessions/multiQueries", self._reads(), body,
                                "application/json")
            got = json.loads(raw) or {}
            out.update({i: got.get(i) for i in ids[k:k + chunk]})
        return out

    def pose_blocks(self, session_id, version_id=None):
        """POST /v0/projects/<project>/multiplayerPoseBlocks: a session's stored pose blocks as Session Replay reads them
        (a binary stream, pose/stream.py), only scene version `version_id`'s when given. One session per request."""
        body = {"sessionIds": [session_id]}
        if version_id is not None:
            body["sceneVersionId"] = int(version_id)
        _, raw = self._send("POST", f"{self.api}/v0/projects/{self.project}/multiplayerPoseBlocks", self._reads(),
                            json.dumps(body).encode(), "application/json")
        return raw

    def listing(self, filters, page=0, limit=100):
        """POST /v0/datasets/sessions/paginatedListQueries: one page of the project's sessions that match `filters`
        (the dashboard's session filters) -> {results, pages, count, currentPage}."""
        body = json.dumps({"entityFilters": {"projectId": self.project}, "sessionType": "project", "page": int(page),
                           "limit": int(limit), "sessionFilters": list(filters)}).encode()
        _, raw = self._send("POST", f"{self.api}/v0/datasets/sessions/paginatedListQueries", self._reads(), body,
                            "application/json")
        return json.loads(raw)

    def field_values(self, prop, max_terms=10_000):
        """POST /v0/datasets/sessions/slicerFieldValuesQueries: the values a textual session property has in the
        project, commonest first, at most `max_terms`. -> [values]."""
        body = json.dumps({"sessionType": "project", "entityFilters": {"projectId": self.project},
                           "maxTerms": int(max_terms),
                           "field": {"unnestedFieldName": "textualSessionProp", "path": prop}}).encode()
        _, raw = self._send("POST", f"{self.api}/v0/datasets/sessions/slicerFieldValuesQueries", self._reads(), body,
                            "application/json")
        return json.loads(raw) or []

    def sessions_where(self, prop, value, limit=100):
        """Every session in the project whose textual property `prop` is `value`, all pages of the listing."""
        f = {"field": {"fieldParent": "session", "nestedFieldName": "textualSessionProp", "path": prop}, "op": "eq",
             "value": value}
        out, page = [], 0
        while True:
            got = self.listing([f], page=page, limit=limit)
            out += got.get("results") or []
            page += 1
            if page >= (got.get("pages") or 0):
                return out

    def project_sessions(self, ids, chunk=50):
        """POST /v0/datasets/sessions/multiProjectSessionQueries -> {session id: the session (properties, sceneVisits,
        ...)}; a session C3D doesn't have is left out."""
        out, ids = {}, list(ids)
        for k in range(0, len(ids), chunk):
            body = json.dumps({"projectId": self.project, "sdkSessionIds": ids[k:k + chunk]}).encode()
            _, raw = self._send("POST", f"{self.api}/v0/datasets/sessions/multiProjectSessionQueries", self._reads(),
                                body, "application/json")
            out.update({i: s for i, s in (json.loads(raw) or {}).items() if s})
        return out

    def project_session(self, session_id):
        """POST /v0/datasets/sessions/singleProjectSessionQueries -> the session (properties, sceneVisits, ...), or
        None when C3D has no such session in the project."""
        body = json.dumps({"projectId": self.project, "sessionId": session_id}).encode()
        status, raw = self._send("POST", f"{self.api}/v0/datasets/sessions/singleProjectSessionQueries", self._reads(),
                                 body, "application/json", allow=(404,))
        return None if status == 404 or not raw else json.loads(raw)

    def json_request(self, session_id, kind):
        """A session's stored stream (POSE, EVENTS, FREEFORM_JSON, ...) as JSON, or None when C3D has none yet."""
        body = json.dumps({"jsonType": kind, "sessionRelativeTimestamps": False,
                           "convertMillisToSeconds": False}).encode()
        status, raw = self._send("POST", f"{self.api}/v0/projects/{self.project}/sessions/{session_id}/jsonRequests",
                                 self._reads(), body, "application/json", allow=(404,))
        return None if status == 404 or not raw else json.loads(raw)
