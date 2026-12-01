# Wire schemas

Unmodified copies of Cognitive3D's ingest gateway Cap'n Proto contracts, which public SDKs carry:

| File | What |
|---|---|
| `pose_payload.capnp` | `POST /v0/pose`: one upload of pose blocks and manifests |
| `session_payload.capnp` | `POST /v0/capnp/events/{sceneId}` (`EventsPayload`) and the other session routes |
| `camera_payload.capnp` | `POST /v0/camera`: one camera chunk, camera format 2.0 (H.264 with each frame's time and pose) |
| `common_payload.capnp` | the `Pose` the camera schema imports |
| `java.capnp` | imported by the schemas; annotations only |

`/capnp/c++.capnp` comes with pycapnp. Update these only from the gateway's copies, never by hand.
