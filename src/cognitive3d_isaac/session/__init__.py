"""A recording's episodes as C3D sessions: ids, times, properties, the events part, the pose parts and the
replay recipe. Sending them is the uploader's.

    from cognitive3d_isaac.session.build import layout, sessions

  events.py  the events part (Cap'n Proto EventsPayload) and the gateway's rules for it, checked before sending
  wire.py    Isaac's frame to the pose wire's
  recipe.py  the replay recipe as freeform JSON parts
  build.py   one episode -> its session(s)

Imports nothing, like models/: nothing here may load USD before Isaac Sim starts.
"""
