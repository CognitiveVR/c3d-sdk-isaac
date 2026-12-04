# Changelog

## [0.1.1] - 2026-12-03

- The Cognitive3D logo as the extension's icon and preview, and a one-line description.

## [0.1.0] - 2026-11-30

The first release, for Isaac Sim 6.2 (and Isaac Lab 3.0.0 for Isaac Lab datasets) on Linux x86_64 and Windows x86_64.

- **Uploads** Isaac Sim Episode Recorder files and Isaac Lab recorder datasets to Cognitive3D from the folders you
  choose, one robot session per episode however long, with a Session Replay link for each. `auto` folders upload every
  finished file; `manual` ones wait for Upload. Your files are only read.
- **Models** for each scene and robot, built in Isaac Sim with NVIDIA's Asset Converter and URDF exporter, keeping
  their USD colours, normals and textures; or a box per body.
- **Camera images** in Isaac Lab files (a camera's colour images among the policy's observations) go up as H.264
  video, encoded by NVIDIA's video encoder in Isaac Sim, in an Isaac Sim of its own with no window.
- **Window > Cognitive3D:** recordings listed by scene, file and episode with each one's upload status, search, and
  Settings for the keys, folders, models, session name, task packages and server, with a Check of each.
- **The `c3d-isaac` command** (`pip install` the release's wheel): `login`, `upload`, `watch`, `status`, `doctor` and
  `import`, sharing the panel's record, so a file goes up once whichever of them sends it.
- **Import:** `c3d-isaac import` writes sessions picked in Cognitive3D back as the files they came from: the original
  episode when it's found here, otherwise rebuilt from Cognitive3D. A rebuilt Isaac Lab episode has every dataset
  Cognitive3D holds exact but its poses: root poses within 0.05 mm and 0.0115°, joint positions worked back from them
  within 0.001 (radians or metres). Its camera images aren't rebuilt, nor its velocities when it went up with
  `--recipe basic`.
- **Nothing sent twice:** a file renamed, moved, sent again or cut off part-way keeps its sessions. Another computer
  finds them too once Cognitive3D lists them, 1-2 minutes after they're sent: a file two computers start within that
  window goes up from both.
