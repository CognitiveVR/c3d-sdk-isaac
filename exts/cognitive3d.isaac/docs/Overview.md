# Cognitive3D

Uploads finished recordings to Cognitive3D as robot sessions, one per episode however long, with a Session Replay
link for each:

- Isaac Sim's Episode Recorder files (HDF5 plus the stage snapshot), and
- Isaac Lab recorder datasets (HDF5).

**Install.** Isaac Sim 6.2 on Linux x86_64 or Windows x86_64 (with Isaac Lab 3.0.0 for Isaac Lab datasets). The
extension is in NVIDIA's community registry, which Isaac Sim 6.x doesn't list by default: add it once in
**Window > Extensions > ☰ > Settings > Extension Registries**, as `kit/community` at
`https://dw290v42wisod.cloudfront.net/exts/kit/community`. Then search **Cognitive3D** under Third Party, **Install** it
and turn on **Autoload**. Uploads need a Cognitive3D organization with API access: an organization Admin makes the
organization key.

Open it from **Window > Cognitive3D**, or the **Cognitive3D** menu in the top bar (which also opens the Cognitive3D
dashboard): it docks down the left side of Isaac Sim. Turn on **Autoload** in Window >
Extensions to keep it running: uploads go on whether or not the window is open.

It lists your recordings under **Scenes (N)**, the scene with the newest file first:

- **A scene** is an Isaac Lab task, or an Episode Recorder stage folder (folders with the same name are one scene, as in
  Cognitive3D). Its header has how many files it has, **ⓘ** (its version in Cognitive3D, its models, how many files
  and sessions it has and its last upload) and a **View** drop-down: **View in Cognitive3D** (its page in the
  dashboard) and, for Episode Recorder, **View in Isaac Sim** (its stage snapshot; Isaac Sim asks first about unsaved
  changes).
- **Under it, each file**, by its path in its folder, with how many episodes it has, an **Upload** or **Retry** icon
  when one applies and a status icon; open a file for its episodes, one session each, with **▶** (Replay in C3D
  Session Replay) and a status icon of its own.
- **Status icons**, as Dropbox's: ✔ green, uploaded (Cognitive3D lists it, with all its samples); ⟳ blue, uploading
  (being sent); ☁ blue, processing in Cognitive3D (sent; Cognitive3D lists a session 1 to 2 minutes after it's sent);
  🕒 grey, queued (waiting for the episodes before it, or for its scene's models); ⊖ grey, not uploading until you
  press Upload; ✖ red, failed (its tooltip says why). A file's icon sums up its episodes'. They change as each episode
  goes up, within a second. While a scene's models are built, then sent, its header shows ⚙ or ⟳ with how far they
  are.
- Files still being written, or not looked at yet, are under **Not read yet**. Other `.hdf5` files in a folder aren't
  listed.
- **Search**, at the right end of the Scenes header, narrows the list as you type, whatever the case: a scene whose
  name matches shows with all its files; otherwise a file whose path matches, with all its episodes; otherwise the
  episodes whose name matches, under their file. While you search, everything shown is open and the header says how
  many scenes show (**Scenes (2 of 5)**); clear the field to get the list back as you left it.
- After a switch to another project or server, it shows what that one holds. Files sent to the old one that it doesn't
  hold wait for one question: **Upload them** or **Leave them**.

**Settings** sit at the foot of the panel, folded once the keys and a folder are in (open until then). Each item's ⓘ
says what it is:

- **API keys:** the project's **Developer Key** and **Application Key** (Organization Settings > Projects > **...** on
  the project > **Manage Keys** in the Cognitive3D dashboard), and an **organization key** with the Read role
  (Organization Settings > Manage API Keys). One **Save** checks the keys you changed with Cognitive3D and keeps them
  in the OS keyring; the organization key can be saved first, on its own. Each field then shows its saved key, hidden:
  the eye beside it shows it, and the icon after it says whether that key is valid, invalid (its tooltip says why), or
  missing. A key set by an environment variable shows read-only.
- **Folders:** each with its mode, and a copy button beside its path (to paste into Episode Recorder's
  **Output Dir**, say). `auto` uploads every finished file; `manual` waits for Upload. Files already in a
  folder when you add it wait for one confirmation.
- **Uploads:** **Models** (`full`, NVIDIA's converters; `boxes`, a box per body; or `off`), **Session name** (the
  name each uploaded session gets, at most 128 bytes; empty, each session's id) and **Task packages** (your own
  Isaac Lab tasks are found by themselves; list a module here, e.g. `my_tasks`, only for a task whose id its code
  builds at run time), set by **Apply**. `c3d-isaac upload` and `watch` use them too, or `--session-name` and
  `--task-package` for one run.
- **Server:** folded: Cognitive3D's own, `api.cognitive3d.com`. Don't change it unless Cognitive3D asks you to;
  **Edit** says why. The data host, where uploads go, follows it (`api.` becomes `data.`). Keys, uploads and Session
  Replay links belong to a server, so another one needs its own keys, and switching back finds the earlier ones.
  `c3d-isaac` uses the same server.
- **Check:** the keys, the project, the connection to C3D, the clock, Isaac Sim, each task package and each folder,
  each with what to do.

**Troubleshooting**

- **Standalone Isaac Sim closes a few seconds after it starts, on Linux.** Isaac Sim's log has `undefined symbol:
  cudaGetDriverEntryPointByVersion, version libcudart.so.12`. This happens before any extension runs. The machine has
  an older CUDA runtime installed system-wide (Ubuntu's `libcudart12` package, in `/usr/lib/x86_64-linux-gnu`), and
  the PyTorch that Isaac Sim ships loads it instead of Isaac Sim's own. Start Isaac Sim with its own CUDA runtime
  first, from your Isaac Sim folder:
  `LD_LIBRARY_PATH=$(echo $PWD/extscache/omni.gpu_foundation-*/bin/deps) ./isaac-sim.sh` (the same for `python.sh`).
  Or remove the older runtime, if nothing else on the machine needs it.
- **The robot walks on nothing in Session Replay.** Its session opens with an `isaac.terrain_unavailable` event whose
  `reason` says why. Isaac Lab's file names the task but doesn't hold its generated terrain, so the plugin builds the
  terrain again from the task's registered config. It can when that config sets the env's own `seed` (Isaac Lab draws
  the heights of rough and boxes tiles from it), gives the terrain generator a `seed`, sets `use_terrain_origins=False`
  on the terrain, and the run had one env. Put the first three in your own task's config and record with that task:
  settings given on the command line when recording aren't in the file.

Your files are only read, never moved, changed or deleted. The same uploader is the `c3d-isaac` command (`pip install`
the wheel on each [release](https://github.com/CognitiveVR/c3d-sdk-isaac/releases) into Isaac Lab's Python): it shares
the panel's record, so a file goes up once whichever of them sends it.

Help: [Discord](https://discord.gg/x38sNUdDRH) or support@cognitive3d.com.
