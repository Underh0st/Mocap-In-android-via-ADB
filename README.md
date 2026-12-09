# MoCap ADB

Full-body motion capture from the camera of an Android phone connected over USB, or from a video clip.
Everything runs locally on the CPU, with no external services.

![Web panel processing a video clip](docs/img/panel_clip.jpg)

- Body (33 MediaPipe BlazePose landmarks), fingers (21 landmarks per hand) and head with 52 ARKit expressions.
- Retargeting to any humanoid rig (Mixamo, Rigify, Unreal, VRM, Unity Humanoid) in T-pose or A-pose.
- Web panel with a 3D preview (three.js), recording and take playback.
- Exports BVH, FBX (when Blender is installed) and Unity clips (Humanoid or Generic `.anim`).
- Blender add-on and Unity package to receive the capture live.
- Runs on Windows and Linux.

```
phone / video ─► capture ─► segmentation ─► pose + hands + face ─► enhancer ─► retarget ─► web panel
                                                                                         ├► Blender (UDP)
                                                                                         └► Unity (UDP)
```

## Requirements

- Python 3.10 or newer (tested with 3.11 on Windows 11 and 3.14 on Ubuntu 26.04).
- For the phone camera: `adb` and Android 12 or newer.
- Optional: Blender 3.6+ for FBX export, Unity 2021.3+ for the Unity package.

## Installation

### Windows

Use a short path (for example `C:\mocap`); with very long paths PyAV fails to load its DLLs.

```powershell
git clone https://github.com/Underh0st/Mocap-In-android-via-ADB.git C:\mocap
cd C:\mocap
powershell -ExecutionPolicy Bypass -File setup.ps1
```

`setup.ps1` creates `.venv`, installs `requirements-windows.txt` and downloads the models (about 60 MB).
By hand:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-windows.txt
.venv\Scripts\python tools\download_assets.py
```

`adb` ships with [platform-tools](https://developer.android.com/tools/releases/platform-tools) and with
[scrcpy](https://github.com/Genymobile/scrcpy). If the phone shows up as `unauthorized` or `offline`, install the
[Google USB Driver](https://developer.android.com/studio/run/win-usb) or your manufacturer's driver.

### Linux

```bash
git clone https://github.com/Underh0st/Mocap-In-android-via-ADB.git
cd Mocap-In-android-via-ADB
./setup.sh
```

`setup.sh` uses `apt` to install whatever is missing (`libgl1 libgles2 libegl1 libglib2.0-0 adb python3-venv`),
creates `.venv`, installs `requirements-linux.txt` and downloads the models. On other distributions install the
equivalent packages with your package manager (Fedora: `mesa-libGL mesa-libEGL android-tools`). MediaPipe needs
`libGLESv2.so.2` even though it runs on the CPU.

For `adb` to see the phone without root, your user must be in the `plugdev` group
(`sudo usermod -aG plugdev $USER`, then log in again). WSL does not get USB devices by default: use
[usbipd-win](https://github.com/dorssel/usbipd-win) or work with clips only.

## Usage

```bash
python run.py
```

Then open `http://127.0.0.1:8080`. Useful options: `--rotate 90`, `--model lite`, `--webcam 0`,
`--file video.mp4`, `--port 8090`, `--no-browser`.

### With the phone

1. On the phone, enable developer options and USB debugging, plug in the cable and accept the prompt.
2. In the panel pick the device and the back camera, then press Start.
3. Keep the phone still at hip height, 2–3 m away, with your whole body in frame. In portrait orientation,
   "Auto-orient" rotates the image for you.
4. Press "Calibrate T-pose" and stand in a T-pose facing the camera, palms down. It measures your bones, the
   camera tilt and your neutral face, and saves them to `calibration.json`.
5. Record / Stop saves `recordings/take_*.bvh` and `take_*.npz`. The ▶ button replays the take in the viewer,
   in Blender and in Unity.

### With a video clip

In the "Video clip" section of the panel, upload a file (`mp4`, `mov`, `mkv`, `avi`, `webm`…), choose the
options and press "Process clip". While it runs you see the skeleton over the video and the character moving;
when it finishes, the take shows up in the recordings list with its BVH, FBX and Unity clip, and loops in the
viewer.

From the command line:

```bash
python tools/process_clip.py dance.mp4
python tools/process_clip.py dance.mp4 --start 2 --end 14 --mirror --no-fbx
```

Since it does not have to keep up in real time, clip mode does things the live camera cannot:

- processes every frame, none skipped, with its real timestamp (variable frame rate video included);
- at "Maximum" accuracy, runs every frame through two pose models (full and heavy) and through its mirrored
  image as well, then merges the results and discards landmarks that disagree;
- fingers and face are computed on the same frame as the body (live, they arrive one frame late);
- smooths forwards and backwards, so the filter adds no lag;
- fills short gaps by interpolating between good frames;
- measures bone lengths over the whole clip;
- if the clip contains a T-pose it calibrates from it; otherwise it estimates camera tilt and body proportions
  from the clip itself;
- reads the rotation stored in phone videos and detects when the person appears sideways or upside down.

![Video frames and the pose recovered from the clip](docs/img/clip_comparison.jpg)

Top: frames from the video. Bottom: the pose recovered from the clip, applied to the same mannequin. The last
one is a turn with crossed arms, the kind of pose where it makes the most mistakes.

In a test with a character driven by a real take (rendered in Blender, 338 frames, with the original
animation as ground truth), the per-segment error was:

| Mode | Median | Mean | Speed (Ryzen 9 7940HX) |
|---|---|---|---|
| Live camera (same video) | 10.4° | 13.1° | 30 fps |
| Clip, balanced accuracy | 10.1° | 12.7° | ≈18 fps |
| Clip, maximum accuracy | 8.8° | 12.3° | ≈8 fps |

Part of that error is constant and comes from the character's proportions, which differ from the canonical
skeleton.

Tips for recording a clip: fixed camera, whole body in frame, good lighting and clothes that contrast with the
background. Starting with 2 seconds in a T-pose facing the camera gives a better calibration.

### Your own character in the viewer

Copy the character folder (`.fbx` or `.glb` with its textures) into `characters/` and pick it in the panel.
It maps 21 body bones and 30 finger bones. If the model has ARKit-named blendshapes (`jawOpen`,
`eyeBlinkLeft`…), expressions are applied automatically.

## Export

| Format | How |
|---|---|
| BVH | Always written. Mixamo bone names, Y up, facing +Z, in centimetres. |
| FBX | Automatic when Blender is found (or with the +FBX button on each take). Custom path: `export.blender_path` in `config.json` or the `BLENDER` environment variable. |
| Unity | `*.mocap.json` (+Unity button) for the Unity package. |
| NPZ | The full take (raw and processed landmarks), to reprocess with `tools/export_session.py`. |

FBX by hand: `blender --background --python tools/bvh_to_fbx.py -- recordings/take.bvh`.

### Unity

In Unity: Window › Package Manager › + › Add package from disk… and select `unity/package.json`.

- Clip to animation: drop the `.mocap.json` into `Assets`, open Tools › MoCap ADB › Bake Clip to Animation, pick
  the character in the scene and press "Bake .anim". With a Humanoid avatar it is saved as muscle curves (works
  on any humanoid); with a Generic rig, as curves on that hierarchy's bones (Mixamo-style names required).
  Root motion and blendshapes are included.
- Playback without baking: `MocapClipPlayer` component with the `.mocap.json`.
- Live: `MocapReceiver` component on the character, with `python run.py` running (UDP 39540).

Tested in Unity 6000.3 in batch mode: the baked clip reproduces limb directions with 0° difference on the body
and a few degrees on the fingers (Unity's muscle limits clamp them).

### Blender

```bash
python tools/package_addon.py
```

Install `dist/mocap_live.zip` from Edit › Preferences › Add-ons. In the 3D view, press N › MoCap tab: create the
mannequin or connect your armature, receive live and record keyframes. With Rigify, use the metarig.

## Configuration

Any field from `mocap/config.py` can be set in `config.json`:

```json
{
  "capture": {"rotate": 90, "max_size": 960},
  "pose": {"model": "full"},
  "retarget": {"root_motion": "xy", "foot_lock": false},
  "clip": {"model": "full+heavy", "tta_flip": true, "min_cutoff": 1.6, "calibration": "auto"},
  "export": {"blender_path": "/opt/blender/blender"},
  "bridge": {"udp_targets": ["127.0.0.1:39540"]}
}
```

## UDP protocol

One JSON datagram per frame to port 39540:

```json
{"v":1,"type":"pose","t":5.231,"q":96.5,"root":[0.02,0.98,0.0],
 "rot":{"Hips":[x,y,z,w],"Spine":[x,y,z,w]},"face":{"jawOpen":0.4}}
```

`rot` is the world-space rotation relative to the canonical T-pose (right-handed, Y up, facing +Z, the
character's left on +X). For each bone: `world = rot · C · rest_world`, with
`C = from_to(rig_rest_direction, canonical_direction)`. The `.mocap.json` format uses the same space.

## Performance

Live, on a Ryzen 9 7940HX with 640 px input: about 27 ms per frame with the full model (≈37 fps), with hands and
face on separate threads. With a phone streaming 960×720 at 30 fps, internal latency is 15–30 ms. Expect twice
that on a mid-range CPU; if you can't reach 30 fps, use `--model lite` and turn off the background filter.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Waiting for ADB device" | Use a data cable, enable USB debugging, check `adb devices`. |
| "Device NOT authorized" | Unlock the phone and accept the prompt. |
| "The phone could not open the camera" | Android < 12 or the camera is in use; try the screenrecord source. |
| `libGLESv2.so.2: cannot open shared object file` | Linux: `sudo apt install libgles2 libegl1`. |
| `DLL load failed` on Windows | Move the project to a short path and recreate `.venv`. |
| Clip with a low detection rate | Whole body in frame and better lighting; try "Maximum" accuracy. |
| No FBX is generated | Install Blender or set `export.blender_path`. |
| Feet sliding | Enable foot IK; turn off root motion if you stay in place. |
| Jitter | Lower the smoothing (min_cutoff 0.6–0.8). |

## Limitations

- With a single camera, whatever is hidden behind the body is estimated, not measured.
- Fingers need the hands reasonably close and well lit; when they are not visible they fall back to a relaxed pose.
- Fine facial expressions need the face to be large in the frame.
- Root motion depth (`xyz` mode) is approximate.

## Layout

```
run.py                  server and panel
mocap/                  capture, pose, hands, face, enhancer, retargeting, clips, export
web/                    panel (three.js in web/vendor, downloaded)
unity/                  Unity package (Runtime + Editor)
blender_addon/          Blender add-on
tools/                  model download, clip processing, export, benchmark
tests/                  camera-free tests
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

## Third-party assets

MediaPipe models, scrcpy-server and three.js are not included in the repository: `tools/download_assets.py`
downloads them, and they keep their own licenses (Apache 2.0 and MIT).
