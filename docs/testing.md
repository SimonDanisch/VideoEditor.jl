# Tests

The suite needs a display, Vulkan, and nothing else: footage is generated with FFmpeg,
and engines run on lavapipe, a Vulkan device in software that `Lavapipe_jll` brings.
The editor windows it opens use the machine's default Vulkan device.

```sh
julia --project=test -e 'using Pkg; Pkg.instantiate()'
julia --project=test test/runtests.jl
```

The tests move the mouse and type in real editor windows, so do not use that display
meanwhile, or give them one of their own with `xvfb-run -a`.

`test/Project.toml` belongs to the same workspace as the package, so both use the
versions in one `Manifest.toml` next to `Project.toml`.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `MAKIE_FAKE_INTERACTION` | path of Makie's `docs/fake_interaction.jl`, which drives the mouse and keyboard in the recorded walkthroughs. Defaults to a Makie checkout next to this one; without the file the walkthroughs are skipped |
| `VIDEOEDITOR_QA_OUTPUT` | keeps the walkthroughs' videos, screenshots and measurements in this folder; otherwise they are temporary |
| `VIDEOEDITOR_FARM_TEST=1` | runs `test/farmclient.jl`: a farm server and a client offering every GPU of this machine render a job in processes of their own. The first run installs and compiles VideoEditor in the job's environment |

## Raytraced scenes

Load RayMakie and register it with `VideoEditor.usebackend!(RayMakie)` before including
`runtests.jl`, in an environment with Makie's `sd/lava-refactor` branch. The scene tests
then also run on RayMakie, and `test/trackcache.jl`, `test/farmretention_gpu.jl` and
`test/recordedanimation_walkthrough.jl` can be included on their own.

A GPU queue belongs to the thread that made it. The editor makes the device on its GPU
worker; a test that needs a certain device chooses it there:

```julia
using VideoEditor, VideoEditor.Mantle
VideoEditor.onworkerthread(() -> (Mantle.defaultdevice!("RTX 4000"); nothing))
```

## What is checked where

- `interactions.jl`: gestures in the editor window: clicks, drags, keys, menus, docks.
- `editing_walkthrough.jl`, `sceneediting_walkthrough.jl`, `trackpreview_walkthrough.jl`,
  `animation_filter_walkthrough.jl`: longer sessions driven by mouse and keyboard. They
  read the resulting document and picture and never set what a gesture should edit.
  Speech models are replaced by generated samples, so no weights are downloaded and
  voice quality is not judged.
- `sceneediting.jl`, `sceneargs.jl`, `scenespec.jl`, `recordedanimation.jl`,
  `performance.jl`: scene clips: overrides, keyframes, lights, cameras, recorded data,
  saving and reopening.
- `trackpreviews.jl`, `thumbnail_helpers.jl`: waveforms and thumbnails: order, caching,
  and what cuts and zooming discard.
- `renderfarm.jl` and the `farm*.jl` files: leases, retries, pinned environments,
  transport, and reuse of finished frames.
- `fuzz.jl`: random edits compared with the rendered picture.
- `agentview.jl`: the contact sheets and searches offered to agents.

Every test closes its editor window in a `finally`.
