# Immersive Walk

An SKSE plugin for Skyrim SE/AE. In third person and outside combat, the
player's standing, walking, running, sprinting, sneaking, jumping and falling
are generated at runtime by NVIDIA's
[MotionBricks](https://github.com/NVlabs/motionbricks) SOMA model instead of
played from the game's animations, and the character controller follows the
generated motion. A styling pass gives the walk a feminine flavour.

## How it works

- `src/core/controller.cc` is the controller, modelled on MotionBricks' Scene
  Preview demo: input is smoothed by a spring into a wanted velocity, a target is
  placed one second ahead, and the model generates the motion from the last
  four poses shown to that target. As the demo takes its target poses from
  sample clips, this takes them from the game: the pose the game's animation
  graph produces every frame (with whatever an animation replacer chose) is
  read before it is overwritten and becomes the whole-body pose the next clip
  arrives in, so a run ends in the game's run pose, a sneak in its crouch, a
  fall in its fall. The wanted speed is the one the game asks of the character
  controller; above what the model runs well, the clip is shown quicker. A new clip is generated before the
  current one ends or when the input changes. Generation runs on a worker
  thread; requests are made for a moment slightly ahead so the answer arrives
  in time.
- `src/core/style.cc` narrows the track, adds pelvis drop, turn and shift,
  keeps the chest level and brings the arms in, then re-solves the legs so the
  feet stay planted.
- `src/core/ground.cc` stands the feet on the ground measured by rays under
  each foot, and lets the hips follow.
- `src/core/retarget.cc` maps between the model's 30-joint skeleton and the
  game's.
- `src/plugin/plugin.cc` is the SKSE layer: vtable hooks on the behaviour
  graph (pose), the character controller (velocity) and the player update
  (input, walk-mode test, rays), and the Status and Settings pages in SKSE
  Menu Framework.

## Building

Core, tests and simulator (Linux):

    cmake -B build/linux -DORT_INCLUDE=<onnxruntime include dir> && cmake --build build/linux -j8
    build/linux/core_test
    build/linux/sim <model.onnx> <libonnxruntime.so> --script tour

The model, patched so DirectML can run it:

    tools/patch_onnx_dml.py <motionbricks>/assets/onnx/soma/mmm_v6_soma_fp16.onnx models/motionbricks_soma.onnx --verify

The plugin and the install archive (MSVC, natively or under Wine; see the
docstring for the dependency layout):

    tools/build_plugin.py package

Or everything in one step, patching the model if it is missing, to get
`dist/ImmersiveWalk-<version>.zip` for Mod Organizer 2:

    ./release.sh

## Status

The core is covered by `tests/core_test.cc`, by the simulator against the real
model, and by `tools/check_core.py` against NVIDIA's reference coding. The
plugin compiles and packages; it has not yet been run in the game.

## Licence

GPL-3.0-or-later (it links CommonLibSSE-NG). The model is licensed by NVIDIA
under the NVIDIA Open Model Agreement and is not in this repository. See
`models/licenses`.
