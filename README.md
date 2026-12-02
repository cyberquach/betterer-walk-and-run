# Immersive Walk

An SKSE plugin for Skyrim SE/AE. In third person and outside combat, the
player's standing, walking, running and sneaking are generated at runtime by
NVIDIA's [ARDY](https://github.com/nv-tlabs/ardy) model
(ARDY-Core-RP-20FPS-Horizon40) instead of played from the game's animations,
and the character controller follows the generated motion. Every kind of
movement is generated under a sentence that can be changed in game. A styling
pass gives the walk a feminine flavour.

## How it works

- `src/core/ardy.cc` is what the model reads and writes: 330 features a frame
  on its 27-joint Core skeleton at 20 Hz, and the constraints that fix values
  of frames to come. `src/core/runtime.cc` runs its three ONNX graphs (history
  encoder, five denoising steps, decoder) through ONNX Runtime, on the GPU by
  DirectML.
- `src/core/controller.cc` is the controller. The body is a stream of poses;
  each generation continues the last two seconds of it with two more, steered
  by the sentence for the kind of movement and by a path: where the hips
  should be and face every half second, along the velocity the input asks
  for. It is generated again before it runs short or when the input changes.
  Generation runs on a worker thread; requests are made for a moment slightly
  ahead so the answer arrives in time. Sprinting, jumps and falls are left to
  the game's animation.
- `src/core/prompts.cc` holds the sentences: one for each kind of movement
  (`Kind`), each with its 4096-value embedding from ARDY's text encoder
  (LLM2Vec on Llama 3). Embeddings are files named by the SHA-256 of the
  sentence: shipped ones in `prompts/`, ones made in game in `prompt_cache/`.
  A sentence without one borrows walking's or standing's until it is baked.
  `Baker` bakes in game: `src/core/tokenizer.cc` is the Llama 3 tokeniser in
  C++, and the encoder is an ONNX graph run on the CPU, loaded for the work
  and let go of afterwards. Generation stays on the GPU meanwhile.
- `src/core/style.cc` narrows the track, adds pelvis drop, turn and shift,
  keeps the chest level and brings the arms in, then re-solves the legs so the
  feet stay planted.
- `src/core/posture.cc` is the carriage: lean, shoulder movement, effort on
  slopes, the sneak's crouch (until the sneak sentences are baked), and the
  reach for things picked up.
- `src/core/ground.cc` stands the feet on the ground measured by rays under
  each foot, and lets the hips follow.
- `src/core/retarget.cc` maps between the model's skeleton and the game's.
- `src/plugin/plugin.cc` is the SKSE layer: vtable hooks on the behaviour
  graph (pose), the character controller (velocity) and the player update
  (input, walk-mode test, rays), and the Status, Settings and Prompts pages in
  SKSE Menu Framework.

Other mods' moves are handled two ways. Beam Walking Assist's balancing and
SkyParkour's slides are left to those mods: the body is handed back while
they play. SkyParkour's climbs, vaults and steps are recorded from the game
the first time each kind plays (`SKSE/Plugins/ImmersiveWalk/moves/*.iwm`).
From then on the record is put in the stream the moment the move begins, so
the body follows it from the first frame, and ARDY generates through it:
constrained to the record's path on every frame and to whole poses of it
every few, under the sentence for that kind of ledge. What it generates
replaces the record as it arrives, and a generation that strays is dropped
in favour of the record. The capsule stays SkyParkour's to move.
`sim --move FILE SECONDS` plays a record without the game.

## Building

Core, tests and simulator (Linux):

    cmake -B build/linux -DORT_INCLUDE=<onnxruntime include dir> && cmake --build build/linux -j8
    build/linux/core_test
    tools/check_tokenizer.py
    build/linux/sim models <libonnxruntime.so> --script tour

`models/` needs the ARDY graphs (`ardy_history.onnx`, `ardy_step.onnx`,
`ardy_decode.onnx`, `ardy_contract.bin`), exported from NVIDIA's checkpoint.

The text encoder, for baking sentences (needs the Llama 3 8B Instruct weights
and McGill's LLM2Vec adapters, as ARDY downloads them; the result is several
gigabytes):

    tools/export_text_encoder.py <text_encoders cache> models/text_encoder --ardy-dir <ardy>
    tools/bake_prompts.py models/text_encoder models/prompts "A person ..."   # bake sentences off line

The plugin and the install archive (MSVC, natively or under Wine; see the
docstring for the dependency layout; `IW_TEXT_ENCODER=1` puts the encoder in
the archive):

    tools/build_plugin.py package

Or `./release.sh` for `dist/ImmersiveWalk-<version>.zip`.

## Status

The core is covered by `tests/core_test.cc`, the tokeniser by
`tools/check_tokenizer.py` against ARDY's own token ids, and the controller by
the simulator against the real graphs. The plugin compiles and packages; the
ARDY version has not yet been run in the game.

## Licence

GPL-3.0-or-later (it links CommonLibSSE-NG). ARDY's source is Apache-2.0; its
weights are licensed by NVIDIA under the NVIDIA Open Model Agreement and are
not in this repository. See
`models/licenses`.
