# Betterer Walk and Run

An SKSE plugin for Skyrim SE/AE. In third person and outside combat, the
player's standing, walking, running and sneaking are generated at runtime by
NVIDIA's [ARDY](https://github.com/nv-tlabs/ardy) model
(ARDY-Core-RP-20FPS-Horizon40) instead of played from the game's animations,
and the character controller follows the generated motion. Every kind of
movement is generated under a sentence that can be changed in game.

## How it works

- `src/core/ardy.cc` is what the model reads and writes: 330 features a frame
  on its 27-joint Core skeleton at 20 Hz, and the constraints that fix values
  of frames to come. `src/core/runtime.cc` runs its three ONNX graphs (history
  encoder, five denoising steps, decoder) through ONNX Runtime, on the GPU by
  DirectML. The graphs run on a Direct3D 12 device of the model's own
  (Independent Devices, `include/iw/device_factory.h`) with a compute queue of
  its own, so that what a graphics mod does on the device the process shares
  cannot lose it for the model; where no such device can be made the shared
  one is used. `IndependentGpuDevice=0` in the INI asks for the shared one.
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
  and let go of afterwards. Generation stays on the GPU meanwhile. There are
  two encoders with one interface (token ids and a pool mask in, 4096 values
  out): `text_small`, a small network distilled from LLM2Vec for ARDY alone,
  which the mod comes with, and LLM2Vec itself, 9 GB, which is not packaged:
  it is the teacher, and is used in game only where its folder
  (`text_encoder`) has been put next to the small one by hand
  (`findTextEncoder`). Each keeps what it bakes in a cache of its own.
- `src/core/posture.cc` is the carriage: lean, shoulder movement, effort on
  slopes, and the sneak's crouch (until the sneak sentences are baked).
- `src/core/ground.cc` stands the feet on the ground measured by rays under
  each foot, and lets the hips follow.
- `src/core/retarget.cc` maps between the model's skeleton and the game's.
- `src/plugin/plugin.cc` is the SKSE layer: vtable hooks on the behaviour
  graph (pose), the character controller (velocity) and the player update
  (input, walk-mode test, rays), and the Status, Settings and Prompts pages in
  SKSE Menu Framework.

Other mods' own movement is left to them: while Beam Walking Assist balances
or SkyParkour climbs, vaults or slides, the body is handed back to the game.

## Building

Core, tests and simulator (Linux):

    cmake -B build/linux -DORT_INCLUDE=<onnxruntime include dir> && cmake --build build/linux -j8
    build/linux/core_test
    tools/check_tokenizer.py
    build/linux/sim models <libonnxruntime.so> --script tour

`models/` needs the ARDY graphs (`ardy_history.onnx`, `ardy_step.onnx`,
`ardy_decode.onnx`, `ardy_contract.bin`), exported from NVIDIA's checkpoint.

The big text encoder, which the small one is distilled from (needs the Llama 3 8B Instruct weights
and McGill's LLM2Vec adapters, as ARDY downloads them; the result is several
gigabytes):

    tools/export_text_encoder.py <text_encoders cache> models/text_encoder --ardy-dir <ardy>
    tools/bake_prompts.py models/text_encoder models/prompts "A person ..."   # bake sentences off line

The small text encoder the mod comes with is distilled from that one
(`tools/distill/README.md` has the method and what it measures):

    tools/distill/export_student.py build/distill build/distill/<run> models/text_small
    tools/bake_prompts.py models/text_small out_dir "A person ..."            # milliseconds a sentence

The plugin and the install archive (MSVC, natively or under Wine; see the
docstring for the dependency layout). The small text encoder
(`models/text_small`) goes in the package, and is what lets sentences be
changed in game. The big one is not packaged:

    tools/build_plugin.py package

Or `./release.sh` for `dist/BettererWalkAndRun-<version>.zip`.

## Licence

Copyright (C) 2026 cyberquach.

Betterer Walk and Run is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version. It is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. The licence's full text is in `LICENSE`.
Copies and works made from this one must keep this notice and its attribution
to cyberquach.

It links CommonLibSSE-NG, which is under the same licence. ARDY's source is Apache-2.0; its
weights are licensed by NVIDIA under the NVIDIA Open Model Agreement and are
not in this repository. The small text encoder is the Llama 3 Small Text
Encoder: a model made from Llama 3 has to be named starting with "Llama 3".
Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright ©
Meta Platforms, Inc. All Rights Reserved. Built with Meta Llama 3. See
`models/licenses`.
