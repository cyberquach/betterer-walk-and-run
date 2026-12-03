Betterer Walk and Run @VERSION@

In third person and outside combat, the player's standing, walking, running
and sneaking are generated at runtime by NVIDIA's ARDY model instead of played
from the game's animations, each kind of movement under a sentence you can
change. Other mods' own movement, such as SkyParkour's climbs, vaults and
slides, is left to them: the body is handed back while it plays.

Requires SKSE64 and Address Library for SKSE Plugins, and a DirectX 12 GPU:
ARDY runs on it through DirectML, on a graphics device of its own that graphics
mods (ReShade, Community Shaders) are not handed. That needs Windows 10 22H2 or
Windows 11 with the updates of August 2023 or later, or under Proton a current
vkd3d-proton; without it, or with IndependentGpuDevice=0 in the INI, the device
the game's process shares is used. SKSE Menu Framework is optional and adds
Betterer Walk and Run > Status, Settings and Prompts to its menu.

Install with a mod manager; everything lives under SKSE/Plugins. Settings are
in SKSE/Plugins/BettererWalkAndRun.ini. By default the body is generated all the
time outside combat; OnlyWalkMode=1 only while the game's walk mode is on (Caps
Lock by default). Hotkey is a key that switches the mod on and off. The body stays the game's while sprinting, in the air, with a
weapon drawn, in combat, swimming, mounted or seated.

Sentences. [Prompts] in the INI, or the Prompts page in game, holds one
sentence for each kind of movement: standing, turning, walking and running
each way, sneaking and stairs.
A sentence is used once it has been turned into an embedding ("baked"). The
mod's own sentences are baked already (SKSE/Plugins/BettererWalkAndRun/prompts).
The Prompts page lets each sentence be edited, and a new one is baked in game,
on the CPU, in a few thousandths of a second, by the Llama 3 Small Text
Encoder the mod comes with (SKSE/Plugins/BettererWalkAndRun/text_small,
about 35 MB), a small network made by this mod. It was
made from the encoder ARDY was trained with, a 9 GB language model, to give
ARDY the same thing for the words movement is described with; on unusual
words the two can differ. Until a sentence is baked its kind of movement
keeps the sentence it had. Settings changed in game are kept as they are
changed.

The log is Documents/My Games/Skyrim Special Edition/SKSE/BettererWalkAndRun.log.
Copyright (C) 2026 cyberquach. Free software under the GNU General Public
License, version 3 or later, with no warranty.
Licences, including the model's, are in SKSE/Plugins/BettererWalkAndRun/licenses.
ARDY's weights: Licensed by NVIDIA Corporation under the NVIDIA Open Model
Agreement. Built with Meta Llama 3.
