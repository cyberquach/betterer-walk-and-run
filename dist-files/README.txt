Betterer Walk and Run @VERSION@

In third person and outside combat, the player's standing, walking, running
and sneaking are generated at runtime by NVIDIA's ARDY model instead of played
from the game's animations, each kind of movement under a sentence you can
change. Other mods' own movement, such as SkyParkour's climbs, vaults and
slides, is left to them: the body is handed back while it plays.

Requires SKSE64 and Address Library for SKSE Plugins, and a DirectX 12 GPU:
ARDY runs on it through DirectML. SKSE Menu Framework is optional and adds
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
To change a sentence, install the optional Betterer Walk and Run Text Encoder (its
own download, about 9 GB) next to this mod. With it the Prompts page lets each
sentence be edited, and a new one is baked in game, on the CPU and in the
background, about six seconds a sentence on eight threads. While it works the
encoder takes about 8 GB of memory, and lets go of it afterwards. Without it
the Prompts page only shows the sentences in use. Until a
sentence is baked its kind of movement keeps the sentence it had.

The log is Documents/My Games/Skyrim Special Edition/SKSE/BettererWalkAndRun.log.
Licences, including the model's, are in SKSE/Plugins/BettererWalkAndRun/licenses.
