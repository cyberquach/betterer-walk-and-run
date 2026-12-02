Immersive Walk @VERSION@

In third person and outside combat, the player's standing, walking, running
and sneaking are generated at runtime by NVIDIA's ARDY model instead of played
from the game's animations, each kind of movement under a sentence you can
change, with a feminine styling pass on top. SkyParkour's climbs and vaults
are generated through their own poses once each has been seen.

Requires SKSE64 and Address Library for SKSE Plugins, and a DirectX 12 GPU:
ARDY runs on it through DirectML. SKSE Menu Framework is optional and adds
Immersive Walk > Status, Settings and Prompts to its menu.

Install with a mod manager; everything lives under SKSE/Plugins. Settings are
in SKSE/Plugins/ImmersiveWalk.ini. Trigger=2 (the default) generates all the
time outside combat; Trigger=0 only while the game's walk mode is on (Caps Lock
by default). The body stays the game's while sprinting, in the air, with a
weapon drawn, in combat, swimming, mounted or seated.

Sentences. [Prompts] in the INI, or the Prompts page in game, holds one
sentence for each kind of movement: standing, turning, walking and running
each way, sneaking, picking things up, and each kind of SkyParkour ledge.
A sentence is used once it has been turned into an embedding ("baked"). The
mod's own sentences are baked already (SKSE/Plugins/ImmersiveWalk/prompts).
Any other is baked in game, on the CPU and in the background, about six
seconds a sentence on eight threads, if the text encoder is installed:
llm2vec.onnx and llm2vec.onnx.data (9 GB) in
SKSE/Plugins/ImmersiveWalk/text_encoder. They are in the "full" archive only;
with the standard one, copy them there by hand. While it works the encoder
takes about 8 GB of memory, and lets go of it afterwards. Until a
sentence is baked its kind of movement keeps the sentence it had.

Moves recorded by an earlier version (SKSE/Plugins/ImmersiveWalk/moves) are
of another skeleton and are recorded again the next time each plays.

The log is Documents/My Games/Skyrim Special Edition/SKSE/ImmersiveWalk.log.
Licences, including the model's, are in SKSE/Plugins/ImmersiveWalk/licenses.
