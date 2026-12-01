Immersive Walk @VERSION@

In third person and outside combat, the player's standing, walking, running
and sneaking are generated at runtime by NVIDIA's MotionBricks model instead of
played from the game's animations, with a feminine styling pass on top.

Requires SKSE64 and Address Library for SKSE Plugins. SKSE Menu Framework is
optional and adds Immersive Walk > Status and Settings to its menu. A DirectX 12
GPU is used through DirectML; without one the model runs on the CPU.

Install with a mod manager; everything lives under SKSE/Plugins. Settings are
in SKSE/Plugins/ImmersiveWalk.ini. Trigger=2 (the default) generates all the
time outside combat; Trigger=0 only while the game's walk mode is on (Caps Lock
by default). The body stays the game's while sprinting, in the air, with a
weapon drawn, in combat, swimming, mounted or seated.

The log is Documents/My Games/Skyrim Special Edition/SKSE/ImmersiveWalk.log.
Licences, including the model's, are in SKSE/Plugins/ImmersiveWalk/licenses.
