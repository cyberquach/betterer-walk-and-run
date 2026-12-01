Immersive Walk @VERSION@

While walk mode is on in third person, the player's walking, turning and
standing are generated at runtime by NVIDIA's MotionBricks model instead of
played from the game's animations, with a feminine styling pass on top.

Requires SKSE64 and Address Library for SKSE Plugins. SKSE Menu Framework is
optional and adds Immersive Walk > Status and Settings to its menu. A DirectX 12
GPU is used through DirectML; without one the model runs on the CPU.

Install with a mod manager; everything lives under SKSE/Plugins. Turn on the
game's walk mode (Caps Lock by default) in third person and move. Settings are
in SKSE/Plugins/ImmersiveWalk.ini. The body stays the game's while a weapon is
drawn, in combat, sprinting, swimming, mounted, jumping or seated. Trigger=2
in the INI or the menu generates running as well, all the time outside combat.

The log is Documents/My Games/Skyrim Special Edition/SKSE/ImmersiveWalk.log.
Licences, including the model's, are in SKSE/Plugins/ImmersiveWalk/licenses.
