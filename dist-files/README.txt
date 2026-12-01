Immersive Walk @VERSION@

In third person and outside combat, the player's standing, walking, running,
sprinting, sneaking, jumping and falling are generated at runtime by NVIDIA's
MotionBricks model instead of played from the game's animations. Each piece of
motion is generated to arrive in the pose the game's own animation shows for
what the character is doing, so animation replacers (OAR, DAR) still decide how
she carries herself; a feminine styling pass goes on top.

Requires SKSE64 and Address Library for SKSE Plugins. SKSE Menu Framework is
optional and adds Immersive Walk > Status and Settings to its menu. A DirectX 12
GPU is used through DirectML; without one the model runs on the CPU.

Install with a mod manager; everything lives under SKSE/Plugins. Settings are
in SKSE/Plugins/ImmersiveWalk.ini. Trigger=2 (the default) generates all the
time outside combat; Trigger=0 only while the game's walk mode is on (Caps Lock
by default). The body stays the game's while a weapon is drawn, in combat,
swimming, mounted or seated.

The log is Documents/My Games/Skyrim Special Edition/SKSE/ImmersiveWalk.log.
Licences, including the model's, are in SKSE/Plugins/ImmersiveWalk/licenses.
