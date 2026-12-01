# Third-party notices

Immersive Walk source: GPL-3.0-or-later (GPL-3.0.txt), because it links
CommonLibSSE-NG.

- CommonLibSSE-NG 15.4.0, GPL-3.0-or-later, statically linked:
  https://github.com/alandtse/CommonLibSSE-NG/tree/adebc31dcfa65077594526e36373bbc4d8a474b4
  Its legacy MIT attribution is kept in CommonLib-Legacy-MIT-LICENSE.
- NVIDIA MotionBricks source, Apache-2.0, Copyright (c) 2026 NVIDIA CORPORATION
  & AFFILIATES (MotionBricks-LICENSE):
  https://github.com/NVlabs/motionbricks/tree/54fc563aeaaf819a753d72cc9fdc6713989cdd43
  The feature coding in src/core/model.cc and the walk controller in
  src/core/controller.cc follow that source and its Scene Preview demo; they are
  rewritten in C++, not copied. The skeleton and standing pose in
  include/iw/soma_data.h are measured from the model's own output by
  tools/make_data.py. No NVIDIA motion data is redistributed.
- MotionBricks SOMA model: Licensed by NVIDIA Corporation under the NVIDIA Open
  Model Agreement (NVIDIA-Open-Model-Agreement.txt). It is shipped modified;
  see MotionBricks-Model-NOTICE.md.
- ONNX Runtime 1.24.4, Microsoft, MIT (ONNXRuntime-LICENSE.txt and
  ONNXRuntime-ThirdPartyNotices.txt).
- DirectML 1.15.4, Microsoft software licence (DirectML-LICENSE.txt).
- fmt, spdlog, hde64, DirectXTK, DirectXMath: MIT; licence files included.
