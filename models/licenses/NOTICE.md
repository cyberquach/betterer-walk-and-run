# Third-party notices

Betterer Walk and Run: Copyright (C) 2026 cyberquach. GNU General Public
License, version 3 or (at your option) any later version (GPL-3.0.txt), which
is also the licence of CommonLibSSE-NG, which it links. It comes with no
warranty. Copies and works made from it must keep this notice and its
attribution to cyberquach.

- CommonLibSSE-NG 15.4.0, GPL-3.0-or-later, statically linked:
  https://github.com/alandtse/CommonLibSSE-NG/tree/adebc31dcfa65077594526e36373bbc4d8a474b4
  Its legacy MIT attribution is kept in CommonLib-Legacy-MIT-LICENSE.
- NVIDIA ARDY source and Core skeleton, Apache-2.0, Copyright (c) 2026 NVIDIA
  CORPORATION & AFFILIATES (ARDY-LICENSE): https://github.com/nv-tlabs/ardy
  The feature coding in src/core/ardy.cc follows that source; it is rewritten
  in C++, not copied. The skeleton, the normalisation statistics and the
  standing pose in include/iw/skeleton_data.h come from the model's own data
  and output, by tools/make_skeleton.py. No NVIDIA motion data is redistributed.
- ARDY-Core-RP-20FPS-Horizon40 weights: licensed by NVIDIA Corporation under
  the NVIDIA Open Model Agreement (NVIDIA-Open-Model-Agreement.txt). Exported
  to ONNX without a language encoder, the weights unchanged; graph hashes and
  the source revision are recorded in ardy_manifest.json.
- Meta Llama 3 is licensed under the Meta Llama 3 Community License,
  Copyright © Meta Platforms, Inc. All Rights Reserved.
  Built with Meta Llama 3. The licence and the Meta Llama 3 Acceptable Use
  Policy are in Llama3-LICENSE.txt. LLM2Vec (McGill NLP) is MIT
  (LLM2Vec-LICENSE).
- The Llama 3 Small Text Encoder (text_small/text_small.onnx) is a new, much
  smaller network trained by this project (tools/distill) to reproduce the
  outputs of ARDY's text encoder
  (LLM2Vec on Meta Llama 3 8B Instruct) as ARDY reads them. It is derived from
  Meta Llama 3: its token table is a learned projection of Llama 3's input
  embeddings, it was trained on the outputs of LLM2Vec on Llama 3, and
  tokenizer.bin is Llama 3's vocabulary and merges.
- The sentence embeddings in prompts/ are outputs of ARDY's text encoder,
  LLM2Vec on Meta Llama 3 8B Instruct. That encoder is not distributed with
  this mod.
- ONNX Runtime 1.24.4, Microsoft, MIT (ONNXRuntime-LICENSE.txt and
  ONNXRuntime-ThirdPartyNotices.txt).
- DirectML 1.15.4, Microsoft software licence (DirectML-LICENSE.txt).
- Direct3D 12 Agility SDK 1.619.5 (Agility/D3D12Core.dll, unchanged), Microsoft
  software licence (DirectX-Agility-LICENSE.txt,
  DirectX-Agility-distributable-files.txt).
- fmt, spdlog, hde64, DirectXTK, DirectXMath: MIT; licence files included.
