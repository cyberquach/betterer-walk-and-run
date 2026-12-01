# Model licence

`motionbricks_soma.onnx` is NVIDIA's MotionBricks SOMA model
(`motionbricks/assets/onnx/soma/mmm_v6_soma_fp16.onnx`, repository revision
54fc563aeaaf819a753d72cc9fdc6713989cdd43).

Licensed by NVIDIA Corporation under the NVIDIA Open Model Agreement,
https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/

## Modification

This copy has been modified by Immersive Walk with `tools/patch_onnx_dml.py`.
Four MatMul operations on rank-5 tensors are replaced by the same products on
rank-4 tensors with a reshape before and after, because DirectML does not run
the rank-5 form. Nothing else is changed: the weights are the originals and the
outputs are identical to the unmodified model's on the CPU. No training was done.

Upstream SHA-256: `6c9f78e23decbda8e1cfd1b0cc96980ea4b24b3ca2c808d03b058f48f82fc9ef`
Modified SHA-256: `4215cd7f18c5f4e9aa004e1ccfc6f40b63f2b275461f542b8bb02d5318a74ad6`

The modified model remains subject to the NVIDIA Open Model Agreement.
