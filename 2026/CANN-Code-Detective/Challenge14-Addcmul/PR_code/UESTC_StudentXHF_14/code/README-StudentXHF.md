# Challenge14 Addcmul

Implementation: y = input + value * x1 * x2. Equal-shaped ND FP32/FP16 inputs with a positive element count divisible by 256. Up to 8 cores, 256-element tiles, three double-buffered input queues. FP16 uses FP32 intermediates and one final rounding.

CANNJudge submission 1378914: PASS 2/2, output mismatch 0.00% for both cases.
https://cannjudge.cn/cann_code_detective/challenge14-addcmul/addcmul/submission/6afc15e66bd0f9be3739a421

Host and kernel UT parameters updated for the tiling layout and value=0.5 sample. Standalone UT not executed locally (Windows without CANN toolchain).

AI assistance: OpenAI Codex (GPT-6 Astra), implementation and verification based on the official template.
