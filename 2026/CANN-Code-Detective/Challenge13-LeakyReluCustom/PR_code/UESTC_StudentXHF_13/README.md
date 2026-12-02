# Challenge 13: LeakyReLU (StudentXHF)

This submission implements the LeakyReLU operator for the challenge's
`(8, 2048)` ND float32 and float16 inputs. The host passes the required
`negative_slope` attribute through tiling data; each vector core handles
an aligned block, and the kernel computes the positive and negative parts
with UB temporary tensors.

CANNJudge submission: 2/2 PASS, both cases 0.00% output mismatch.
Verification URL:
https://cannjudge.cn/cann_code_detective/challenge13-leakyrelucustom/exercises/submission/6af2f8ff6bd0f9be379a04fe

OpenAI Codex GPT-6 assisted with the implementation and debugging.
