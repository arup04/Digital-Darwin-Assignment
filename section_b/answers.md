# Section B answers

## Q1. Trainable LoRA parameters
A LoRA adapter on a weight W (in -> out) adds A (r x in) and B (out x r), so r*(in+out) parameters.
q_dim = 32 heads x 64 = 2048; kv_dim = 8 x 64 = 512 (GQA).

| Module | in -> out | r*(in+out) |
|---|---|---|
| q_proj | 2048 -> 2048 | 32 x 4096 = 131,072 |
| k_proj | 2048 -> 512 | 32 x 2560 = 81,920 |
| v_proj | 2048 -> 512 | 32 x 2560 = 81,920 |
| o_proj | 2048 -> 2048 | 32 x 4096 = 131,072 |
| gate_proj | 2048 -> 8192 | 32 x 10240 = 327,680 |
| up_proj | 2048 -> 8192 | 32 x 10240 = 327,680 |
| down_proj | 8192 -> 2048 | 32 x 10240 = 327,680 |

**Per layer = 1,409,024. Total (16 layers) = 22,544,384 (about 22.5M).**

## Q2. Scaling factors
Standard LoRA: alpha/r = 32/32 = **1.0**. rsLoRA: alpha/sqrt(r) = 32/sqrt(32) = 32/5.657 = **5.657**.

## Q3. Why divide by sqrt(d_k)
Assume independent, zero-mean, unit-variance entries in q and k. Then q.k is the sum of d_k products, each with mean 0 and variance 1,
so Var(q.k) = d_k and std = sqrt(d_k). Without scaling, the scores grow with d_k, the softmax saturates
(near one-hot) and gradients vanish. Dividing by sqrt(d_k) brings the variance back to 1.
At head size 64, std(q.k) = sqrt(64) = **8** (it is 1 after scaling).

## Q4. B = 0 at initialisation, and merge_and_unload()
The update is dW = (alpha/r) * B @ A. With B = 0, dW = 0, so the model starts exactly as the pretrained
model and training does not begin from a randomly perturbed network. A is random (Kaiming), so B receives
a non-zero gradient (dL/dB depends on A x) and learns from step 1. If both were zero, neither would get a gradient;
if B were random, the starting output would be corrupted.
merge_and_unload() computes W' = W + (alpha/r) * B @ A in each adapted layer, writes it into the base weight,
removes the LoRA modules and returns a plain base-model object. Inference then has no extra latency
and no peft dependency.
