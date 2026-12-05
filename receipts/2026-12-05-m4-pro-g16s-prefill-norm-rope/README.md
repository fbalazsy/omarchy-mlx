# Apple M4 Pro (G16S): Vectorized prefill bf16 RMSNorm (uvec4) and zero-barrier subgroup-per-row RoPE+RMSNorm

## Summary

Adds two subgroup-vectorized bf16 prefill kernels and enables them by default on Apple M4 Pro (G16S, 20 GPU cores) for prefill shapes while leaving decode (`rows <= 64`, `time < 16`) bit-for-bit untouched:

1. **`FastRmsNormBF16Vec4`** (`overlay/mlx/backend/omarchy/shaders/fast_rms_norm_bf16_vec4.comp`, `MLX_OMARCHY_NORM_BF16_VEC4=0/1`):
   - Mirror of `FastRmsNormF32Vec4` for bf16 prefill (`rows > 64`, where `apple_norm_enabled` falls back to scalar 8-barrier `FastRmsNormBF16`).
   - 256 threads (8 subgroups = 1 row/WG), coalesced `uvec4` loads/stores (8 bf16 / 16 B per thread, 512 B subgroup bursts), 2-barrier hardware `subgroupAdd`, and single-pass register caching of 4 explicit `uvec4` values up to `row_length == 8192` (with two-pass streaming fallback above 8192).
2. **`FastRopeNormSg128BF16`** (`overlay/mlx/backend/omarchy/shaders/fast_rope_norm_sg128_bf16.comp`, `MLX_OMARCHY_ROPE_NORM_SG128=0/1`):
   - 128 threads (4 subgroups), zero shared memory, zero barriers, for `head_dim == 128` full-width half-split bf16 fused `rope(rms_norm(...))` with even offsets and strides.
   - Each 32-lane subgroup loads two coalesced 32-bit packed words (`{2l, 2l+1}` and `{2l+64, 2l+65}`), reduces the 128 squares in one hardware `subgroupAdd`, normalizes and rotates both pairs in-lane, and writes two coalesced 32-bit packed words.
   - For prefill (`time >= 16`), each subgroup owns one `(b, t)` position and loops over all `heads`, computing `(cos, sin)` once per position instead of once per head (8x-32x less trig ALU).

## Hardware & Environment

- Hardware: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64 (`7.3.0-1-41-ARCH`), Honeykrisp Vulkan ICD (`MESA_SHADER_CACHE_DISABLE=true`)

## Isolated Kernel Microbenchmarks (M4 Pro G16S, 25 runs median)

| Operation | Baseline (`=0`) | Vectorized (`=1`) | Speedup | Effective BW | Parity vs Baseline |
|---|---:|---:|---:|---:|---|
| `rms_norm bf16 [1024, 4096]` | 0.251 ms | **0.184 ms** | **1.36x** (-26.7%) | 91.0 GB/s | `max_ulp=1`, `99.9997%` exact, `rel_L2=6.97e-6` |
| `rms_norm bf16 [4096, 4096]` | 0.721 ms | **0.422 ms** | **1.71x** (-41.5%) | 158.9 GB/s | `max_ulp=1`, `99.9997%` exact, `rel_L2=6.97e-6` |
| `rope(rms_norm) bf16 [32, 1024, 128]` | 0.604 ms | **0.204 ms** | **2.96x** (-66.2%) | 82.1 GB/s | `99.9996%` exact, `rel_L2=8.38e-6` |
| `rope(rms_norm) bf16 [32, 4096, 128]` | 2.024 ms | **0.451 ms** | **4.49x** (-77.7%) | 149.0 GB/s | `99.9996%` exact, `rel_L2=8.38e-6` |

## Single-Build End-to-End Prefill ABBA (`Qwen3-8B-4bit`, 3-pair interleaved `A B B A A B`)

| Context | Baseline (`=0`) median [min..max] | Enabled (`=1`) median [min..max] | Delta | Disjoint | Top-1 Next Token |
|---:|---:|---:|---:|:---:|---:|
| 1024 | 465.52 [465.51..465.98] tok/s | **467.66** [467.63..468.02] tok/s | **+0.46%** | Yes | `1614` (identical) |
| 2048 | 462.39 [459.60..463.32] tok/s | **468.20** [467.86..470.40] tok/s | **+1.26%** | Yes | `18` (identical) |
| 4096 | 439.71 [428.36..439.85] tok/s | **448.16** [446.32..451.42] tok/s | **+1.92%** (-175 ms) | Yes | `8273` (identical) |

## Accuracy (4096-Token Teacher-Forced NLL, `Qwen3-8B-4bit`)

- Baseline (`=0`): `NLL = 2.297222` (`ppl 9.9465`)
- Enabled (`=1`): `NLL = 2.298269` (`ppl 9.9569`, `+0.0010` nats), top-1 agreement `4020/4096` (`98.14%`).

## Verification

- `omarchy_fast_regression_tests` on Apple M4 Pro (G16S): 4/4 test cases, 50/50 assertions PASS (including `FastRmsNormBF16Vec4` across widths `256..12288` vector & weightless paths, and `FastRopeNormSg128BF16` across prefill, decode, batched, offset, and transposed layouts).
- `python3 scripts/check_compute_kernel_wiring.py`: PASS
- `python3 -m unittest tests/test_g18g_fast_decode.py`: PASS
- `PRIVACY_REPO="$PWD" python3 scripts/privacy_check.py origin/main..HEAD`: PASS
