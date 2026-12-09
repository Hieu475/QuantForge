// RUN: not --crash quantforge-opt --quantforge-gpu-pipeline='decode=true smem-stages=1 epilogue=f16-store register-tile=false' %s 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: not --crash quantforge-opt --quantforge-gpu-pipeline='decode=true smem-stages=1 accumulate=false register-tile=false' %s 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: not --crash quantforge-opt --quantforge-gpu-pipeline='decode=true smem-stages=1 epilogue=silu register-tile=false' %s 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: not --crash quantforge-opt --quantforge-gpu-pipeline='decode=true smem-stages=1 epilogue=silu hoist-acc=false' %s 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: not --crash quantforge-opt --quantforge-gpu-pipeline='decode=true smem-stages=1 epilogue=relu tensor-core=false' %s 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: not --crash quantforge-opt --quantforge-gpu-pipeline='decode=true smem-stages=1 epilogue=gelu smem=false' %s 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: quantforge-opt --quantforge-gpu-pipeline='decode=true smem-stages=1 register-tile=false' %s | FileCheck --check-prefix=PLAIN %s
// RUN: quantforge-opt --quantforge-gpu-pipeline='decode=true smem-stages=1 epilogue=silu' %s | FileCheck --check-prefix=PLAIN %s

// An output that is final only after the K loop (any activation, C = A @ W) needs the accumulator in registers across the whole loop. Without that the
// kernel read and wrote C in every K iteration: the activation was applied once per iteration, an overwritten C kept the last K tile only. These option
// sets compiled and returned wrong numbers; now they are rejected. A plain C += A @ W stays legal with its accumulators in memory.
// (Numerics: test/E2E/test_w4a16_e2e.py::test_output_modes_are_exact_or_rejected.)

// ERR: need the accumulator in registers across the K loop
// PLAIN: gpu.binary
func.func @w4a16_gemm(%act: tensor<16x512xf16>, %wp: tensor<512x64xi8>,
                                            %scale: tensor<4x128xf16>, %zp: tensor<4x128xi8>,
                                            %c: tensor<16x128xf32>) -> tensor<16x128xf32> {
    %w = qf.unpack %wp : tensor<512x64xi8> -> tensor<512x128xi8>
    %wf = qf.dequant %w, %scale, %zp : tensor<512x128xi8>, tensor<4x128xf16>, tensor<4x128xi8> -> tensor<512x128xf16>
    %r = linalg.matmul ins(%act, %wf : tensor<16x512xf16>, tensor<512x128xf16>) outs(%c : tensor<16x128xf32>) -> tensor<16x128xf32>
    return %r : tensor<16x128xf32>
}
