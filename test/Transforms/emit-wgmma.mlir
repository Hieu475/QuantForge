// RUN: quantforge-opt %s --quantforge-emit-wgmma=mode=native | FileCheck %s
// RUN: quantforge-opt %s --quantforge-emit-wgmma=mode=emulate | FileCheck %s --check-prefix=EMU

// CHECK-LABEL: func.func @gemm
// CHECK-SAME: memref<64x32xf16>
// CHECK: gpu.launch
// CHECK: gpu.barrier
// CHECK: wgmma.fence.sync.aligned
// CHECK: wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16
// CHECK: wgmma.commit_group.sync.aligned
// CHECK: wgmma.wait_group.sync.aligned 0
// CHECK: gpu.barrier

// EMU-NOT: wgmma
// EMU: ld.shared.u16
func.func @gemm(%a: tensor<64x32xf16>, %wp: tensor<32x32xi8>, %s: tensor<f16>,
                                %z: tensor<i8>, %c: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %w = qf.unpack %wp : tensor<32x32xi8> -> tensor<32x64xi8>
    %wf = qf.dequant %w, %s, %z : tensor<32x64xi8>, tensor<f16>, tensor<i8> -> tensor<32x64xf16>
    %r = linalg.matmul ins(%a, %wf : tensor<64x32xf16>, tensor<32x64xf16>)
                                          outs(%c : tensor<64x64xf32>) -> tensor<64x64xf32>
    return %r : tensor<64x64xf32>
}
