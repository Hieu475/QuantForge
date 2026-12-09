// test/Transforms/gpu_mapping_pass.mlir
// RUN: quantforge-opt --quantforge-tiling --quantforge-gpu-mapping %s | FileCheck %s

// =====================================================================
// Phase 4 — GPU Mapping Pass
//
// Verifies that --quantforge-gpu-mapping (run after --quantforge-tiling):
//   1. Sets block size function attributes
//   2. Annotates scf.forall ops with GPU mapping attributes
//   3. Inserts two gpu.barrier ops inside the K-loop
//   4. Annotates warp distribution loops with GPUThreadMappingAttr
// =====================================================================

// -----------------------------------------------------------------
// Test 1: Manual semantic tags drive two barriers in K-loop
// -----------------------------------------------------------------
// CHECK-LABEL: func.func @manual_semantic_barrier_tags
// CHECK:         scf.forall
// CHECK:           scf.for
// CHECK:             scf.for
// CHECK:             } {quantforge.sram_load}
// CHECK-NEXT:        gpu.barrier
// CHECK:             scf.for
// CHECK:             } {quantforge.compute}
// CHECK-NEXT:        gpu.barrier
// CHECK-NEXT:      }
// CHECK:         } {mapping = [#gpu.block<y>, #gpu.block<x>]}
func.func @manual_semantic_barrier_tags() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index

    scf.forall (%m, %n) = (%c0, %c0) to (%c1, %c1) step (%c1, %c1) {
        scf.for %k = %c0 to %c1 step %c1 {
            scf.for %load = %c0 to %c1 step %c1 {
                scf.yield
            } {quantforge.sram_load}
            scf.for %compute = %c0 to %c1 step %c1 {
                scf.yield
            } {quantforge.compute}
            scf.yield
        }
        scf.forall.in_parallel {
        }
    }
    return
}

// -----------------------------------------------------------------
// Test 2: 4096x4096 matmul — full GPU mapping pipeline
// -----------------------------------------------------------------
// CHECK-LABEL: func.func @matmul_gpu_mapped
//
// 1) Function attributes for block sizes
// CHECK-SAME: quantforge.block_size_x = 32
// CHECK-SAME: quantforge.block_size_y = 2
// CHECK-SAME: quantforge.block_size_z = 2
//
// 2) K-loop with barriers
// CHECK:         scf.forall
// CHECK:           scf.for
// CHECK:             tensor.extract_slice
// CHECK:             tensor.extract_slice
// CHECK:             tensor.extract_slice
// CHECK:             gpu.barrier
// CHECK:             scf.for
// CHECK:               scf.for
// CHECK:                 scf.for
// CHECK:                   scf.for
// CHECK:                     scf.for
// CHECK:                       linalg.matmul
//
// 3) GPU mapping attributes on warp loops are printed after each loop body
//    (inner warp-N loop closes first, then warp-M loop)
// CHECK:               } {mapping = [#gpu.thread<y>]}
// CHECK:             } {mapping = [#gpu.thread<z>]
// CHECK:             gpu.barrier
// CHECK:             scf.yield
//
// 4) GPU mapping attribute on block forall
// CHECK:         } {mapping = [#gpu.block<y>, #gpu.block<x>]}

func.func @matmul_gpu_mapped(
        %A : tensor<4096x4096xf16>,
        %B : tensor<4096x4096xf16>,
        %C : tensor<4096x4096xf16>) -> tensor<4096x4096xf16>
{
    %result = linalg.matmul
        ins(%A, %B : tensor<4096x4096xf16>, tensor<4096x4096xf16>)
        outs(%C    : tensor<4096x4096xf16>)
        -> tensor<4096x4096xf16>
    return %result : tensor<4096x4096xf16>
}

// -----------------------------------------------------------------
// Test 3: all top-level foralls must be block-mapped (no first-match)
// -----------------------------------------------------------------
// CHECK-LABEL: func.func @multi_block_forall_map
// CHECK:         scf.forall
// CHECK:         } {mapping = [#gpu.block<y>, #gpu.block<x>]}
// CHECK:         scf.forall
// CHECK:         } {mapping = [#gpu.block<y>, #gpu.block<x>]}
func.func @multi_block_forall_map() {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index

    scf.forall (%i, %j) = (%c0, %c0) to (%c256, %c256) step (%c128, %c128) {
        scf.forall.in_parallel {
        }
    }
    scf.forall (%m, %n) = (%c0, %c0) to (%c256, %c256) step (%c128, %c128) {
        scf.forall.in_parallel {
        }
    }
    return
}
