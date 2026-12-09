// RUN: quantforge-opt --quantforge-simplify-index-math=tile-k=128 --quantforge-vectorize-global-loads --canonicalize --cse %s | FileCheck %s

// The K index of a split-K slice is `row of the tile + K loop variable + affine.apply(slice * K/S)`. The offset is a multiple of the K tile, so all
// rows of a tile belong to one quantisation group and must share one scale load. The divisibility analysis did not look into `affine.apply`: the
// group index was then expanded to a signed floordiv per row, and every row of the tile loaded the scales (and zero points) again.

// CHECK-LABEL: func.func @rows_of_a_split_slice_share_the_scale_load
// CHECK:         gpu.launch
// CHECK:         scf.for
// CHECK:           vector.load %{{.*}} : memref<28x3584xf16>, vector<8xf16>
// CHECK-NOT:       vector.load %{{.*}} : memref<28x3584xf16>
// CHECK-NOT:       arith.divsi
// CHECK:           gpu.terminator
func.func @rows_of_a_split_slice_share_the_scale_load(%scale: memref<28x3584xf16>, %o: memref<64xf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %c1792 = arith.constant 1792 : index
    gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c2)
                          threads(%tx, %ty, %tz) in (%sx = %c32, %sy = %c1, %sz = %c1) {
        %slice = affine.apply affine_map<(d0) -> (d0 * 1792)>(%bz)
        scf.for %iv = %c0 to %c1792 step %c128 {
            %col = arith.muli %tx, %c8 : index
            // row 0 of the K tile
            %k0 = arith.addi %iv, %slice : index
            %g0 = affine.apply affine_map<(d0) -> (d0 floordiv 128)>(%k0)
            // row 1 of the K tile
            %k1a = arith.addi %c1, %iv : index
            %k1 = arith.addi %k1a, %slice : index
            %g1 = affine.apply affine_map<(d0) -> (d0 floordiv 128)>(%k1)
            %s00 = memref.load %scale[%g0, %col] : memref<28x3584xf16>
            %i1 = arith.addi %col, %c1 : index
            %s01 = memref.load %scale[%g0, %i1] : memref<28x3584xf16>
            %i2 = arith.addi %col, %c2 : index
            %s02 = memref.load %scale[%g0, %i2] : memref<28x3584xf16>
            %c3 = arith.constant 3 : index
            %i3 = arith.addi %col, %c3 : index
            %s03 = memref.load %scale[%g0, %i3] : memref<28x3584xf16>
            %c4 = arith.constant 4 : index
            %i4 = arith.addi %col, %c4 : index
            %s04 = memref.load %scale[%g0, %i4] : memref<28x3584xf16>
            %c5 = arith.constant 5 : index
            %i5 = arith.addi %col, %c5 : index
            %s05 = memref.load %scale[%g0, %i5] : memref<28x3584xf16>
            %c6 = arith.constant 6 : index
            %i6 = arith.addi %col, %c6 : index
            %s06 = memref.load %scale[%g0, %i6] : memref<28x3584xf16>
            %c7 = arith.constant 7 : index
            %i7 = arith.addi %col, %c7 : index
            %s07 = memref.load %scale[%g0, %i7] : memref<28x3584xf16>
            %s10 = memref.load %scale[%g1, %col] : memref<28x3584xf16>
            %s11 = memref.load %scale[%g1, %i1] : memref<28x3584xf16>
            %s12 = memref.load %scale[%g1, %i2] : memref<28x3584xf16>
            %s13 = memref.load %scale[%g1, %i3] : memref<28x3584xf16>
            %s14 = memref.load %scale[%g1, %i4] : memref<28x3584xf16>
            %s15 = memref.load %scale[%g1, %i5] : memref<28x3584xf16>
            %s16 = memref.load %scale[%g1, %i6] : memref<28x3584xf16>
            %s17 = memref.load %scale[%g1, %i7] : memref<28x3584xf16>
            %a0 = arith.mulf %s00, %s10 : f16
            %a1 = arith.mulf %s01, %s11 : f16
            %a2 = arith.mulf %s02, %s12 : f16
            %a3 = arith.mulf %s03, %s13 : f16
            %a4 = arith.mulf %s04, %s14 : f16
            %a5 = arith.mulf %s05, %s15 : f16
            %a6 = arith.mulf %s06, %s16 : f16
            %a7 = arith.mulf %s07, %s17 : f16
            %b0 = arith.addf %a0, %a1 : f16
            %b1 = arith.addf %a2, %a3 : f16
            %b2 = arith.addf %a4, %a5 : f16
            %b3 = arith.addf %a6, %a7 : f16
            %d0 = arith.addf %b0, %b1 : f16
            %d1 = arith.addf %b2, %b3 : f16
            %sum = arith.addf %d0, %d1 : f16
            memref.store %sum, %o[%tx] : memref<64xf16>
        }
        gpu.terminator
    }
    return
}
