//===- WgmmaLayout.h - operand layouts of wgmma.m64n64k16.f32.f16.f16 -----===//
//
// One definition of the layouts, templated on the value type: the emit-wgmma
// pass evaluates it on IR values, test/E2E/wgmma_cutlass_check.cpp on integers
// against CUTLASS/CuTe. Needs only +, *, /, % on V (all values non-negative).
//
// Smem operands (A and B) are K-major, SWIZZLE_NONE: 8x8 core matrices of f16
// (16-byte rows). For a 64x16 tile the 8 cores of k = 0..7 come first, then the
// 8 of k = 8..15.
//
//===----------------------------------------------------------------------===//
#ifndef QUANTFORGE_TRANSFORMS_WGMMALAYOUT_H
#define QUANTFORGE_TRANSFORMS_WGMMALAYOUT_H

#include <cstdint>

namespace quantforge {
namespace wgmma {

constexpr int kM = 64, kN = 64, kK = 16;
constexpr int kThreads = 128;
constexpr int kRegs = 32;            // accumulator registers per thread
constexpr int kStrideBytes = 128;    // from one 8-row core matrix to the next
constexpr int kLeadingBytes = 1024;  // from k = 0..7 to k = 8..15
constexpr int kTileElems = 64 * 16;  // f16 elements of one smem operand

/// f16 element offset of (row, k) in a smem operand tile.
template <class V> V smemElement(V row, V k) {
    return (row % 8) * 8 + (row / 8) * (kStrideBytes / 2) + k % 8 +
           (k / 8) * (kLeadingBytes / 2);
}

/// Output row / column held by accumulator register `i` of thread `tid`.
template <class V> V accRow(V tid, int i) {
    return (tid % 32) / 4 + (tid / 32) * 16 + ((i / 2) % 2) * 8;
}
template <class V> V accCol(V tid, int i) {
    return (tid % 4) * 2 + (i % 2 + (i / 4) * 8);
}

/// 64-bit matrix descriptor without the start address (bits [0,14), in units of
/// 16 bytes). Layout type bits [62,64) = 0 (SWIZZLE_NONE).
constexpr uint64_t descriptorHigh() {
    return (uint64_t(kLeadingBytes >> 4) << 16) |
           (uint64_t(kStrideBytes >> 4) << 32);
}

} // namespace wgmma
} // namespace quantforge

#endif
