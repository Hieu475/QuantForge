// Host program: include/QuantForge/Transforms/WgmmaLayout.h (what the compiler
// emits) against NVIDIA's CuTe definitions. Built by test_wgmma.py.
#include <cstdio>
#include <cutlass/numeric_types.h>
#include <cute/atom/mma_atom.hpp>

#include "QuantForge/Transforms/WgmmaLayout.h"

using namespace cute;
namespace wg = quantforge::wgmma;

struct I {
    int v;
    I operator+(I o) const { return {v + o.v}; }
    I operator+(int c) const { return {v + c}; }
    I operator*(int c) const { return {v * c}; }
    I operator/(int c) const { return {v / c}; }
    I operator%(int c) const { return {v % c}; }
};

int main() {
    int bad = 0;
    // smem operand layout
    auto layout = tile_to_shape(GMMA::Layout_K_INTER_Atom<cutlass::half_t>{},
                                Shape<_64, _16>{});
    alignas(128) static cutlass::half_t mem[wg::kTileElems];
    auto t = make_tensor(make_smem_ptr(mem), layout);
    for (int row = 0; row < 64; ++row)
        for (int k = 0; k < 16; ++k) {
            long cute_off = raw_pointer_cast(&t(row, k)) - mem;
            bad += cute_off != wg::smemElement(I{row}, I{k}).v;
        }
    // descriptor: everything except the start address, which CuTe cannot form on the
    // host (the emulated kernel covers it: it reads smem through that field)
    uint64_t desc = GMMA::make_gmma_desc<GMMA::Major::K>(t);
    bad += (desc & ~uint64_t(0x3fff)) != wg::descriptorHigh();
    // accumulator registers
    auto acc = GMMA::CLayout_64x64{};
    for (int tid = 0; tid < wg::kThreads; ++tid)
        for (int i = 0; i < wg::kRegs; ++i) {
            int at = acc(tid, i);  // column-major index in the 64x64 tile
            bad += at % 64 != wg::accRow(I{tid}, i).v;
            bad += at / 64 != wg::accCol(I{tid}, i).v;
        }
    std::printf("mismatches %d descriptor 0x%016llx\n", bad,
                static_cast<unsigned long long>(desc));
    return bad != 0;
}
