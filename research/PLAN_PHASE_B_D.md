# Kế hoạch chi tiết Giai đoạn B, C, D

Tài liệu này mô tả từng hạng mục: nó là gì, làm như thế nào, kết quả kỳ vọng, cách thực hiện từng bước, và hướng phát triển tiếp theo.
Số đo lấy từ RTX 4050 Laptop (sm_89, 20 SM), ngày 2026-12-09, trừ khi ghi khác. Mọi con số "kỳ vọng" là **giả thuyết cần kiểm chứng**, không phải kết quả đã đạt.

## 0. Hiện trạng làm nền (đã đo)

| Workload | BIR so với Marlin | Ghi chú |
|---|---|---|
| Decode M=1–8 (`bir_gemm_sw`) | ≈ 1,0× | Gần trần đọc weight (~183 GB/s) |
| Decode M=16 (`bir_gemm_mk`) | 0,98–1,01× | |
| Decode M=32 | 0,90–0,92× | |
| Decode M=48–64 | 0,61–0,76× | 225 register/thread, 2 block/SM, tensor pipe ~51 % |
| Prefill M=512–2048 (`bir_gemm_pf`) | 0,78–0,88× | 4096² M=2048: Marlin 1534 µs, BIR 1777 µs (~45 TFLOPS) |

Đã thử và **không có lợi** (đừng lặp lại): 2 hoặc 8 warp cho `bir_gemm_mk`; gom reduction vào một cặp barrier (trung tính); tile prefill 128×128, 96×128, 64×256; Huffman decode (chậm 3,6–4,3×).

Kết luận định hướng: decode nhỏ đã sát giới hạn phần cứng. Hai khoảng cách còn lại (M=48–64 và prefill) đều là bài toán **hiệu suất Tensor Core + áp lực register**, không phải băng thông bộ nhớ.

Quy tắc chung cho mọi hạng mục (bắt buộc trước khi đưa vào mặc định):
1. Đúng kết quả so với tham chiếu (sai số tương đối < 5e-3 như `bir_ab.py`).
2. Chạy được với nhiều stream đồng thời và trong CUDA graph (đã từng gặp race counter split-K và lỗi counter khởi tạo trong capture).
3. `benchmarks/vllm/vllm_greedy_check.py` (mặc định so với `QUANTFORGE_BIR=0`) phải khớp.
4. Đo cold L2 (flush bằng đọc) và warm L2; discard lần đo đầu; A/A check trước A/B; xen kẽ các phía.
5. Mặc định chỉ đổi khi thắng ổn định trên ≥ 2 GPU hoặc có planner tự chọn theo GPU.

---

# GIAI ĐOẠN B — Prefill execution engine

Mục tiêu: `bir_gemm_pf` từ 0,78–0,88× lên ≥ 0,95× Marlin ở M ≥ 512.

## B1. Đo nguyên nhân trước khi viết lại (profiling prefill)

**Là gì:** thu thập số liệu để biết kernel prefill mất thời gian ở đâu, thay vì đoán.

**Làm như thế nào:**
```
ncu --set full -k regex:bir_gemm_pf --launch-skip 2 --launch-count 1 \
    python <script gọi ops.bir_decode(act, w, K, N, cfg, None, 4)>
```
Các metric cần: `sm__pipe_tensor_op_hmma_cycles_active`, `smsp__inst_executed_pipe_lsu`, các stall (`barrier`, `mio_throttle`, `short_scoreboard`, `math_pipe_throttle`, `long_scoreboard`), register/thread, spill (local memory), shared-memory bank conflict (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared`), occupancy thực.
So sánh cạnh Marlin (`-k regex:Marlin`) cùng shape.

**Kết quả mong muốn:** bảng "tỉ lệ thời gian": MMA / dequant ALU / load shared / chờ barrier / chờ global. Quyết định B2–B4 dựa vào bảng này.

**Thực hiện:** viết `benchmarks/ops/pf_profile.py` (đã có mẫu script ở phiên này: `mk_one.py` dạng gọi 1 kernel sau warm-up), chạy cho 3 shape × M ∈ {512, 2048}.

**Hướng tiếp:** nếu tensor pipe < 70 % mà stall lớn là `mio_throttle`/bank conflict → ưu tiên B2 (ldmatrix). Nếu stall là `barrier` → B3. Nếu là wave quantization (grid không chia đều SM) → B4.

## B2. `ldmatrix` thay cho LDS 8 byte, và sắp xếp lại bố cục activation

**Là gì:** hiện mỗi thread đọc A-fragment bằng hai lệnh `ld.shared.v2` (8 byte). `ldmatrix.x4` nạp cả fragment 16×16 trong một lệnh cho cả warp, giảm số lệnh LSU và dễ tránh bank conflict. Marlin dùng ldmatrix.

**Làm như thế nào:** bố cục shared hiện tại hoán vị K để mỗi thread đọc liền 8 byte (`mk_off`). Với ldmatrix cần bố cục chuẩn: hàng 16 byte xoay (XOR swizzle) để 8 địa chỉ hàng của mỗi pha ldmatrix rơi vào 8 nhóm bank khác nhau. Vì weight đã được hoán vị K khi repack (variant 1), phải hoán vị K tương ứng khi **ghi** activation vào shared (cp.async 16 byte thay vì 8 byte), để fragment sau ldmatrix khớp thứ tự K của weight.

**Kết quả mong muốn:** giảm 2× lệnh load shared mỗi mma; tăng tensor pipe active vài điểm phần trăm. Kỳ vọng thận trọng: +3–6 % thông lượng prefill.

**Thực hiện (từng bước):**
1. Prototype độc lập trong `benchmarks/proto/` (như `bir_m64.cu`) với kernel tile 64×128, so ldmatrix với LDS.64 trên cùng weight.
2. Kiểm tra đúng bằng so sánh với kernel cũ (bit-exact vì cùng phép tính fp16, khác thứ tự đọc).
3. Nếu thắng: đưa vào `prefill.cuh` rồi `medium.cuh` (cùng dùng `mk_off`), giữ kernel cũ làm variant để A/B.

**Hướng tiếp:** áp dụng cho `bir_gemm_mk` (có thể giảm stall `mio_throttle`), và là tiền đề của B3 (producer ghi shared theo layout ldmatrix).

## B3. Software pipeline sâu hơn và warp specialization

**Là gì:** tách warp thành *producer* (cp.async activation, có thể cả nạp weight) và *consumer* (dequant + mma), để việc nạp tile kế tiếp chồng lấp hoàn toàn với tính toán tile hiện tại; giảm `__syncthreads` toàn block bằng barrier theo stage (`mbarrier` trên sm_80+ hoặc `cp.async.wait_group` + named barrier `bar.sync id, count`).

**Làm như thế nào:**
- Hiện tại mọi warp vừa cp.async vừa tính, và có một `__syncthreads` mỗi chunk 128-K. Dequant (ALU) và mma (tensor pipe) của cùng warp chạy tuần tự trong chuỗi lệnh; scheduler phải xen kẽ giữa các warp để che.
- Thiết kế mới: 1 warp producer + 4 warp consumer (hoặc 8). Named barrier `full[stage]`/`empty[stage]`. Producer chờ `empty`, issue cp.async, `cp.async.mbarrier.arrive`. Consumer chờ `full`, tính, `arrive` vào `empty`.
- Thêm **dequant trước một bước** (software pipelining ở mức lệnh): dequant fragment k+1 trong khi mma fragment k đang chạy. Cần thêm register cho `bf[8][2]` thứ hai (16 register); phải kiểm tra không spill.

**Kết quả mong muốn:** tensor pipe từ ~50 % lên 65–75 % ở prefill; kỳ vọng thận trọng +5–10 % nhưng **rủi ro cao** (producer warp tốn register/slot; trên sm_89 không có TMA/wgmma nên lợi ích warp specialization nhỏ hơn Hopper).

**Thực hiện:**
1. Bắt đầu từ phần rẻ nhất: dequant trước một bước (không cần producer) — thử trên `prefill.cuh`, đo register và tensor pipe.
2. Thay `__syncthreads` bằng `cp.async.wait_group` + `bar.sync` theo stage; đo stall `barrier`.
3. Chỉ nếu 1–2 chưa đủ mới làm producer/consumer đầy đủ.
4. Mỗi bước là một variant riêng có A/B; dừng khi không còn thắng.

**Hướng tiếp:** nếu thành công trên sm_89, cùng cấu trúc producer/consumer ánh xạ tự nhiên sang Hopper (TMA + mbarrier + wgmma) ở Giai đoạn C.

## B4. Stream-K / persistent CTA và xử lý đuôi wave

**Là gì:** khi số tile không chia hết số "slot" resident, wave cuối nhiều SM nhàn rỗi (ví dụ M=512 chỉ 128 CTA trên ~60 slot → 3 wave, wave cuối ~8 CTA lấp 2/3). *Persistent CTA*: chỉ phóng đúng #SM × (block/SM) CTA, mỗi CTA lấy việc theo vòng lặp. *Stream-K*: chia theo miền K để mọi CTA có lượng MAC bằng nhau, tile dư được nhiều CTA cùng làm và cộng partial.

**Làm như thế nào:**
- Persistent: tile counter toàn cục (`atomicAdd`, reset an toàn cho CUDA graph theo cơ chế counter per-(device, stream) đã có ở `counters()`), CTA lặp đến hết tile. Lợi ích chính: bỏ chi phí khởi chạy block và cho phép xếp tile theo thứ tự tăng L2 reuse (swizzle tile theo nhóm cột).
- Stream-K: tổng công việc = tiles × (K/128) chunk; chia đều cho G CTA; CTA ghi partial của tile biên vào workspace f32, CTA cuối của tile cộng (như `split_reduce` hiện có).

**Kết quả mong muốn:** giảm chênh lệch theo M (kernel hiện bậc thang theo số wave); kỳ vọng +3–8 % tại các M có đuôi wave lớn (ví dụ M=512 trên 20 SM), ít đổi ở M lớn. GPU nhiều SM (3090: 82) lợi nhiều hơn hoặc ít hơn cần đo.

**Thực hiện:**
1. Trước hết **đo mức lãng phí**: với mỗi (M, N, tile) tính `ceil(tiles / slots)` và hiệu suất wave; chỉ làm nếu hiệu suất wave < 85 % ở các shape thực (Qwen 1.5B/7B).
2. Bản rẻ nhất: swizzle thứ tự tile + chọn tile theo planner (B5) để giảm đuôi, chưa cần Stream-K.
3. Persistent với counter; sau đó Stream-K cho tile biên.
4. Kiểm tra bắt buộc: đa stream, CUDA graph, tính xác định (Stream-K cộng theo thứ tự cố định để kết quả bit-giống giữa các lần chạy).

**Hướng tiếp:** cùng cơ chế dùng cho `bir_gemm_mk` ở N lớn/M nhỏ (thay split-K counter hiện tại).

## B5. Planner prefill theo shape (`planners/bir_prefill_plan.py`)

**Là gì:** hiện chọn tile bằng ngưỡng cứng (M ≥ 2048 → 128×256, ngược lại 64×128) và cạnh tranh với kernel biên dịch `w4a16` (ở nhiều shape lớn `w4a16` nhanh hơn `bir_gemm_pf`, ví dụ 4096×12288 M=1024: 2848 so với 2910 µs). Planner nên chọn *giữa các kernel* và tile, theo GPU + shape.

**Làm như thế nào:** theo khung `bir_plan.py`: đo lúc cài weight, lưu cache khoá `(gpu, K, N, bucket M, version)`, candidate = {pf 64×128, pf 128×256, compiled w4a16, Marlin-like nếu có}, đo xen kẽ, warm-up, chọn theo median, loại candidate spill register. Bucket M: 256/512/1024/2048/4096.

**Kết quả mong muốn:** không thua kernel tốt nhất sẵn có ở bất kỳ shape nào (sàn hiệu năng), cải thiện ~3–10 % ở các shape đang chọn nhầm. Chi phí: thời gian khởi động tăng (đo 1 lần, cache).

**Thực hiện:** (1) thêm op `bir_prefill_plan` giống `bir_mk_plan`; (2) test: planner không chọn candidate sai kết quả; (3) kiểm tra cache bất biến khi đổi phiên bản kernel (`_KEY_VERSION`).

**Hướng tiếp:** mở rộng không gian ứng viên khi B2–B4 tạo ra biến thể mới (mỗi biến thể = một candidate, không cần sửa ngưỡng).

**Thứ tự đề xuất Giai đoạn B:** B1 → B5 (rẻ, chắc chắn có lợi) → B2 → B4 → B3.

---

# GIAI ĐOẠN C — Hợp nhất BIR vào compiler MLIR

Mục tiêu dài hạn: compiler tự sinh dataflow register-B thay vì phải viết tay CUDA cho từng biến thể. **Không bắt đầu trước khi B2–B3 cho thấy dataflow nào thắng**, vì compiler chỉ nên mã hoá thứ đã được chứng minh.

Cấu trúc hiện có: `lib/Transforms/RegisterLayoutAwareUnpack.cpp` (unpack INT4 theo layout fragment), `lib/Transforms/EmitWgmmaPass.cpp` (backend wgmma ban đầu), pipeline `quantforge-opt --quantforge-gpu-pipeline` (xem `python/quantforge/PIPELINE.md`).

## C1. Mô hình hoá register fragment trong IR

**Là gì:** thêm khái niệm "fragment nằm trong register" vào dialect `quantforge` thay vì xem mọi toán hạng là tensor/memref. Các op đề xuất (tên là **đề xuất**, chưa tồn tại): `qf.layout` (mô tả hoán vị trong global/register), `qf.unpack` (INT4 → các word), `qf.dequant` (scale/zero), `qf.register_fragment` (kiểu fragment mma), `qf.mma`, `qf.pipeline` (stage, prefetch), `qf.reduce` (chiến lược reduce: shared, shuffle, split-K).

**Làm như thế nào:**
1. Đọc kỹ `include/QuantForge/Dialect/*` và `RegisterLayoutAwareUnpack.cpp` để xem phần nào đã biểu diễn layout.
2. Định nghĩa một *attribute* layout (`#qf.frag_layout<mma16816_b, k_perm=...>`) trước, chưa thêm op. Layout attribute đủ để pass hiện có ghi lại "weight đã hoán vị K như bir_repack variant 1".
3. Thêm kiểu fragment và các op ở mức tối thiểu, mỗi op có verifier và test `lit` (FileCheck-18).

**Kết quả mong muốn:** IR của một GEMM W4A16 mô tả được toàn bộ dataflow của `bir_gemm_sw` (decode) mà chưa cần sinh code mới.

**Hướng tiếp:** C2.

## C2. Pass sinh kernel register-B (decode) từ IR

**Là gì:** lowering từ IR trên sang `gpu`/`nvvm` để sinh kernel tương đương `bir_gemm_sw` (M ≤ 8) — mục tiêu nhỏ nhất, vì kernel này đã gần trần phần cứng nên dễ kiểm chứng "compiler = tay".

**Làm như thế nào:** tái dùng `RegisterLayoutAwareUnpack`; thêm pass chọn *operand swap* (weight vào A, activation vào B khi M ≤ 8); lowering `qf.mma` → `nvvm.mma.sync` (m16n8k16); unroll K và prefetch bằng thanh ghi vòng (`bring[PF]` trong CUDA tay).

**Kết quả mong muốn:** kernel sinh ra đạt ≥ 95 % thời gian của `bir_gemm_sw` ở M=1–8 (đo bằng `bir_ab.py` thêm một "side" compiler). Nếu thấp hơn, đối chiếu SASS bằng `cuobjdump`/ncu `sass__inst_executed_per_opcode` để tìm lệnh thừa (đã từng thấy: index constant opaque tạo `div.u64`, FMA bị LLVM18 NVPTX miscompile khi sink constant — xem memory/workflow).

**Thực hiện:** từng bước nhỏ, mỗi bước có lit test + E2E (`test/E2E`), sau đó A/B cùng benchmark. Lưu ý các giới hạn LLVM 18 (không có `scf.forall`→`gpu.launch`, `gpu-to-llvm` chỉ lower `gpu.alloc` async, `vector.from_elements` không tồn tại).

**Hướng tiếp:** C3.

## C3. Kernel medium/prefill sinh từ compiler

**Là gì:** mở rộng C2 cho in-block K split (medium) và tile lớn có pipeline nhiều stage (prefill).

**Làm như thế nào:** `qf.pipeline` mô tả số stage và nơi đặt barrier; `qf.reduce` chọn shared-memory reduce hoặc split-K counter; planner (B5/`bir_plan.py`) truyền tham số (warp, tile, prefetch, split) thành **attribute** của op để một IR sinh ra nhiều biến thể.

**Kết quả mong muốn:** loại bỏ việc duy trì tay `medium.cuh`/`prefill.cuh` song song với compiler: một nguồn, nhiều cấu hình. Chấp nhận được nếu chậm hơn tay tối đa ~3 %.

**Thực hiện:** chỉ chuyển một kernel khi bản compiler *bằng hoặc hơn* bản tay trên bộ shape chuẩn; giữ bản tay làm fallback đến khi hai bản tương đương trong ≥ 2 release.

**Hướng tiếp:** C4.

## C4. Backend Hopper (wgmma + TMA)

**Là gì:** cùng IR, backend khác cho sm_90: `wgmma.mma_async` thay `mma.sync`, TMA thay `cp.async`, `mbarrier` thay barrier.

**Hiện trạng:** `EmitWgmmaPass.cpp` đã sinh `wgmma.m64n64k16`, kiểm tra layout bằng ptxas và CUTLASS/CuTe, có chế độ `emulate`; **chưa từng chạy trên GPU Hopper thật**, chưa tích hợp planner/vLLM, chưa có TMA.

**Làm như thế nào / thực hiện:**
1. Khi có GPU sm_90 (H100/H200 thuê theo giờ): chạy `test/E2E/test_wgmma.py` (đang skip) để xác nhận lệnh thật cho đúng kết quả.
2. Thêm TMA descriptor + mbarrier và pipeline 3–4 stage.
3. Tích hợp vào planner (chọn backend theo `sm`).
4. Đo với cuBLAS/CUTLASS W4A16 và Marlin trên H100.

**Kết quả mong muốn:** đạt tỉ lệ đỉnh tensor core Hopper hợp lý; mốc đầu: đúng kết quả + ≥ tốc độ backend mma.sync chạy trên cùng máy.

**Hướng tiếp:** không ưu tiên nếu mục tiêu là RTX 4050/3090 (không chạy được wgmma).

---

# GIAI ĐOẠN D — Mở rộng thuật toán

## D1. W4A8 ở batch cao

**Là gì:** weight INT4, activation INT8, dùng INT8 Tensor Core (throughput gấp đôi fp16). Đã có đường chạy; trên RTX 4050 Qwen2.5-1.5B W4A8 đạt 1,01 / 1,11 / 1,16× Marlin ở 128 / 192 / 256 request.

**Làm như thế nào (cải thiện tiếp):**
1. Quantize activation trong kernel (per-token scale) thay vì op riêng, giảm một lượt đọc/ghi bộ nhớ.
2. Hadamard rotation cho activation/weight để giảm outlier: PPL Qwen2.5-1.5B 13,949 → 13,395 nhưng **làm xấu Llama-3.2-3B** → cần cơ chế *bật theo model* (đo PPL trước, chỉ bật khi không tệ hơn ngưỡng).
3. Tích hợp ldmatrix/pipeline của B2–B3 vào kernel INT8.

**Kết quả mong muốn:** giữ lợi thế ≥ 1,1× Marlin ở concurrency cao với PPL tăng ≤ 2 % so với W4A16 cùng calibration.

**Thực hiện:** `w4a8_op.py`, `benchmarks/ops/w4a8_gemm.py`; bộ đánh giá: PPL Wikitext-2, output agreement với W4A16 trên prompt cố định, tokens/s ở 64–256 request; thêm bảng theo model (Qwen 1.5B/7B, Llama 3B/8B).

**Hướng tiếp:** gắn rotation vào bước quantize offline (không tốn thời gian chạy) nếu rotation có thể hợp nhất vào weight của lớp trước.

## D2. Mixed-bit (3-bit/4-bit theo layer) có kernel đóng gói thật

**Là gì:** `research/gptq_bits.py` mới dùng *fake-quant*: PPL toàn 4-bit 12,463; gate/up 3-bit (3,412 bit trung bình) 13,370; QKV/O 3-bit (3,882) 12,977; toàn 3-bit (3,0) 14,476. Chưa có kernel nên chưa biết tokens/s.

**Làm như thế nào:**
1. **Định dạng đóng gói:** 3-bit không chia hết byte; phương án thực dụng: 10 giá trị 3-bit trong 32 bit (2 bit đệm), hoặc 8 giá trị trong 24 bit (3 byte) nạp qua 3 word cho 32 giá trị. Chọn theo chi phí unpack (đã biết: decode bị giới hạn bởi số lệnh/weight, nên unpack 3-bit phải ≤ ~1,3× lệnh của 4-bit).
2. Mỗi layer ghi `bits` vào metadata; planner/op chọn kernel theo `bits` (tham số truyền qua shape tensor, nhớ rằng vLLM trace một lần cho mọi batch).
3. Kernel: biến thể `bir_gemm_sw` với unpack 3-bit; scale/zero giữ nguyên.

**Kết quả mong muốn:** tốc độ decode tỉ lệ theo bit trung bình (decode bị chặn bởi đọc weight): 3,4 bit → khoảng +15–17 % tokens/s so với 4-bit nếu unpack không tốn thêm lệnh; PPL +0,9 như bảng trên. **Nếu unpack 3-bit tốn lệnh làm mất lợi ích băng thông, kết quả có thể là hoà hoặc thua** — cần prototype trước.

**Thực hiện:** (1) prototype kernel 1 layer, đo GB/s và lệnh/weight; (2) nếu ≥ 1,1× thì mới làm repack + quantizer; (3) end-to-end vLLM + PPL thật (không phải fake-quant).

**Hướng tiếp:** thuật toán chọn layer nào hạ bit (Hessian-based sensitivity) thay vì thử tay từng nhóm.

## D3. Structured sparsity (2:4) — nhánh nghiên cứu riêng

**Là gì:** Ampere trở lên có `mma.sp` (sparse tensor core) cho ma trận 2:4, về lý thuyết 2× throughput mma và giảm một nửa dữ liệu weight (kèm metadata chỉ số).

**Làm như thế nào:** (1) prune 2:4 + tinh chỉnh/GPTQ có mặt nạ; (2) định dạng: 2 giá trị INT4 mỗi 4 phần tử + 2 bit chỉ số mỗi giá trị; (3) kernel dùng `mma.sp.sync.aligned.m16n8k32`.

**Kết quả mong muốn:** chỉ có ý nghĩa cho prefill/batch lớn (compute-bound); với decode, tiết kiệm băng thông ~ nhưng metadata ăn bớt. Rủi ro chất lượng lớn: 2:4 trên LLM thường tăng PPL đáng kể nếu không tinh chỉnh.

**Thực hiện:** thí nghiệm nhỏ trước: prune 2:4 một model nhỏ, đo PPL; nếu PPL tăng > ~10 % thì dừng. Kernel chỉ làm sau khi chất lượng chấp nhận được.

**Hướng tiếp:** kết hợp với W4A8 (INT8 sparse mma) nếu chất lượng cho phép.

## D4. Không làm: entropy coding (Huffman)

Đã đo chậm hơn 3,6–4,3× so với unpack INT4 trực tiếp vì ngân sách lệnh của decode. Chỉ xem lại nếu có phương án giải nén theo bảng tra *không rẽ nhánh* và thu băng thông đáng kể (> 1,3×) — hiện không có bằng chứng.

---

# Hạng mục chéo: xác minh benchmark và so sánh Humming

Làm **trước** các tối ưu lớn, vì nó quyết định mục tiêu.

1. **Xác nhận kernel thực sự chạy trong vLLM:** `nsys profile` chạy `benchmarks/vllm/...`; liệt kê kernel theo tổng thời gian: có `bir_gemm_sw`, `bir_gemm_mk`, `w4a16_gemm`, hay `Marlin`? Log "Using MarlinLinearKernel for AutoGPTQLinearMethod" chưa đủ để kết luận.
2. **Chuẩn hoá so sánh Humming:** cùng model, `max_model_len`, `gpu_memory_utilization`, KV-cache, CUDA graph, độ dài prompt, số request. Số hiện có (64 request: QuantForge ≈ 4831, Humming ≈ 5610 tok/s) dùng cấu hình khác nhau, không kết luận được "chậm hơn 16 %".
3. **Metric bắt buộc:** latency kernel p50/p95/p99; TTFT, TPOT, tokens/s; tensor active, issue active; DRAM, L2 hit; occupancy; register, shared, spill; stall barrier/long scoreboard; PPL, output agreement.
4. **Shape bắt buộc:** M ∈ {1,4,8,16}, {24,32,48,64}, {96,128,192,256}, {512,1024,2048}; lớp QKV, O, gate-up, down; cold và warm L2; kernel-level và vLLM end-to-end.

---

# Thứ tự thực hiện đề xuất

| # | Việc | Rủi ro | Giá trị kỳ vọng | Phụ thuộc |
|---|---|---|---|---|
| 1 | Xác minh benchmark (nsys, chuẩn hoá Humming) | thấp | quyết định mục tiêu | — |
| 2 | B1 profiling prefill | thấp | chọn hướng B2–B4 | — |
| 3 | B5 planner prefill | thấp | sàn hiệu năng, +3–10 % một số shape | B1 |
| 4 | B2 ldmatrix (prefill rồi medium) | trung bình | +3–6 %, giảm stall mio | B1 |
| 5 | B4 persistent/Stream-K (sau khi đo wave) | trung bình | +3–8 % ở M có đuôi wave | B1 |
| 6 | B3 pipeline sâu/warp specialization | cao | +5–10 % (không chắc) | B2 |
| 7 | D1 W4A8 hoàn thiện | trung bình | lợi thế ở concurrency cao | B2–B3 (tuỳ chọn) |
| 8 | D2 mixed-bit: prototype kernel 3-bit | trung bình | +15 % decode nếu unpack rẻ | — |
| 9 | C1–C3 hợp nhất compiler | cao, dài hạn | một nguồn kernel | kết quả B |
| 10 | C4 Hopper | cần phần cứng | ngoài mục tiêu 4050/3090 | GPU sm_90 |
| 11 | D3 sparsity | cao | nghiên cứu | thử chất lượng trước |

Nguyên tắc dừng: mỗi hạng mục có *cổng quyết định* (con số cần đạt trong prototype) trước khi đầu tư tiếp; nếu không đạt thì ghi kết quả âm vào CHANGELOG/memory và chuyển sang hạng mục sau.

---

# Cập nhật kết quả đo (2026-12-10)

- **Hạng mục chéo (xác minh vLLM): xong.** nsys xác nhận ở 64 request GEMM lượng tử là `bir_gemm_mk` (38 %), `bir_gemm_pf` (25 %), không có kernel Marlin nào chạy dù log in "MarlinLinearKernel". Cùng phiên, Qwen2.5-1.5B GPTQ-Int4: QuantForge / Marlin = 1,00 / 0,98 / 0,98 / 0,87 ở 1 / 16 / 32 / 64 request. Chi tiết: `benchmarks/results/rtx4050_verify/README.md`. Humming không chạy được trong môi trường này.
- **B1 (profiling) làm cho cả medium và prefill.** `bir_gemm_mk` 64 hàng: 6,0M lệnh, trong đó 40 % vòng lặp là tính địa chỉ `cp.async`; issue chỉ 30 %, tensor pipe 52 %, 8 warp/SM. Đã sửa (con trỏ tăng dần, `cp.async` có predicate): -21 % lệnh, vLLM 64 request 4980 → ~5140 tok/s (0,87 → 0,90 Marlin). Prefill: cùng sửa, +3–8 % ở nhiều shape.
- **B2 (ldmatrix) đã được thí nghiệm chặn trên: không đáng.** Thay hai `LDS.64` + 4 `MOV` bằng một `LDS.128` (kết quả sai, chỉ đo giờ) chỉ nhanh hơn 2–4 % ở tile 128×256 và chậm hơn ở tile 64×128. Marlin dùng ít lệnh hơn 30 % và chạy persistent 1 block/SM (tensor pipe 87 % so với 77 %), nhưng giảm lệnh một mình không đủ.
- **Còn lại để thu hẹp khoảng cách prefill:** persistent/Stream-K (B4) và software pipelining (B3) vẫn chưa thử; đo ncu cho thấy `math_pipe_throttle` 48 % (tensor pipe bận) và `wait` 21 %, tương tự Marlin, nên khác biệt nằm ở khoảng trống tensor pipe giữa các chunk (barrier, 1 block/SM).
- **Medium, biến thể NH=2 (32 cột/warp, 16 warp/SM):** thắng 6–8 % ở 33–48 hàng trên 4096², hòa/thua ở shape khác. Giữ làm variant 8 để planner thử sau, không bật mặc định.

## Cập nhật 2 (2026-12-10): B5 xong, thêm tile 3

- **B5 planner prefill: xong** (`planners/bir_plan.plan_prefill`, op `bir_pf_plan`, test `test_pf_plan_is_measured_cached_and_used`). Ứng viên: tile 1 (64×128), 2 (128×256, cần N % 256 == 0), 3 (64×128, 2 stage, tối đa 168 register → 3 block/SM, 12 warp/SM). Tile 3 thắng 4–8 % ở các bucket M ≤ 1536 trên cả bốn shape đo (RTX 4050); tile 2 thắng ở M ≥ 2048. Kernel-level cải thiện nhưng vLLM Qwen 1.5B prefill (chunk 4096 token) không đổi trong nhiễu (10,4k tok/s; Marlin 11,9k = 0,88×), vì phần lớn thời gian ở M=4096 nơi tile 3 không giúp. Lợi ích sẽ thấy với chunk nhỏ hơn / batch hỗn hợp và layer lớn (7B); chưa đo trên 3090.
- **Chưa làm:** B3 (pipeline sâu, warp specialization) và B4 (persistent/Stream-K). Dữ liệu hiện có: ở M=2048 tile 2 có tensor pipe 77 % so với 87 % của Marlin (persistent, 1 block/SM, ít hơn 30 % lệnh); thí nghiệm giảm lệnh cho thấy ≤ 4 %, nên khoảng cách còn lại nằm ở khoảng trống tensor pipe giữa các chunk, đó là chỗ B3/B4 phải đánh vào.

## Cập nhật 3 (2026-12-10): D2, prototype kernel 3-bit — qua cổng

`benchmarks/proto/bir_bits.cu` (build: `nvcc -arch=sm_89 -O3 -std=c++17 bir_bits.cu`, chạy `./bir_bits K N rows`): cùng kernel register-B của `bir_warm.cu`, thêm `BITS=3`. Định dạng: mỗi thread mỗi bước k16 có 96 bit = 3 word — hai word giữ 2 bit thấp của 16 cặp giá trị (cặp lo/hi cách nhau 16 bit để dùng chung mẹo `0x6400` của dequant), một word giữ bit cao; 4 bước k16 = 12 word = 3 lần nạp `uint4` thẳng hàng, nên đọc vẫn coalesced. Unpack tốn 2 shift + 2 lop3 + hsub + hmul mỗi cặp (4-bit: 1 shift + 1 lop3 + hsub + hmul). Kết quả đúng (sai số 1e-4, như 4-bit).

RTX 4050, thời gian 3-bit / 4-bit, weight đọc từ DRAM (cold, giống decode thật) và từ L2 (warm, bị giới hạn bởi ALU):

| rows | shape | cold | warm |
|---|---|---|---|
| 16 | 4096×4096 | 0,71 | 1,12 |
| 16 | 4096×12288 | 0,78 | — (weight 25 MB > L2) |
| 16 | 11008×4096 | 0,78 | 1,20 |
| 16 | 1536×8960 | 0,80 | 1,12 |
| 32 | 4096×4096 | 0,85 | 1,06 |
| 64 | 4096×4096 | 1,01 | 1,03 |

Kết luận: tỉ lệ byte lý tưởng là 0,75; ở 16 hàng đạt 0,71–0,80 (unpack đắt hơn 12–20 % khi ALU là giới hạn nhưng decode thật bị chặn bởi DRAM nên không thấy), ở 32 hàng còn 0,85, ở 64 hàng hết lợi (ALU/tensor là giới hạn). Cổng của D2 ("≥ 1,1× ở decode") đạt: 1,25–1,4× ở ≤ 16 hàng với toàn bộ layer 3-bit. Kết hợp bảng PPL mixed-bit (gate/up 3-bit: 3,41 bit trung bình, +0,9 PPL) thì mức tăng tốc thực chỉ khoảng 4/3,41 ≈ 1,15–1,17× cho decode nếu chỉ hạ một phần layer, trước chi phí scale/zero metadata (không đổi).

**Bước tiếp theo (chưa làm, cần quyết định):** (1) định dạng đóng gói + repack 3-bit trong `bir_repack` (variant mới) và kernel `bir_gemm_sw`/`bir_gemm_mk` template theo BITS; (2) quantizer GPTQ 3-bit theo layer (`gptq.py`, `research/gptq_bits.py`) và định dạng checkpoint có bits mỗi layer; (3) plugin vLLM đọc bits mỗi layer và chọn kernel qua shape tensor; (4) PPL thật + tokens/s end-to-end. vLLM loader chuẩn không đọc GPTQ 3-bit trộn bit nên cần checkpoint riêng.

## Cập nhật 4 (2026-12-10): D2 đã chạy end-to-end trong vLLM

Đã làm: repack 3-bit (variant 2, int8 tensor, 3 từ 32-bit mỗi bước k16), `bir_gemm_sw` / `bir_gemm_mk` có tham số BITS, M > 64 dequant f16 + cuBLAS
(chưa có kernel prefill 3-bit), planner K-split riêng cho 3-bit, `bits_of` trong quantizer GPTQ, `--bits3` trong `make_gptq_checkpoint.py`,
`qf_bits3` trong `quantization_config`, plugin đọc và repack.

Một layer (weight cold, CUDA graph): 3-bit / 4-bit = 0.77-0.85 ở 1-32 hàng, 1.15-1.18 ở 64 hàng.

Qwen2.5-1.5B-Instruct, vLLM, RTX 4050 (PPL wikitext-2, 40 cửa sổ x 512; tok/s theo batch 1/4/16/32/64):

| cấu hình | PPL | tok/s |
|---|---|---|
| tất cả 4-bit | 12.606 | 136 / 517 / 1881 / 3336 / 4909 |
| gate/up 3-bit | 13.846 | 140 / 541 / 1990 / 3496 / 4681 |
| q/k/v/o 3-bit | 13.235 | 140 / 547 / 2018 / 3506 / 4817 |

Kết luận: q/k/v/o 3-bit tốt hơn gate/up 3-bit (PPL thấp hơn 0.6, nhanh hơn một chút) nhưng vẫn +0.63 PPL (5%) để được +3-7% tok/s ở batch 1-32,
và batch 64 chậm hơn 2%. Lợi ích chính là bộ nhớ (-25% các layer đó), không phải tốc độ. Chưa chạy `vllm_greedy_check` cho checkpoint mixed:
NVML của máy lỗi "Driver/library version mismatch" (userspace 595.112, kernel module 595.99), vLLM không nhận platform cho đến khi reboot/nạp lại driver.
Việc còn lại: kernel prefill 3-bit (bỏ dequant + cuBLAS ở M > 64), greedy check sau khi sửa driver, thử trên RTX 3090.

### Đo lại sau reboot (driver 595.112.07, 2 vòng đảo thứ tự, trung bình)

PPL giống hệt: 12.606 / 13.846 / 13.235. tok/s batch 1/4/16/32/64:

| cấu hình | tok/s | so với 4-bit |
|---|---|---|
| tất cả 4-bit | 142 / 552 / 2058 / 3562 / 5009 | - |
| gate/up 3-bit | 154 / 598 / 2182 / 3680 / 4824 | +8 / +8 / +6 / +3 / -4 % |
| q/k/v/o 3-bit | 144 / 558 / 2059 / 3549 / 4904 | +1 / +1 / 0 / 0 / -2 % |

Thay cho nhận định ở trên: q/k/v/o 3-bit gần như KHÔNG nhanh hơn 4-bit (lần đo đầu +3-7% không lặp lại được); chỉ gate/up 3-bit có tăng tốc thật, giá +1.24 PPL.

Greedy check (18 prompt x 64 token), mỗi checkpoint chạy hai đường (mặc định `mk` và `QUANTFORGE_BIR_MAX_ROWS=8`, tức dequant + cuBLAS cho 3-bit):
giống hệt 14/18 (4-bit), 16/18 (gate/up), 16/18 (q/k/v/o); mọi chỗ lệch có khoảng cách top-2 <= 0.0156 (gần hòa). Đạt. Test: 507 passed, 12 skipped.

## Cập nhật 5 (2026-12-10): split-K cho kernel prefill

`bir_gemm_pf` trước đây không chia K: ở 65..256 hàng, layer hẹp chỉ có 8-24 CTA (down_proj 8960x1536 ở 128 hàng: 159 us, Marlin 87). Thêm biến thể SPLIT
(lưới z = S, lát K không cần đều, block cuối cộng fp32), cfg = tile + 8 * S, planner đo S trong {2,3,4,5,6,8} tới 384 hàng, bucket hàng 5 -> 7.
down_proj ở 128 hàng: 159 -> 109 us. Mọi layer prefill giờ đạt 0.80-0.90x Marlin (`benchmarks/ops/bir_vs_marlin.py`).

vLLM, Qwen2.5-1.5B GPTQ sym, A/B cùng phiên (bật/tắt thay đổi): batch 128 5876 -> 6411 tok/s (+9%), 256 6803 -> 6880 (+1%), 64 không đổi.
So với Marlin (2 vòng đảo thứ tự): 64: 0.91, 128: 0.89, 256: 0.88. Greedy check đạt (15/18 giống hệt giữa có/không plan, lệch đều gần hòa).

Còn lại: khoảng cách đều 10-20% mỗi layer ở 128+ hàng (không phải do số CTA); ở 49..64 hàng `pf` nhanh hơn `mk` trên gate_up 1536x17920 (110 vs 117 us),
planner của `mk` có thể chọn `pf` cho shape đó.

## Cập nhật 6 (2026-12-10): profile kernel prefill bằng ncu

1536x1536, 128 hàng, `pf` (MT=2) so với Marlin: 32.96 / 26.88 us, lệnh 1.14M / 0.69M, tensor pipe 46% / 61%. Trên mỗi `hmma`, `pf` dùng 1.00 hmul2
(Marlin 0.52), 1.37 lop3 (0.66), 1.62 imad (0.38; 1.07 là `IMAD.MOV` xếp toán hạng). Stall: `pf` chờ ở lop3 đầu của dequant và ở ldg nạp B.

Đã thử và đo:
- Thêm tile MT=4 64x256 (cfg 4): +2-3% mỗi layer ở >= 256 hàng; vLLM batch 256 6830 -> 7090 tok/s (+3.8%), 128 không đổi, greedy 18/18 giống hệt. GIỮ.
- Tile MT=4 128x128, tile 64x256 8 warp: chậm hơn ở mọi shape, bỏ (giảm số lệnh hay thêm warp đều không phải nút thắt).
- Khoảng cách nạp trước B 6 / 8 / 12 bước thay cho 4: không đổi, bỏ.

Kết luận: khoảng cách còn lại 0.80-0.90x mỗi layer không sửa được bằng chỉnh tham số tile; cần đổi cấu trúc (nạp A bằng ldmatrix để bỏ IMAD.MOV,
đã đo trước đây <= 4%; hoặc kernel persistent như Marlin).

## Cập nhật 7 (2026-12-10): thử hướng cấu trúc cho kernel prefill

- Kernel persistent (kiểu Marlin, để cân bằng tải): KHÔNG làm. Đo trước: ở shape có đúng 20 tile (1 CTA mỗi SM) `pf` chỉ đạt 0.75x Marlin, thấp nhất bảng;
  shape có số tile là bội của 20 không tốt hơn. Mất cân bằng tải không phải nguyên nhân.
- Nạp B vào shared memory bằng cp.async như Marlin (cfg 5 / 6 = tile 1 / 3 có staging): ở shape ít tile nhanh hơn nhiều (1536x1280, 128 hàng:
  27.5 -> 21.7 us; 896x1152, 256 hàng: 1.14x Marlin). Với 4 shape của Qwen2.5-1.5B gần như không đổi. Bản 8 warp (64x256) không thắng ở đâu, đã bỏ.
- vLLM, A/B cùng phiên: Qwen2.5-0.5B batch 128 14007 -> 14440 tok/s (+3%), 64 và 256 không đổi; 1.5B không đổi. Marlin: 0.5B 11741 / 15373 / 16984,
  1.5B 5822 / 7194 / 7776. Greedy 0.5B: 18/18 giống hệt.

## Cập nhật 8 (2026-12-10): D1, W4A8 trên 4 model

Đã thử trước: cho W4A8 chạy kernel `bir` ở batch nhỏ -> KHÔNG đáng: kernel decode sẵn có của W4A8 ngang `bir` ở <= 16 hàng, kernel INT8 nhanh hơn
`bir` tới 25% ở 64 hàng; chỉ down_proj 8960x1536 lợi 16-26% (cần thêm một bản weight).

PPL (wikitext-2, 40 cửa sổ x 512; W4A8 là GPTQ của repo, calibration 128 x 512):

| model | W4A16 | W4A8 | W4A8 + rotation |
|---|---|---|---|
| Qwen2.5-0.5B | 21.372 (GPTQ-Int4 HF) | 20.366 | 18.716 |
| Qwen2.5-1.5B | 13.636 (HF); 12.606 (GPTQ của repo) | 12.864 | 12.331 |
| Qwen2.5-3B | 11.604 (HF) | 11.839 | 11.149 |
| Llama-3.2-3B | 16.405 (GPTQ của repo) | 16.537 | 16.377 |

tok/s vLLM so với Marlin (cùng phiên, 2 vòng đảo thứ tự), 16 / 64 / 128 / 256 request:

| model | W4A8 + rotation | W4A16 |
|---|---|---|
| Qwen2.5-0.5B | 0.95 / 0.98 / 1.03 / 1.10 | |
| Qwen2.5-1.5B | 0.94 / 0.98 / 1.02 / 1.17 | |
| Qwen2.5-3B | 0.92 / 1.01 / 1.03 / 1.25 | 0.99 / 0.84 / 0.86 / 0.88 |
| Llama-3.2-3B | 0.91 / 0.97 / 1.02 / 1.06 | 1.00 / 0.85 / 0.85 / 0.85 |

tok/s tuyệt đối (Marlin; W4A16; W4A8): 3B 1208/3559/4168/4392; 1193/2999/3594/3861; 1114/3606/4304/5481.
Llama 1105/3252/3711/2910; 1101/2752/3164/2459; 1000/3156/3785/3083.

Sửa số cũ: 3B và Llama trước đây đo ở `gpu_memory_utilization=0.55`, KV cache không đủ (Llama chỉ ~3500 token, tức ~24 request), nên các mốc
đông request đo hàng đợi chứ không đo kernel. Số trên dùng `QF_GPU_UTIL=0.66 QF_KV=fp8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` cho cả ba bên.
Llama ở 0.66 có ~19k token KV nên mốc 256 vẫn chỉ chạy ~135 request cùng lúc.
- 0.72 trở lên: hết VRAM lúc khởi tạo. 0.66 không có expandable_segments: W4A16/W4A8 hết VRAM lúc chạy (611 MiB bị phân mảnh), Marlin chạy được.
- Ghi chú cũ nói `expandable_segments` làm sweep Llama không ra kết quả là sai (không tái hiện được).
- Marlin trong vLLM 0.25.1 không nạp GPTQ 4-bit bất đối xứng, nên Llama dùng checkpoint `--sym` (chưa đo PPL của bản này).

Kết luận D1: W4A8 + rotation cho PPL tốt nhất ở cả 4 model (Llama: ngang). tok/s: chậm hơn Marlin 5-9% ở 16 request, ngang ở 64-128, nhanh hơn 6-25% ở 256.
W4A16 trên hai model 3B còn chậm hơn Marlin 12-15% ở 64-256 request.
Còn lại: output agreement, đo trên GPU nhiều bộ nhớ hơn (3090).

## Cập nhật 9 (2026-12-10): W4A16 chậm ở đâu trên model 3B

Theo từng lớp (shape của Llama-3.2-3B và Qwen2.5-3B, so Marlin): 16 hàng ngang; 64 hàng (`mk`) 0.72-0.81x ở lớp lớn; 128-256 hàng (`pf`) 0.79-0.87x.

`mk`, ncu 64x3072x16384: 12.5 triệu lệnh so với 6.1 triệu của Marlin, cùng số warp và cùng DRAM; Marlin bị chặn bởi tensor core, `mk` bởi số lệnh.
Đã thử, không giữ: nạp toán hạng A bằng 4 LDS.32 (bỏ 32 MOV mỗi chunk) chậm đi 0-4%; giữ hằng 0x64006400 trong thanh ghi tối đa +1%;
2 / 8 warp hoặc chia đôi cột đều không hơn bản 4 warp. Mẹo dequant của Marlin (nibble lẻ không dịch bit) cần zero point cố định.
Thu hẹp khoảng cách này cần viết lại vòng lặp trong, không phải chỉnh lẻ.

Lỗi chọn tile đã sửa: nhóm 97..192 hàng đo ở 160 hàng, nên ở 128 hàng chọn nhầm. Tách thành 97..128 (đo 128) và 129..192 (đo 160).
Ở 128 hàng: 3072x3072 0.66x -> 0.84x, 3072x16384 0.79x -> 0.85x, 1536x1536 0.81x -> 0.89x, không shape nào chậm đi (112..192 hàng, 12 shape).
vLLM 128 request, A/B 2 vòng: Llama-3.2-3B +2.2% (3245 -> 3316 tok/s); Qwen 3B và 1.5B không đổi (trong +-1.5%).

## Cập nhật 10 (2026-12-10): một kernel register-B duy nhất (nhánh dev/w4a16-kernel-v2)

Viết lại vòng lặp trong (`runtime/bir/gemm.cuh`) và dùng nó cho mọi số hàng, 4-bit và 3-bit, thay 4 kernel cũ.
Mỗi block: 2 dải cột 64 x 2 warp chia K; trọng số theo thứ tự K tự nhiên; activation nạp một lần qua L1 (`cp.async.ca`); scale và zero point
đóng gói 2 giá trị trên một thanh ghi, lấy nửa bằng operand selector; nibble lẻ không dịch bit (một FMA). Planner chỉ còn chọn số lát K.

Nguyên nhân gốc của khoảng cách ở Cập nhật 9: kernel cũ dùng 226-249 / 255 thanh ghi, phải tính lại hằng và MOV liên tục.
Dùng `.cg` cho activation (bỏ qua L1) làm chậm hẳn: mọi block cùng SM đọc lại cùng dữ liệu.

So Marlin, RTX 4050, trọng số lạnh, 6 shape 3B (3072x3072/5120/16384, 8192x3072, 2048x22016, 11008x2048):

| Số hàng | 1-32 | 48-64 | 80 / 160 | 96-128 | 256-4096 |
|---|---|---|---|---|---|
| Tỉ lệ (Marlin = 1) | 0.93-1.06 | 0.84-1.00 | 0.79-1.11 | 0.76-1.18 | 0.89-0.96 |

Bảng gộp hai lần đo: 1-32 và 256-4096 đo trước khi thêm chia K không đều, 48-256 đo sau.
Yếu nhất còn lại: 80 và 160 hàng (khối chia theo tile 16 hàng nên thừa chỗ).
3-bit / 4-bit trên kernel mới: 0.80-0.85 ở 1-16 hàng, 1.00-1.08 ở 64-256 hàng.
vLLM 0.25.1, greedy check so với main (18 prompt x 64 token): Llama-3.2-3B 18/18 giống hệt, Qwen2.5-1.5B 18/18, Qwen2.5-3B 17/18
(1 prompt lệch từ token 41).

Tok/s, 16 / 64 / 128 / 256 request, W4A16, cùng một phiên (main và kernel mới: trung bình 2 lượt xen kẽ, riêng 1.5B 1 lượt; Marlin 1 lượt):

| Model | main | kernel mới | Marlin | kernel mới / Marlin |
|---|---|---|---|---|
| Llama-3.2-3B | 1087 / 2798 / 3311 / 2635 | 1104 / 3025 / 3554 / 2811 | 1107 / 3291 / 3823 / 3005 | 1.00 / 0.92 / 0.93 / 0.94 |
| Qwen2.5-3B | 1129 / 2934 / 3487 / 3789 | 1173 / 3526 / 3887 / 4137 | 1211 / 3612 / 4242 / 4524 | 0.97 / 0.98 / 0.92 / 0.91 |
| Qwen2.5-1.5B | 2053 / 5468 / 6815 / 7546 | 2043 / 6043 / 7178 / 7791 | 2081 / 6003 / 7597 / 8301 | 0.98 / 1.01 / 0.94 / 0.94 |

Một lượt kernel mới trước đó (Llama) thoát lỗi, log bị ghi đè; 5 lượt sau có kernel mới đều chạy trọn, chưa tái hiện được.
