---
title: Tensor core FP8 trên GPU laptop: nhanh gấp đôi trên giấy, không nhanh hơn trong một model
date: 2026-11-20
order: 7
summary: Tensor core FP8 của Ada cho một GEMM trần được bao nhiêu, một layer FP8 W8A8 dựng trên cuBLASLt, chất lượng của nó, và vì sao prefill cả model không nhanh hơn fp16.
---

[Bài về FP8](03-fp8-without-hardware.html) lưu *weight* ở FP8 và vẫn nhân bằng fp16. Dòng GeForce RTX 40 có tensor core nhân trực tiếp các toán hạng FP8, nên bước tự nhiên tiếp theo là **W8A8**: lượng tử hóa cả activation sang FP8 và chạy GEMM trên các core đó. Bài này là nghiên cứu khả thi và kết quả (âm) của nó.

## Phần cứng làm được gì

`torch._scaled_mm` gọi GEMM FP8 của cuBLASLt. Thông lượng GEMM trần trên card này, ổn định, so với GEMM cuBLAS fp16:

| M x N x K | fp16 | FP8 | tăng tốc |
|---|--:|--:|--:|
| 512 x 4096 x 4096 | 37.0 TFLOP/s | 77.4 | 2.09x |
| 2048 x 4096 x 4096 | 38.0 | 72.6 | 1.91x |
| 4096 x 4096 x 4096 | 37.8 | 72.7 | 1.92x |

Đính chính (2026-11-21): phiên bản đầu của bảng này có mốc fp16 là 28 TFLOP/s, đo trước khi GPU laptop đạt xung ổn định, làm tỷ lệ bị thổi phồng (2.64x ở 512 hàng). Đo lại khi GPU đã được làm nóng và hai kernel chạy xen kẽ qua ba vòng: fp16 37 đến 38 TFLOP/s, FP8 72 đến 77, tức **1.9 đến 2.1 lần**. Dòng 2048 x 11008 x 4096 chưa được đo lại nên bị bỏ. Các kết luận bên dưới không đổi.

Vậy các core FP8 nhanh gấp khoảng hai lần: có thật, và nhiều hơn những gì kernel W4A16 đạt được ở cỡ prefill (khoảng 0.85 của Marlin, tức khoảng tốc độ fp16).

## Layer

`FP8W8A8Linear` (`quantize_model(model, "fp8_w8a8")`) lưu weight FP8 E4M3 với scale theo kênh đầu ra và lượng tử hóa activation tức thời với scale theo token. Hai chi tiết mỗi cái tốn của tôi một giờ:

* chế độ scale theo hàng của `_scaled_mm` không có trên sm_89 (nó âm thầm trả số sai trong test của tôi), nên phép nhân chạy với scale tensor đơn vị và hai vector scale được áp sau;
* **các tích FP8 thô tràn fp16**: |x| và |w| tới 448 và K = 4096 cho tổng gần 10^8, nên GEMM phải cho ra f32 và scale được áp lên đó; phiên bản đầu của tôi yêu cầu kết quả f16 và test in ra `inf`.

Không do compiler sinh: backend NVPTX của LLVM 18 không phát được lệnh `mma` FP8, nên layer này là tích hợp cuBLASLt, không phải kernel QuantForge.

## Chất lượng ổn

Perplexity Wikitext-2 trên toàn tập test: Qwen2.5-0.5B fp16 18.79, FP8 W8A8 19.10 (scale theo tensor: 19.04), INT4 round-to-nearest 22.91. Llama-3.2-1B fp16 17.91, FP8 W8A8 18.13. FP8 giữ độ chính xác tương đối qua các độ lớn khác nhau, nên một scale cho cả tensor cũng chạy được; cái giá là khoảng 0.2 đến 0.3 điểm perplexity.

## Tốc độ thì không

Prefill Qwen2.5-0.5B (một lượt forward, tốt nhất trong 10 lần):

| biến thể | 1 x 2048 token | 8 x 512 token | perplexity |
|---|--:|--:|--:|
| fp16 | 108 ms | 214 ms | 18.79 |
| INT4 (QuantForge) | 127 ms | 255 ms | 22.91 |
| FP8 W8A8, scale theo token / theo kênh | 117 ms | 236 ms | 19.10 |
| FP8 W8A8, một scale cho mỗi tensor | 103 ms | 326 ms | 19.04 |

Không có mức tăng. Theo từng layer bức tranh thất thường: với đầu vào 2048 token, layer FP8 mất từ 0.35 đến 1.5 lần thời gian của layer fp16 tùy shape. Vì sao:

1. **GEMM chỉ là một phần của layer.** GEMM FP8 trần của layer 2048 x 896 x 4864 mất 0.24 ms so với 0.43 ms ở fp16, nhưng lượng tử hóa activation (một phép rút gọn và một lượt theo phần tử) và scale lại kết quả f32 (ghi 40 MB rồi đọc lại) tốn thêm 0.25 đến 0.45 ms. Ở các cỡ layer này chi phí phụ lớn bằng phần tiết kiệm được.
2. **Attention, norm và phần còn lại vẫn ở fp16**, và với model 0.5B chúng chiếm tỷ trọng lớn của lượt forward.
3. Biến thể một scale để cuBLASLt áp scale ngay trong GEMM, bỏ được lượt rescale, nhưng tốc độ của nó phụ thuộc vào shape theo cách tôi không dự đoán được (4864 x 896 chậm gấp ba so với biến thể theo token).

## Cần gì để làm được

Một mức tăng tốc thật cần gộp việc lượng tử hóa activation vào nơi sinh ra activation (hoặc vào phần mở đầu của GEMM) và gộp epilogue scale vào lệnh store của GEMM, đúng loại gộp mà compiler này làm cho dequantisation và hàm kích hoạt. Nó cần lệnh `mma` FP8, mảnh còn thiếu trong toolchain này. Cho đến lúc đó layer này hữu ích vì **bộ nhớ** (một nửa số byte weight của fp16) và chất lượng, và làm baseline cho một đường compiler tương lai, không phải vì tốc độ. Với decode batch 1, kernel INT4 vẫn tốt hơn nhiều: weight FP8 gấp đôi số byte của INT4.

## Cập nhật: tensor core INT8 cho được gì (2026-11-21)

Câu hỏi tự nhiên sau kết quả FP8 là liệu compiler, vốn *có thể* phát lệnh `mma` INT8 (LLVM 18 có lệnh này, chỉ thiếu lệnh FP8), có làm tốt hơn không. Ba phép đo.

**1. Phần cứng.** Một microbenchmark chỉ dùng thanh ghi cho các lệnh `mma.sync` (`benchmarks/ops/mma_peak.cu`, 16 warp mỗi SM, không có lưu lượng bộ nhớ), RTX 4050:

| lệnh | đỉnh | so với fp16 / tích lũy fp32 |
|---|--:|--:|
| vào fp16, tích lũy fp32 (`m16n8k16`) | 44.1 TFLOP/s | 1.00x |
| vào fp16, tích lũy fp16 | 48.1 | 1.09x |
| **vào int8, tích lũy int32 (`m16n8k32`)** | **88.2 TOPS** | **2.00x** |
| vào fp8 e4m3, tích lũy fp32 | 96.2 | 2.18x |

cuBLAS fp16 đạt 37 đến 38 trên 44 (85 phần trăm). INT8 là đúng gấp đôi, và là một lệnh mà compiler này đã có thể nhắm tới.

**2. Thư viện.** `torch._int_mm` ban đầu cho 22 đến 24 TOPS, *chậm hơn* fp16, trông như ngõ cụt. Đó là hiệu ứng bố cục: với B theo cột (`weight.t()` của weight `[out, in]` theo hàng đúng là như vậy) cuBLASLt đạt **80 đến 83 TOPS, gấp 2.1 đến 2.2 lần fp16**; với B theo hàng nó âm thầm đi vào đường chậm. Một lời nhắc rằng con số của thư viện là nói về một đường đi, không phải về phần cứng.

**3. Layer và cả model.** `INT8W8A8Linear` (scale theo kênh cho weight, scale động theo token cho activation, cuBLASLt cho phép nhân) cư xử y như layer FP8: 1.44x fp16 với layer 2048 x 4096 x 4096, 0.74 đến 0.96x với các layer nhỏ của model 0.5B, vì lượng tử hóa activation và epilogue scale tốn khoảng 0.4 ms quanh một GEMM 0.86 ms. Prefill cả model 2048 token: Qwen2.5-0.5B 95.8 ms so với 86.3 ms ở fp16 (0.90x), Llama-3.2-1B 166.6 so với 178.5 ms (1.07x). Chất lượng chấp nhận được và ngang FP8: perplexity wikitext-2 19.20 so với 18.79 (+0.41) và 18.23 so với 17.91 (+0.33).

Vậy mức gấp đôi tồn tại trong lệnh và trong GEMM của thư viện, và bị mất ở các bước quanh nó. Đó là lý lẽ cho một kernel INT8 **do compiler sinh** với epilogue (scale hàng, scale cột, bias, lưu f16) gộp vào lệnh store, và lượng tử hóa activation gộp vào nơi sinh ra activation; khi gộp cả hai, phép tính ở trên gợi ý khoảng 1.0 ms thay vì 1.29 ms cho layer rộng 4096, tức 1.8x fp16, và một biến thể W4A8 (weight int4 nới sang int8, scale nhóm áp lên tổng riêng int32) cũng sẽ giảm một nửa công việc dequantisation của kernel W4A16 hiện tại. Chưa cái nào được xây; đó là cách hứa hẹn nhất để thắng cuBLAS ở chế độ bị giới hạn bởi tính toán, với độ chính xác (smoothing / xoay cho W4A8) là rủi ro chính.

## Cập nhật 2: kernel INT8 của chính compiler (2026-11-21)

Phép tính của lần cập nhật trước nói rằng mức 2x bị mất quanh GEMM, nên điều đầu tiên cần biết là đường Tensor Core của compiler có tiến gần đỉnh của lệnh không. Tôi đẩy một GEMM `i8 x i8 -> i32` thuần (`linalg.matmul_transpose_b`, B dạng `[N, K]` vì `ldmatrix` không chuyển vị được dữ liệu 8-bit) qua pipeline hiện có. Nó cần ba thay đổi nhỏ, một phát hiện về cấu hình và một sửa lỗi:

* matmul đã vector hóa là `contract(extsi a, extsi b, acc)`, và phần hạ xuống nvgpu từ chối `extsi`: `populateFoldArithExtensionPatterns` của LLVM 18 chỉ gộp `extf`, nên pass vector hóa có thêm một mẫu gộp các phép mở rộng số nguyên vào contraction (khoảng 20 dòng);
* lệnh là `m16n8k16` s8 (không nhanh hơn fp16); một tùy chọn pipeline mới `thread-tile-k=32` chọn `m16n8k32`;
* lần chạy đầu chết vì `misaligned address`: padding shared memory 8 phần tử là 16 byte với f16 nhưng 8 byte với int8, nên một hàng của tile không còn căn 16 byte cho `ldmatrix`; `smem-pad=16` sửa nó;
* pass ghi đè (`accumulate=false`) chỉ biết accumulator f32 và âm thầm vẫn cộng dồn vào C với i32; giờ nó xử lý cả hai. Tôi phát hiện ra vì chính test của tôi điền sẵn giá trị vào đầu ra.
* **sweep tìm ra một lỗi thật**: 48 trên 180 tổ hợp block / warp / tile K cho kết quả sai (75, 50 hoặc 100 phần trăm đầu ra), kể cả những cái trông nhanh nhất ở 60 TOPS. Bản đồ đầu ra theo từng fragment cho thấy các tile n8 xen kẽ bị sai; IR nvgpu của một cấu hình tốt và một cấu hình xấu giống hệt nhau về cấu trúc, nhưng ở cấu hình xấu tile B trong shared memory là `memref<64x64xi8>` với block N bằng 128. Pass đưa lên shared memory nhận diện tile toán hạng theo hình dạng, `[M-tile x K]` cho A và `[K x N-tile]` cho B, còn B chuyển vị là `[N-tile x K]`: nó chỉ được nhận ra khi block N tình cờ bằng block M hoặc warp M, nếu không thì pass đưa tile *warp* vào một buffer dùng chung cho mọi warp. Mở rộng phép kiểm tra hình dạng một dòng là sửa được; cùng sweep đó giờ cho 174 đúng tuyệt đối và 6 lỗi biên dịch rõ ràng (vượt ngân sách shared memory), không còn kết quả sai, và một test hồi quy phủ các tổ hợp từng sai.

Kết quả, mọi đầu ra **khớp từng bit** với cuBLASLt (RTX 4050, GPU được làm nóng, chế độ ghi đè, `benchmarks/ops/int8_gemm_probe.py`):

| shape (M x K x N) | INT8 do compiler sinh | cuBLASLt INT8 | cuBLAS fp16 | so với fp16 | so với cuBLASLt |
|---|--:|--:|--:|--:|--:|
| 2048 x 4096 x 4096 | 61.7 TOPS | 69.9 | 38.5 | **1.60x** | 0.88x |
| 4096 x 4096 x 4096 | 64.8 | 77.0 | 38.0 | **1.70x** | 0.84x |
| 512 x 4096 x 4096 | 50.0 | 58.5 | 36.4 | 1.37x | 0.85x |
| 2048 x 4096 x 11008 (swizzle 16) | 59.6 | 77.5 | 38.3 | **1.56x** | 0.77x |
| 2048 x 4864 x 896 | 54.5 | 52.5 | 35.3 | 1.54x | **1.04x** |
| 2048 x 896 x 4864 | 38.6 | 56.1 | 35.1 | 1.10x | 0.69x |
| 2048 x 1536 x 8960 | 51.2 | 64.1 | 36.6 | 1.40x | 0.80x |

Biên dịch từ cùng bộ máy với kernel W4A16, với schedule chọn từ sweep 129 tổ hợp đều đúng tuyệt đối, nó đạt 59 đến 65 TOPS ở các shape lớn (ba phần tư đỉnh 88 TOPS của lệnh, 77 đến 88 phần trăm cuBLASLt, và vượt nó ở một shape) và **nhanh hơn cuBLAS fp16 từ 1.1 đến 1.7 lần ở mọi shape đã thử**. Weight lớn hơn L2 cần `block-swizzle=16` (2048 x 4096 x 11008: từ 21.7 lên 59.6 TOPS), một lời nhắc rằng thứ tự block quan trọng ngang tile.

Cái nó không phải là: một GEMM int32 thô, không có scale, không có epilogue và không có lượng tử hóa activation, nên chưa phải một layer và chưa phải mức tăng tốc nào người dùng thấy được. Hai lưu ý: các shape K nhỏ bị kìm bởi đầu ra int32 (4 byte mỗi phần tử), thứ mà một epilogue lưu f16 gộp sẽ giảm một nửa; và chỉ có một GPU, sm_89. Các bước tiếp theo là những bước phép tính đã nêu: gộp scale hàng / cột và bias vào lệnh store, và lượng tử hóa activation trong kernel sinh ra nó; rồi W4A8.

## Cập nhật 3: gộp dequantisation, và cả model (2026-11-21)

Một GEMM int32 thô chưa phải một layer: đầu ra phải thành f16 với scale hàng (của activation), scale cột (của weight) và bias. Là một kernel riêng thì nó tốn vòng đi về của int32: với layer 2048 x 4096 x 4096 là 33 MB ghi rồi đọc lại, tốn thời gian bằng khoảng một phần tư GEMM. Compiler đã gộp một activation (relu, silu, swiglu) vào lệnh store cuối cùng của các accumulator; một loại epilogue mới, `int8-dequant`, làm điều tương tự cho `y = f16(c * sx[m] * sw[n] + bias[n])`. Chương trình vẫn bình thường về mặt ngữ nghĩa, một `matmul` rồi một `linalg.generic` theo phần tử; pass viết lại mọi lệnh store accumulator `vector<2xi32>` thành cặp đã chuyển đổi, ghi bằng một lệnh store 4 byte, và xóa kernel theo phần tử cùng buffer int32. Khớp từng bit với tham chiếu f32, có và không có bias, và là một kernel trong test FileCheck.

**Một bài học về đo lường.** Benchmark đầu tiên nói kernel hợp nhất *chậm hơn* GEMM thô (1.93 ms so với 1.13 ms cho 2048 x 4096 x 4096). `ncu` nói không phải vậy (1.21 so với 1.25 ms, và DRAM ghi giảm một nửa). Thời gian thiết bị của profiler (1.09 ms) so với thời gian wall mỗi lần gọi (2.05 ms) chỉ ra mili giây còn thiếu nằm ở phía host: phần cấp phát của buffer int32 vẫn còn sau phép viết lại vì các `subview` chết còn trỏ vào nó, nên mỗi lần gọi đều `cudaMalloc` rồi `cudaFree` 33 MB. Xóa các subview chết là hết. Chỉ việc so thời gian thiết bị với thời gian wall mới cho thấy kernel chưa bao giờ là vấn đề.

GEMM cộng dequantisation, một lần launch, ra f16 (RTX 4050, GPU được làm nóng; cột fp16 là GEMM thường không có scale):

| shape (M x K x N) | cuBLAS fp16 | chỉ GEMM int32 | GEMM + dequant hợp nhất | so với fp16 |
|---|--:|--:|--:|--:|
| 2048 x 4096 x 4096 | 1.70 ms | 1.05 | 1.10 | **1.54x** |
| 4096 x 4096 x 4096 | 3.66 | 2.18 | 2.02 | **1.81x** |
| 2048 x 4096 x 11008 | 4.92 | 3.12 | 3.00 | 1.64x |
| 2048 x 4864 x 896 | 0.51 | 0.34 | 0.31 | 1.61x |
| 2048 x 1536 x 8960 | 1.55 | 1.07 | 0.96 | 1.62x |
| 2048 x 896 x 4864 | 0.51 | 0.45 | 0.40 | 1.29x |
| 512 x 4096 x 4096 | 0.47 | 0.36 | 0.33 | 1.43x |

Kernel hợp nhất còn nhanh hơn GEMM int32 thô, vì nó ghi một nửa số byte, và các shape K nhỏ vốn yếu nhất khi là GEMM thô giờ được lợi nhiều nhất từ epilogue.

**Cả model.** `quantize_model(model, "int8_w8a8")` giờ dùng kernel này: activation được lượng tử hóa theo token (một lượt elementwise đã biên dịch), weight theo kênh đầu ra, GEMM và dequantisation là kernel đã biên dịch; các layer có N hoặc K không khớp tile của nó quay về cuBLASLt. Prefill 2048 token, cùng một lần chạy, fp16 so với INT8 đã biên dịch (và so với đường cuBLASLt trước đó):

| model | fp16 | INT8, đường cuBLASLt | INT8, kernel hợp nhất đã biên dịch | perplexity (fp16 -> INT8) |
|---|--:|--:|--:|--:|
| Qwen2.5-0.5B | 87.0 ms | 95.5 (0.91x) | 79.3 (**1.10x**) | 18.79 -> 19.20 |
| Llama-3.2-1B | 178.5 | 166.5 (1.07x) | 151.7 (**1.18x**) | 17.91 -> 18.23 |
| Qwen2.5-1.5B | 236.1 | 218.8 (1.08x) | 196.7 (**1.20x**) | 12.66 -> 13.06 |

Vậy cùng phép tính mà cuBLASLt không biến được thành mức tăng cả model lại là mức tăng tốc prefill 10 đến 20 phần trăm khi epilogue được gộp trong compiler. Nó thấp xa hơn mức 1.5 đến 1.7x của GEMM, và phép tính nói vì sao: attention, các norm, head (giữ ở fp16: với model 0.5B nó khoảng một phần sáu thời gian fp16), lượt lượng tử hóa activation và overhead host của một layer Python đều không được đụng tới. Các bước tiếp theo hiển nhiên là gộp lượng tử hóa activation vào nơi sinh ra activation, lượng tử hóa luôn head, và một biến thể W4A8 giảm một nửa số byte weight; cái giá về chất lượng (0.3 đến 0.4 điểm perplexity cho INT8 thuần theo token / theo kênh) là thứ cần theo dõi.

## Cập nhật 4: dùng chung lượng tử hóa, một bản profile, và hai cái bẫy đo lường (2026-11-21)

**Dùng chung lượng tử hóa activation.** q, k và v đọc cùng một activation, gate và up cũng vậy; mỗi layer đều lượng tử hóa lại chúng. `quantize_model(..., "int8_w8a8")` giờ gộp chúng (một layer dùng chung đầu vào: một lượt lượng tử hóa, một GEMM rộng hơn, mỗi layer gốc lấy phần của mình). Nó chỉ tăng 1 đến 3 phần trăm prefill (0.5B: 80.6 lên 81.1 ms, trong sai số; Llama-3.2-1B 155.2 xuống 151.8; Qwen2.5-1.5B 203.5 xuống 201.3), nên việc lượng tử hóa lặp lại không phải là chỗ mất thời gian. Một lỗi của tôi trên đường đi: layer dùng chung giữ đầu ra của lần gọi cuối, khoảng 80 MB mỗi layer với gate / up ở 4096 hàng, làm model hết bộ nhớ; chúng được giải phóng ngay khi mọi phần đã được lấy, và một test so sánh đầu ra của model gộp và không gộp.

**Thời gian đi đâu** (Qwen2.5-0.5B, một lượt prefill 2048 token, thời gian thiết bị của kernel):

| | fp16 | INT8 |
|---|--:|--:|
| GEMM của các layer | 41.4 ms | **28.3** (1.46x) |
| `lm_head` (giữ ở fp16) | 14.3 | 14.3 |
| norm, rotary, silu x up, residual, lượng tử hóa... | 24.1 | 31.7 (+7.6 cho lượng tử hóa) |
| attention | 6.0 | 5.7 |

GEMM thật sự nhanh hơn 1.46x; điều ngăn cả model theo kịp là 24 ms, 28 phần trăm prefill fp16, là các phép theo phần tử của một model Hugging Face chạy eager, thứ không kernel GEMM nào đụng tới (engine suy luận gộp chúng), cộng một head mà prefill thật còn không tính cho mọi vị trí. Bản thân lượt lượng tử hóa tốn 7.6 ms; `torch.compile` đã làm nó thành một kernel ở mức 1.1 lần lý tưởng của một lượt bộ nhớ, nên một kernel viết tay không giúp được gì; chỉ việc gộp nó vào nơi sinh ra activation mới giúp (một kernel `silu(gate) * up` rồi lượng tử hóa, cho đầu vào của `down_proj`, là mảnh đơn lẻ lớn nhất: khoảng 5 ms ở đây).

**Hai cái bẫy đo lường.** (1) Một sweep `block-swizzle` đo từng biến thể ở một thời điểm khác nhau nói rằng swizzle giúp mọi shape layer từ 3 đến 28 phần trăm. Các vòng xen kẽ của mọi biến thể trong một phiên nói điều khác: nó nhanh hơn 2.3x với weight lớn hơn L2 (2048 x 2048 x 16384: 5.8 xuống 2.5 ms) và chậm hơn 12 đến 14 phần trăm với weight vừa trong L2 (2048 x 4096 x 4096), nên quy tắc giờ dựa trên kích thước. Xung nhịp của GPU laptop trôi 10 phần trăm giữa các lần đo, nhiều hơn phần lớn các khác biệt tôi đang cố đo. Phép gộp đầu vào dùng chung trước đó đã làm lộ ra điều này theo chiều ngược lại: với ngưỡng cũ, weight gate / up được nới rộng của Llama-3.2-1B (33.6 MB, ngay dưới ngưỡng) chạy không swizzle với thời gian gấp 2.9 lần và làm model chậm đi 32 phần trăm, cho đến khi tôi đo riêng shape đó. (2) Các bảng trong bài này đến từ các phiên khác nhau; hãy so sánh các cột trong cùng một hàng, đừng bao giờ so giữa các bảng.

Chưa làm, và vì sao: lượng tử hóa head (prefill thật chỉ cần vị trí cuối), W4A8 (giảm một nửa số byte weight nhưng cần phép đổi tỷ lệ int32 sang float theo từng nhóm ngay trong vòng K, một cách tích lũy mới trong compiler), và lượng tử hóa `silu * up` gộp, vốn là một kernel cho một họ model.

## Cập nhật 5: W4A8, và lý do tôi đưa ra để không làm nó là sai (2026-11-21)

Cập nhật 4 nói W4A8 "cần phép đổi tỷ lệ int32 sang float theo từng nhóm ngay trong vòng K, một cách tích lũy mới trong compiler". Không cần, nếu cách lượng tử hóa được thiết kế cho nó. *Lượng tử hóa lũy tiến* của QServe làm được: weight trước hết được lượng tử hóa sang INT8 với một scale float cho mỗi kênh đầu ra, rồi weight INT8 đó được lượng tử hóa sang INT4 theo nhóm 128 với scale **nguyên** (1 đến 16) và zero point nguyên. Weight mà tensor core cần là `(nibble - zero) * group_scale`, lại là một int8, nên nó dựng được trong thanh ghi lúc nạp tile, phép tích lũy vẫn là một int32 trên toàn bộ K, và scale float duy nhất còn lại là scale theo kênh trong epilogue đã có. Không phải đổi gì ở compiler.

**Kernel là một producer, không phải một pass.** Chương trình là một `linalg.generic` tính weight int8 từ các nibble đã đóng gói (`n, k` đọc byte `k / 2`, chọn nibble theo `k mod 2`, trừ zero point của nhóm, nhân với scale của nhóm; toàn bộ trong `i8`), rồi đến `matmul_transpose_b` và phép lưu `int8-dequant` của Cập nhật 3. Pass hợp nhất producer viết cho việc dequantise INT4 hóa ra không riêng cho nó: mọi phép store có backward slice thuần đều được tính lại tại các lần load của GEMM. Nó biên dịch được ngay lần đầu, khớp từng bit với tham chiếu số nguyên, trong **một kernel** (`W4A8GemmDq`). Weight là lưu lượng weight duy nhất: 4 bit mỗi weight.

**Lượng tử hóa, và một cái bẫy chất lượng.** Phiên bản đầu của tôi dùng dải 4-bit đối xứng theo nhóm, và model tệ hơn INT4 thường rất nhiều (perplexity Qwen2.5-0.5B 28.9 so với 22.9). Tôi đã đổ cho scale nhóm nguyên; chọn nó theo từng nhóm bằng bình phương sai số nhỏ nhất thay vì làm tròn lên chỉ đưa Qwen xuống 28.0 và Llama-3.2-1B không đổi. Thí nghiệm tách riêng tìm ra nguyên nhân: thay weight bằng giá trị dequantise và giữ activation ở fp16, INT4 đối xứng với scale *float* đã cho 26.3, bất đối xứng cho 22.9. INT4 của thư viện luôn có zero point theo nhóm; tôi đã bỏ nó để tiết kiệm một tensor. Với zero point nguyên theo nhóm (phép tìm chỉ giữ các cặp (scale, zero) mà `(q - z) * s` vẫn nằm trong int8, vì số học 8-bit của kernel bị quấn vòng chứ không bão hòa) riêng weight cho 23.1 và cả lớp W4A8 cho 23.7 (Qwen2.5-0.5B), 22.06 (Llama-3.2-1B, so với 22.28 của INT4 W4A16 với head INT8). Vậy chất lượng là của INT4, không tốt hơn.

**Tốc độ** (kernel, các vòng xen kẽ trong một phiên, L2 được xả, `benchmarks/ops/w4a8_gemm.py`):

| shape (M x K x N) | cuBLAS fp16 | QF W4A16 | QF INT8 W8A8 | **QF W4A8** | W4A8 so với fp16 / W4A16 / INT8 |
|---|--:|--:|--:|--:|--:|
| 2048 x 4096 x 4096 | 1424 us | 1767 | 966 | **1286** (53 TOPS) | 1.11x / 1.37x / 0.75x |
| 2048 x 4096 x 11008 | 4359 | 5455 | 2630 | **3709** | 1.18x / 1.47x / 0.71x |
| 2048 x 11008 x 4096 | 4649 | 5031 | 2618 | **3682** | 1.26x / 1.37x / 0.71x |
| 2048 x 896 x 4864 | 449 | 711 | 304 | **381** | 1.18x / 1.87x / 0.80x |
| 2048 x 2048 x 8192 | 1639 | 2062 | 1022 | **1304** | 1.26x / 1.58x / 0.78x |

Nó vượt cuBLAS fp16 và kernel W4A16 ở prefill, và chậm hơn kernel INT8 từ 20 đến 30 phần trăm: việc giải nén là công việc ALU trong vòng nạp tile, lặp lại cho mỗi khối hàng, và producer tổng quát là mã vô hướng (một phép giải nén vector hóa như của đường W4A16 là việc nên thử tiếp theo).

Cả model, prefill 2048 token, head ở fp16, bốn biến thể của mỗi model trong một phiên (`benchmarks/hf/hf_fp8_w8a8.py`):

| model | fp16 | INT4 W4A16 (+ head INT8) | INT8 W8A8 | **W4A8** |
|---|--:|--:|--:|--:|
| Qwen2.5-0.5B, ms (so với fp16) | 87.7 | 105.4 (0.83x) | 79.5 (1.10x) | **87.0 (1.01x)** |
| perplexity / bộ nhớ GPU | 18.79 / 1.01 GB | 22.91 / 0.67 | 19.20 / 0.64 | **23.72 / 0.47** |
| Llama-3.2-1B, ms | 184.2 | 210.1 (0.88x) | 152.2 (1.21x) | **172.7 (1.07x)** |
| perplexity / bộ nhớ GPU | 17.91 / 2.48 GB | 22.28 / 1.40 | 18.23 / 1.51 | **22.06 / 1.05** |
| Qwen2.5-1.5B, ms | 243.1 | hết bộ nhớ trong benchmark này | 199.6 (1.22x) | **233.5 (1.04x)** |
| perplexity / bộ nhớ GPU | 12.66 / 3.10 GB | | 13.06 / 1.79 | **14.70 / 1.19** |

(Biến thể INT4 W4A16 của 1.5B hết bộ nhớ trong benchmark Hugging Face nên không có số cho nó; các hàng 1.5B của những biến thể khác được chạy mỗi biến thể một tiến trình.) Tóm tắt trung thực: **W4A8 là bản thay thế cho lớp INT4 W4A16 ở prefill, giữ nguyên chất lượng** (nhanh hơn 1.2x với cùng số bit và gần cùng perplexity), và là định dạng nhỏ nhất ở đây, nhưng ở mức cả model nó chỉ chạm tốc độ fp16 vì 28 phần trăm prefill đó không phải GEMM; khi có thể chi thêm 1.5 lần bộ nhớ, INT8 W8A8 vừa nhanh hơn vừa tốt hơn W4A8 1.6 điểm perplexity ở model 1.5B (13.06 so với 14.70). Decode không đổi (bị giới hạn bởi băng thông: kernel W4A16 đã đọc cùng số byte). Weight đến từ việc lượng tử hóa model fp16 bằng làm tròn gần nhất; bù sai số kiểu GPTQ trên định dạng này chưa làm.

Test: `test_w4a8_quantisation_never_overflows_int8_and_the_linear_matches_its_reference` (weight nguyên nằm trong int8 với đầu vào nhiều outlier, lớp đã biên dịch bằng tham chiếu số nguyên tới mức làm tròn f16) và `test_w4a8_shared_input_fusion_gives_the_same_model_output`.

**Cập nhật 5b: GPTQ cho W4A8.** Làm tròn gần nhất để W4A8 thua INT4 W4A16 từ 0.3 đến 0.8 điểm perplexity ở hai trong ba model, nên tôi viết GPTQ cho định dạng này (`gptq_quantize_weight_w4a8`, `quantize_model_gptq(..., fmt="w4a8")`): weight được chia cho scale theo kênh để nằm trong bước int8, và với mỗi nhóm 128 cột, cặp (scale, zero point) nguyên được chọn từ các weight *đã được cập nhật bởi phần bù sai số của các cột trước*; phần còn lại là bù sai số từng cột như thường lệ với thừa số Cholesky của nghịch đảo Hessian. Perplexity wikitext-2 test, head fp16 ở mọi cột, 128 cửa sổ hiệu chỉnh 512 token:

| model | fp16 | INT4 W4A16 RTN | INT4 W4A16 GPTQ | W4A8 RTN | **W4A8 GPTQ** |
|---|--:|--:|--:|--:|--:|
| Qwen2.5-0.5B | 18.79 | 22.91 | 20.45 | 23.72 | **21.06** |
| Llama-3.2-1B | 17.91 | 22.28 | 20.21 | 22.06 | **19.91** |
| Qwen2.5-1.5B | 12.66 | 14.29 | 13.37 | 14.70 | **13.68** |

GPTQ lấy lại 2.0 đến 2.7 điểm ở các model nhỏ và 1.0 ở model 1.5B, việc lượng tử hóa mất 49 đến 135 giây. W4A8 với GPTQ thua INT4 GPTQ 0.3 đến 0.6 ở các model Qwen và *hơn* 0.3 ở Llama-3.2-1B, nơi scale nguyên cùng phép tìm kiếm tình cờ khớp hơn; tôi sẽ không suy diễn thêm từ một model. (Với head fp16, INT4 W4A16 của 1.5B đo được 14.29; biến thể ở bảng trước dùng head INT8 và hết bộ nhớ trong benchmark đó.) Các lớp có kích thước không chia hết cho 128 giữ nguyên dense; `act_order` và tùy chọn thu hẹp dải không có cho định dạng này. Test: `test_gptq_w4a8_beats_the_w4a8_rtn_on_the_layer_output_error` (sai số đầu ra dưới 0.8 của RTN, tôn trọng dải int8) và một lần chạy end-to-end trên Llama nhỏ. `benchmarks/hf/w4a8_gptq.py` tái tạo bảng này.

**Cập nhật 5c: các lần load weight không vector hóa được.** PTX của kernel W4A8 có 80 lệnh `ld.global.u8` vô hướng cho mỗi tile, trong khi 16 lệnh `ld.global.u32` là đủ. Nguyên nhân là cách tôi viết producer: đọc byte đóng gói qua affine map `k floordiv 2` khiến MLIR mở ra thành chuỗi chia sàn có dấu (`cmpi slt`, `subi`, `select`, `divsi`...), còn pass đơn giản hóa chỉ số, thứ cho phép bộ vector hóa load thấy "các byte liên tiếp", chỉ hiểu `divui` / `remui` không dấu. Đọc bằng `tensor.extract` tại `arith.divui %k, 2` đã sửa được, mà không đụng vào compiler: **kernel nhanh hơn 7 phần trăm**. Kernel, cùng phương pháp như bảng trên: 2048 x 4096 x 4096 1189 us (58 TOPS), 4096 x 11008 3484 us, 11008 x 4096 3539 us, 896 x 4864 355 us, 2048 x 8192 1187 us, tức 1.19 đến 1.40x cuBLAS fp16, 1.33 đến 2.02x kernel W4A16 và 0.74 đến 0.86x kernel INT8. Prefill cả model (2048 token, mỗi biến thể một tiến trình): Qwen2.5-0.5B 86.4 ms fp16, 76.5 INT8 (1.13x), **83.6 W4A8 (1.03x)**; Llama-3.2-1B 176.5, 149.8 (1.18x), **164.8 (1.07x)**; Qwen2.5-1.5B 231.8, 193.0 (1.20x), **210.9 (1.10x)**; perplexity không đổi. `ncu` cho thấy kernel giờ bị giới hạn bởi tốc độ phát lệnh với số lệnh gấp 3.7 lần kernel INT8: số học 8-bit vẫn chạy trong thanh ghi 16-bit rồi đóng gói lại bằng `bfi`. Làm nó trên từ 32-bit đã nạp (tích nibble nhân scale tối đa 240 nên bốn byte không bao giờ nhớ sang nhau, và một phép trừ SWAR xử lý zero point) sẽ giảm khoảng bốn lần, nhưng đó là một pattern C++ cho một kernel và chỉ đáng khoảng 3 phần trăm prefill cả model, nên tôi dừng ở đây.

## Cập nhật 6: gộp `silu * up` vào bước lượng tử hóa (2026-11-21)

Profile ở Cập nhật 4 nói mảnh đơn lẻ lớn nhất còn nằm ngoài các GEMM là `silu(gate) * up` rồi đến lượng tử hóa đầu vào của `down_proj`, và tôi ước tính khoảng 5 ms cho model 0.5B. Đầu ra gate / up là `[số hàng, 2 x 4864]` fp16; chạy eager thì activation đọc nó và ghi tích (hai kernel elementwise), rồi bộ lượng tử hóa đọc tích để lấy max theo hàng và đọc lần nữa để chia và làm tròn. `_silu_mul_quantize` làm tất cả trong một hàm đã biên dịch (float32 bên trong, ra int8 và scale theo token), và `_fuse_int8` cài nó làm forward của MLP khi gate, up và down là lớp INT8 hoặc W4A8; với 16 hàng trở xuống, hoặc lớp mà kernel đã biên dịch không nhận, đường chung chạy. Test: đầu ra model gộp bằng đầu ra của đường chung cho cả hai định dạng, ở 64 và 8 hàng.

Mức tăng đo được gấp đôi ước tính của tôi. Prefill 2048 token cả model, mỗi biến thể một tiến trình, fp16 đo lại ở cuối khi GPU đã nóng (89.2 / 182.7 / 240.6 ms; xung nhịp phiên này chậm hơn 3 phần trăm so với các bảng trước, nên chỉ so sánh trong bảng này):

| model | INT8, trước | INT8 có gộp | W4A8, trước | W4A8 có gộp | perplexity (INT8 / W4A8) |
|---|--:|--:|--:|--:|--:|
| Qwen2.5-0.5B | 83.3 ms (1.07x) | **73.2 (1.22x)** | 89.0 (1.00x) | **73.6 (1.21x)** | 19.196 -> 19.201 / 23.715 -> 23.714 |
| Llama-3.2-1B | 154.2 (1.18x) | **143.1 (1.28x)** | 169.5 (1.08x) | **157.5 (1.16x)** | 18.233 -> 18.235 / 22.063 -> 22.057 |
| Qwen2.5-1.5B | 199.8 (1.20x) | **177.5 (1.36x)** | 218.4 (1.10x) | **193.8 (1.24x)** | 13.062 -> 13.074 / 14.703 -> 14.693 |

(Tỷ lệ so với fp16 của phiên đó.) Vậy "28 phần trăm prefill là các phép elementwise" ở Cập nhật 4 không phải một bức tường: phần nằm giữa hai lớp đã lượng tử hóa gộp được, và riêng nó đáng 8 đến 14 phần trăm. Nó cũng đổi phép so sánh giữa các định dạng: W4A8, vốn ở tốc độ fp16, giờ đạt 1.16 đến 1.24x với một phần tư bộ nhớ weight. Phần còn lại của 28 phần trăm là các norm, rotary embedding và phép cộng residual; cùng thủ thuật này (gộp bước lượng tử hóa đầu vào của lớp kế tiếp vào norm sinh ra nó) áp dụng được cho q/k/v và gate/up, vốn có đầu vào là đầu ra của RMSNorm.

## Cập nhật 7: norm tự lượng tử hóa đầu ra của nó, và một baseline công bằng hơn (2026-11-21)

q/k/v và gate/up đọc đầu ra của một RMSNorm, và đầu ra đó được lượng tử hóa ngay sau đó: norm ghi kết quả fp16, bộ lượng tử hóa đọc nó để lấy max theo hàng, rồi đọc lần nữa để chia và làm tròn. `_rmsnorm_quantize` tính norm cùng các giá trị int8 và scale trong một hàm đã biên dịch (đầu ra fp16 vẫn được trả về, như hợp đồng của module); `_install_norm_quantisation` làm cho `input_layernorm` và `post_attention_layernorm` của một khối gọi nó, và lớp dùng chung tìm kết quả qua danh tính của tensor mà norm trả về (một bộ đếm, `pre_hits`, cho phép test kiểm tra đường này thật sự được dùng: 4 lần khớp mỗi forward ở trên 16 hàng, không lần nào ở dưới). Chỉ dạng RMSNorm của Llama / Qwen / Mistral được gộp (không phải `1 + weight` của Gemma).

**Một baseline công bằng hơn.** Biên dịch norm giúp *mọi* model, không riêng model đã lượng tử hóa, nên tôi cũng đo fp16 với mọi RMSNorm đã biên dịch. Prefill cả model, 2048 token, mỗi biến thể một tiến trình, fp16 đo ở đầu và ở cuối mỗi model (xung nhịp trôi tới 5 phần trăm trong phiên này, nên chỉ so sánh trong bảng):

| model | fp16 eager | fp16, norm đã biên dịch | INT8, không gộp norm | **INT8** | W4A8, không gộp norm | **W4A8** |
|---|--:|--:|--:|--:|--:|--:|
| Qwen2.5-0.5B | 87.6 / 92.3 ms | 84.3 | 70.6 | **65.8** | 76.1 | **72.7** |
| Llama-3.2-1B | 187.9 / 181.3 | 169.6 | 139.5 | **126.8** | 157.4 | **139.2** |
| Qwen2.5-1.5B | 239.3 / 240.0 | 229.1 | 177.2 | **160.7** | 195.1 | **179.2** |

Phép gộp đáng 7 đến 10 phần trăm cho INT8 và 5 đến 13 phần trăm cho W4A8 trên nền Cập nhật 6, perplexity không đổi (19.207 so với 19.201, 18.238 so với 18.235, 13.074 cả hai; W4A8 23.703 so với 23.714, 22.069 so với 22.057, 14.693 cả hai). So với trung bình hai lần chạy fp16 eager, INT8 là **1.37x, 1.46x và 1.49x** và W4A8 1.24x, 1.33x và 1.34x; so với fp16 có norm đã biên dịch, phép so sánh tôi sẽ trích dẫn vì một engine sẽ không chạy norm eager, INT8 là **1.28x, 1.34x và 1.43x** và W4A8 1.16x, 1.22x và 1.28x. (Các batch 8 x 512 còn được lợi nhiều hơn, ví dụ INT8 Llama 301.9 xuống 246.9 ms.) Mọi bước từ Cập nhật 3 đều là gộp một thứ nằm ngoài GEMM; phần còn lại của 28 phần trăm ban đầu là rotary embedding, phép cộng residual và chính attention.

## Cập nhật 8: một model không vừa ở fp16 (2026-11-21)

Qwen2.5-3B-Instruct nặng khoảng 6 GB ở fp16 mà card chỉ có 5.6 GB, nên không nạp nổi; mọi biến thể đã lượng tử hóa dưới đây đều chạy được trên nó (weight được lượng tử hóa trên CPU, từng lớp một). Một cái bẫy thực tế: với bộ cấp phát mặc định, benchmark hết bộ nhớ ở prefill 2048 token (một yêu cầu `1.16 GiB`, logits float32, trong khi còn hàng trăm MB nằm rời rạc thành mảnh); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` sửa được cho mọi biến thể, kể cả biến thể INT4 W4A16 cũng đã thất bại. Prefill 2048 token (mỗi biến thể một tiến trình), head fp16, perplexity wikitext-2:

| biến thể | prefill | bộ nhớ GPU | perplexity RTN | perplexity GPTQ |
|---|--:|--:|--:|--:|
| INT8 W8A8 | **310 ms** | 3.42 GB | 12.15 | |
| **W4A8** | 356 ms | **2.07 GB** | 13.47 | 12.54 |
| INT4 W4A16 | 498 ms | 2.25 GB | 13.13 | 12.06 |

W4A8 nhanh hơn INT4 W4A16 1.40x ở prefill và dùng ít bộ nhớ hơn, đổi lại perplexity cao hơn 0.3 đến 0.5 điểm; INT8 còn nhanh hơn 15 phần trăm và gần fp16 nhất, nhưng cần gấp 1.65 lần bộ nhớ. (Không có hàng fp16: perplexity của model dense cần một card nhiều bộ nhớ hơn. Decode của cả ba định dạng không đổi trong bài này: W4A8 là định dạng cho prefill.) Bức tranh của các model 0.5B đến 1.5B giữ nguyên khi lên một cỡ: các kernel INT8 đã biên dịch biến prefill từ thua (INT4 W4A16 ở 0.8x của fp16) thành lời, và W4A8 với scale nguyên giữ được bộ nhớ 4-bit.

## Cập nhật 9: W4A8 bên trong vLLM (2026-11-21)

`quantization="quantforge_w4a8"` lượng tử hóa một checkpoint fp16 bình thường sang W4A8 ngay khi vLLM nạp nó (không cần checkpoint GPTQ; vLLM dựng cấu hình lượng tử hóa không tham số khi phương thức không nêu tệp cấu hình, nên không cần gì trong thư mục model). Các lớp tuyến tính gọi một custom op, `quantforge::w4a8_hybrid`: trên 16 hàng nó lượng tử hóa activation theo token và chạy kernel W4A8 đã biên dịch; từ 16 hàng trở xuống nó chạy kernel decode W4A16 (gồm K-folding) trên cùng weight, ghi theo layout kia (`from_w4a8`: các nibble đóng gói lại theo N, scale `gs * sw` ở f16, zero point giữ nguyên, nên weight dequantise là như nhau). Phép rẽ nhánh theo số hàng nằm trong op, nên `torch.compile` và các CUDA graph mà vLLM ghi lại không thấy nhánh Python nào trên một chiều động; một test trace op với `fullgraph=True`.

Nó chạy ngay lần thử đầu, và phép đo đầu tiên thì tệ: **prefill chỉ bằng một nửa tốc độ fp16** (16.6k token/s so với 31.8k). Nguyên nhân là phép lượng tử hóa activation, tôi đã viết eager trong op (khoảng sáu lượt trên bản sao float32 của activation, tốn ngang chính GEMM ở các kích thước này); gọi `_int8_quantize_tokens` đã biên dịch thay vào đó (lần gọi đầu là lượt profiling của vLLM, trước khi bất kỳ graph nào được ghi) đưa nó lên **33.3k**. vLLM 0.25.1, RTX 4050, 16 prompt 975 token cho prefill, prompt ngắn cho decode, token mỗi giây, tốt nhất trong ba lần:

| model, phương thức | prefill | decode 1 request | decode 16 request |
|---|--:|--:|--:|
| Qwen2.5-0.5B fp16 | 31786 | 152 | 2297 |
| 0.5B **quantforge_w4a8** (online) | **33320** | 257 | 3583 |
| 0.5B GPTQ-Int4, `gptq_marlin` | 32880 | 297 | 4230 |
| 0.5B GPTQ-Int4, `quantforge` (W4A16) | 20622 | 251 | 3524 |
| Qwen2.5-1.5B **quantforge_w4a8** | **12045** | 114 | 1603 |
| 1.5B GPTQ-Int4, `gptq_marlin` | 11517 | 135 | 1998 |
| 1.5B GPTQ-Int4, `quantforge` (W4A16) | 7034 | 117 | 1638 |

Cách đọc trung thực: prefill ngang fp16 và Marlin (1.05x ở 1.5B, nơi các GEMM nặng hơn) và gấp 1.6 đến 1.7x plugin W4A16; decode là của các kernel W4A16 nên vẫn 0.80 đến 0.85x Marlin như trước. Trong một engine phục vụ, các GEMM là phần nhỏ hơn của prefill so với model Hugging Face ở các cập nhật trước (vLLM đã gộp sẵn các norm và activation), nên mức 1.2 đến 1.5x ở đó co lại thành ngang bằng ở đây. **Nó không thắng Marlin rõ ràng.** Cái nó đem lại là chỉ cần một checkpoint fp16 và các GEMM prefill dùng tensor core INT8; cái nó tốn là phải giữ cả hai layout của weight (khoảng một byte mỗi weight: bộ nhớ của INT8, không phải của INT4), lượng tử hóa làm tròn gần nhất (0.5B ở perplexity 23.7 so với 20.5 với GPTQ), và tôi chỉ mới kiểm tra trên vLLM 0.25.1. Bỏ bản sao cho decode (một kernel W4A16 đọc nibble theo K) hoặc nạp checkpoint GPTQ vào layout W4A8 sẽ giải quyết hai điểm đầu; cả hai chưa làm.

## Cập nhật 10: một bản sao weight, và cái giá của nó (2026-11-21)

Op lai của Cập nhật 9 giữ các nibble hai lần, theo layout W4A8 (đóng gói theo K, cho kernel prefill) và layout W4A16 (đóng gói theo N, cho kernel decode): khoảng một byte mỗi weight. Để chỉ giữ bản đầu, decode phải đọc được nó: một `matmul_transpose_b` f16 mà tile weight được dựng bởi cùng loại producer `linalg.generic` (nibble, trừ zero point, nhân scale nhóm `gs * sw` ở f16), được gộp vào các lần load bởi pass vốn viết cho việc khác. Nó đúng ngay (sai số 0.0046 trên đầu ra cỡ 13.6), nhưng schedule đầu tiên **chậm gấp 3.7 lần** kernel decode W4A16 chuyên dụng (188 so với 51 us ở 16 x 4096 x 4096): kernel đó có phép dequantise `f16x2` đóng gói (thủ thuật đặt nibble vào mantissa của 1152) còn producer ở đây là mã vô hướng. Một pipeline hai hoặc ba tầng với tile K sâu 128 đưa nó xuống 87 đến 89 us (1.7x); qua các lớp của một model, mức chậm là 1.1x cho shape gate / up với K rộng (896 x 4864) đến 1.7x (11008 x 4096).

Trong vLLM mức đó nhỏ hơn tỷ lệ kernel gợi ý, vì kernel chỉ là một phần của một bước decode. `QUANTFORGE_W4A8_DECODE=compact` (mặc định: hai layout) cho, trên vLLM 0.25.1: weight **1.13 GiB thay vì 2.04 GiB** với Qwen2.5-1.5B, prefill không đổi (33.0k và 12.4k token/s cho 0.5B và 1.5B), decode 214 và 3245 token/s cho 0.5B ở 1 và 16 request so với 259 và 3592, và 102 và 1580 cho 1.5B so với 114 và 1607. Tức 10 đến 17 phần trăm ở một request và 2 đến 10 ở mười sáu, đổi lấy nửa bộ nhớ weight. Kernel để thu hẹp phần còn lại là một pattern cho phép dequantise đóng gói của producer này, như `quantforge-vectorize-dequant` có cho producer W4A16. Và một giới hạn tôi chưa nêu: đây là lượng tử hóa *trực tuyến*, nên toàn bộ model fp16 phải vừa GPU trong lúc nạp; Qwen2.5-3B (6 GB) không vừa card 5.6 GB này ở cả hai chế độ, dù dạng W4A8 của nó (2 GB) chạy tốt qua đường Hugging Face của Cập nhật 8. Lượng tử hóa từng lớp trong lúc nạp, hoặc nạp từ checkpoint đã lượng tử hóa, sẽ bỏ được giới hạn này.

## Cập nhật 11: Qwen2.5-3B trong vLLM trên một card không chứa nổi nó ở fp16 (2026-11-21)

Giới hạn nêu ở Cập nhật 10 (toàn bộ model fp16 phải vừa GPU trong lúc nạp) biến mất nhờ một thay đổi nhỏ: `create_weights` cấp phát weight fp16 của mọi lớp sẽ được lượng tử hóa trên CPU, checkpoint được đọc vào đó, và chính `device_loading_context` của vLLM chuyển từng module lên GPU khi `process_weights_after_loading` chạy; đó là lúc weight được lượng tử hóa và giải phóng. GPU không bao giờ giữ nhiều hơn một lớp fp16 cộng các lớp đã lượng tử hóa; các lớp giữ nguyên dense vẫn được tạo trên GPU như trước. Qwen2.5-3B-Instruct (6 GB ở fp16, card 5.6 GB) giờ nạp trong 25 giây và chiếm 2.01 GiB ở chế độ compact; cùng các prompt, mỗi phương thức một tiến trình, vLLM 0.25.1:

| Qwen2.5-3B | prefill (token/s) | decode 1 request | decode 16 request | weight |
|---|--:|--:|--:|--:|
| **quantforge_w4a8** (compact, online từ checkpoint fp16) | **6308** | 61 | 935 | 2.01 GiB |
| GPTQ-Int4, `gptq_marlin` | 5782 | 81 | 1201 | |
| GPTQ-Int4, `quantforge` (W4A16) | 3923 | 71 | 1063 | |

Prefill cao hơn Marlin 9 phần trăm và gấp 1.6x plugin W4A16; decode bằng 0.75 và 0.78x của Marlin, cái giá của kernel decode compact (chế độ hai layout cần khoảng 3.9 GiB và không vừa). Vậy trên card này W4A8 online biến một model không nạp nổi thành một model phục vụ prefill nhanh hơn checkpoint GPTQ với kernel tốt nhất hiện có, với throughput decode thấp hơn 25 phần trăm; chất lượng là của làm tròn gần nhất (Cập nhật 8).

## Cập nhật 12: giải nén bốn weight mỗi lần (2026-11-22)

Cập nhật 9 và 10 kết thúc bằng cùng một việc dang dở: tile weight W4A8 được dựng bằng mã vô hướng (khoảng ba mươi lệnh cho bốn weight; `ncu` nói kernel bị giới hạn bởi tốc độ phát lệnh với số lệnh gấp 3.7 lần kernel INT8) và tôi dừng vì nó trông như một pattern C++ cho mức tăng 3 phần trăm prefill cả model. Hóa ra nó đáng giá hơn nhiều, vì cùng producer đó nuôi cả kernel decode của chế độ một bản sao. Hai phần.

**Một layout không cần hoán vị.** Trước đây các nibble được đóng gói kiểu hiển nhiên (k chẵn thấp, k lẻ cao), nên giải nén bốn weight liên tiếp từ một từ 32-bit cần một phép xáo byte. Giờ chúng được đóng gói theo `pack_k8`: trong mỗi khối 8 k liên tiếp, byte j chứa phần tử j ở nibble thấp và phần tử j + 4 ở nibble cao. Khi đó `w & 0x0F0F0F0F` *chính là* bốn weight liên tiếp, và `(w >> 4) & 0x0F0F0F0F` là bốn weight kế tiếp. Làm cho compiler nhìn xuyên qua phép tính chỉ số tốn ba lần thử và là phần đáng nhớ: một `floordiv` affine mở ra thành chuỗi chia sàn có dấu, `k & 4` không được gấp, và chỉ số nhóm `(k + j) / 128` cho một giá trị SSA khác nhau với mỗi phần tử nên các lần load scale không được dùng chung; viết producer chỉ với `divui` / `remui`, chọn nibble bằng `(k / 4) % 2` và lấy chỉ số nhóm từ `(k / 16) * 16` làm mọi phép chọn gấp thành hằng và mọi phần tử của một đơn vị công việc dùng chung một cặp (scale, zero point).

**Pattern.** `quantforge-vectorize-dequant`, pass vốn đã làm dequantise f16 đóng gói của đường INT4, giờ nhận ra mười sáu cây vô hướng `(nibble - z) * s` của một tile int8 và phát ra phép số học trên từ: nhân cả từ với scale (một nibble nhân scale tối đa 16 cho nhiều nhất 240, nên bốn byte không bao giờ nhớ sang nhau), và trừ zero point theo từng byte bằng đẳng thức SWAR `((x | H) - (y & ~H)) ^ ((x ^ ~y) & H)`; kết quả giống từng bit với các cây vô hướng. Với tile decode f16 nó dùng dạng số ma thuật 1152 (`sub.f16x2`, `mul.f16x2`). Một test FileCheck bao gồm một trường hợp khớp và một trường hợp suýt khớp phải bị bỏ qua.

Kết quả, RTX 4050, cùng phương pháp như trước: kernel W4A8 ở 2048 hàng đạt **1.30 đến 1.48x cuBLAS fp16** (trước 1.19 đến 1.40x; 1095 us và 63 TOPS ở 4096 x 4096), 1.45 đến 2.20x kernel W4A16 và 0.79 đến 0.94x kernel INT8. Prefill cả model so với fp16 có norm đã biên dịch, cùng phiên: W4A8 **1.23x, 1.26x và 1.34x** cho Qwen2.5-0.5B, Llama-3.2-1B và Qwen2.5-1.5B (trước 1.16, 1.22, 1.28), INT8 1.30, 1.33 và 1.43. Trong vLLM, chế độ một bản sao, token mỗi giây:

| model | prefill | so với Marlin | decode 1 request | decode 16 request | so với Marlin |
|---|--:|--:|--:|--:|--:|
| Qwen2.5-0.5B | 36948 | 1.12x | 253 | 3801 | 0.85x / 0.90x |
| Qwen2.5-1.5B | 13273 | 1.15x | 108 | 1667 | 0.80x / 0.83x |
| Qwen2.5-3B | 6678 | 1.15x | 65 | 997 | 0.80x / 0.83x |

Decode của chế độ một bản sao giờ nhanh như chế độ hai layout trước đây (0.5B: 253 và 3801 so với 259 và 3592) với một nửa bộ nhớ weight, và prefill vượt Marlin từ 12 đến 15 phần trăm. Hai ghi chú trung thực. Bản thân kernel decode cải thiện ở các shape nhỏ (16 x 896 x 4864: từ 1.11x xuống 1.01x của kernel W4A16 chuyên dụng; 4864 x 896: từ 1.55x xuống 1.35x) nhưng không cải thiện ở 4096 x 4096 (1.76x), nơi `ncu` nói các lần load là giới hạn (DRAM ở 52 phần trăm so với 88 của kernel chuyên dụng, stall `long_scoreboard`); tôi đã thử đưa các lần load scale / zero point vô hướng ra khỏi vòng K bằng pass prefetch và nó không thay đổi gì, nên đã hoàn nguyên. Và thay đổi layout không tương thích với các tensor W4A8 tạo trước đó (không có cái nào ngoài repo này).

## Cập nhật 13: checkpoint W4A8, để chất lượng GPTQ đến được vLLM (2026-11-22)

Phương thức trực tuyến của Cập nhật 9 lượng tử hóa bằng làm tròn gần nhất, còn GPTQ của Cập nhật 5b mới là thứ làm W4A8 cạnh tranh được về chất lượng (3B: 12.54 so với 13.47). Để đưa cái này vào cái kia, các tensor đã lượng tử hóa phải đi theo: `save_w4a8` ghi state dict của một model đã lượng tử hóa với `fuse=False` (mỗi lớp tuyến tính của decoder: `weight`, các nibble theo layout `pack_k8`, `group_scale` và `group_zero` dạng int8 theo nhóm 128, `w_scale` dạng float32 theo kênh đầu ra; embedding, norm và head giữ fp16) và thêm `quantization_config = {"quant_method": "quantforge_w4a8"}` vào `config.json`. vLLM thấy điều đó, dựng cấu hình ở chế độ checkpoint, tạo các tham số đúng tên và kích thước đó (nên bộ nạp của nó tự chia shard cho tensor parallelism và gộp q / k / v mà tôi không viết thêm dòng nào), và `process_weights_after_loading` chuyển chúng vào cùng bước cài đặt như đường trực tuyến. Không có gì được lượng tử hóa lúc nạp: model 3B nạp trong **2 giây** thay vì 25 và không bao giờ tồn tại ở dạng fp16 trên bất kỳ thiết bị nào.

Việc kiểm tra đáng làm cho cẩn thận. Lần sinh văn bản đầu tiên từ checkpoint 0.5B trong vLLM không giống model Hugging Face (token thứ hai của prompt đầu khác), đúng là triệu chứng của một lỗi layout hay sharding. Log-probability của token đầu đã phân xử: với cùng một checkpoint, vLLM cho `' The'` -1.037, `' Provide'` -2.607, `' Explain'` -2.779 còn Hugging Face -1.038, -2.601, -2.780; cùng tensor cho cùng phân phối, và khác biệt so với model fp16 (`' The'` ở -0.207) là độ nhạy của chính model 0.5B với weight 4-bit. Một test chậm làm điều này trên một Llama ngẫu nhiên nhỏ ở cả hai chế độ decode (log-probability trong khoảng 0.05).

| Qwen2.5-3B trong vLLM, chế độ compact | weight | nạp | prefill | decode 1 / 16 request | perplexity |
|---|--:|--:|--:|--:|--:|
| làm tròn gần nhất trực tuyến (Cập nhật 11) | 2.01 GiB | 25 s | 6678 | 65 / 997 | 13.47 |
| **checkpoint GPTQ W4A8** | 1.99 GiB | **2 s** | 6678 | 65 / 994 | **12.54** |
| GPTQ-Int4, `gptq_marlin` | | | 5782 | 81 / 1201 | |

Checkpoint không tốn gì về tốc độ và lấy lại 0.9 điểm perplexity. Nó không phải: một định dạng mà công cụ khác đọc được (layout là của tôi, `format_version` 1), cũng không xử lý các lớp có kích thước không chia hết cho 128 (bộ lưu từ chối chúng).

Kiểm tra trên một vLLM khác: cùng plugin, không đổi, trên **vLLM 0.34.0 với torch 2.14** (một môi trường ảo riêng): cả chế độ trực tuyến và checkpoint đều sinh cùng văn bản như trên 0.25.1, 41 test của op W4A8, các checkpoint và plugin GPTQ / AWQ cũ (kể cả test chậm) đều đạt, và Qwen2.5-0.5B ở chế độ compact cho prefill 37370 token/s so với 33998 của `gptq_marlin` (1.10x) và decode 252 / 3911 so với 300 / 4481 (0.84x / 0.87x), cùng bức tranh như 0.25.1.
