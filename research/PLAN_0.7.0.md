# QuantForge 0.7.0: phạm vi và điều kiện merge

Nhánh `dev/v0.7.0`. Chỉ merge vào `main` khi bản này hoàn chỉnh và người dùng đồng ý; chưa push gì.
Trọng tâm: một kernel register-B duy nhất cho W4A16 / W3A16 (`runtime/bir/gemm.cuh`).

## Đã xong

- Một kernel thay bốn kernel cũ, mọi số hàng, 4-bit và 3-bit; planner chọn số lát K và chiều cao block (16-64 hàng).
- Mục 1 (độ ổn định): stress test 138 nghìn lượt không sai; sweep vLLM Qwen 3B / 1.5B 3 lượt, Llama 8 lượt liên tiếp không lỗi. Lỗi đã gặp trước đó
  là hết bộ nhớ trên card 6 GB do bỏ bước chép trọng số trong `bir.for_op` (đổi thứ tự cấp phát); đã khôi phục bước chép.
- Mục 2: greedy check đạt với trộn 3/4-bit, `ONE_COPY=0` (Qwen 1.5B; Llama 3B không đủ bộ nhớ cho 2 bản trên 6 GB), `BIR=0`.
- vLLM trên RTX 4050, 64-256 request: nhanh hơn `main` 3-20 %, bằng 0.91-1.01 lần Marlin (`PLAN_PHASE_B_D.md`, Cập nhật 10).
- Mục 3: so Marlin trên 6 shape 3B, mọi số hàng đo (1-1024) đều từ 0.84 trở lên, trung bình 0.92-1.01; ngoại lệ duy nhất 80 hàng ở 3072x5120 (0.80).
  Planner mất khoảng 17 s mỗi shape ở lần nạp đầu (sau đó dùng cache). Trong vLLM (Llama, A/B 2 vòng) tok/s không đổi so với chỉ chọn số lát K.
- Vòng tối ưu 2026-12-11 (con trỏ tăng dần trong vòng lặp chính: bớt 5.5 % lệnh; planner tìm cả lưới S x T): so Marlin, 6 shape 3B, 1-1024 hàng đều từ
  0.87 trở lên (trung bình 0.94-1.02), trừ 80 hàng ở 3072x5120 (0.80). vLLM Llama so với trước vòng này: 64 request ngang, 128 / 256 +1 %, 16 request -1 %.
  Planner khoảng 24 s mỗi shape ở lần nạp đầu.
- Hạn chế đã biết: Llama-3.2-3B trên 6 GB với `gpu_memory_utilization=0.66` chỉ còn khoảng 100 MiB dư; 1 trong khoảng 24 lượt sweep hết bộ nhớ (lượt đó
  vLLM đo ra KV 1.11 GiB thay vì 1.03).
- W4A8 batch nhỏ (2026-12-11): kernel decode compact đạt 0.73-0.88 lần Marlin trên lớp K >= N. Thêm bản register-B tùy chọn (`QUANTFORGE_W4A8_BIR_COPY=1`,
  mặc định tắt): Qwen 1.5B +2-4 % ở 1-16 request; Llama 3B +5 % ở 1-16 nhưng -7 / -11 % ở 64 / 256 vì mất KV cache trên card 6 GB. Đã thử split-k cho kernel
  compiler (0.76 -> 0.86, không biên dịch được mọi shape): không giữ.

## Phải xong trước khi merge

| # | Việc | Điều kiện đạt |
|---|---|---|
| 1 | Độ ổn định | stress test ở mức op (shape, số hàng, K split, graph, nhiều stream ngẫu nhiên) không sai; mỗi model 3 lượt sweep vLLM không thoát lỗi |
| 2 | Các đường vLLM còn lại | greedy check đạt với 3-bit, trộn 3/4-bit, `QUANTFORGE_BIR_ONE_COPY=0`, `QUANTFORGE_BIR=0` |
| 3 | Hiệu năng 64-256 hàng | từng lớp trên 6 shape 3B không dưới 0.85 lần Marlin; riêng 80 / 160 hàng hiện còn 0.79 |
| 4 | RTX 3090 | build, test và sweep trên máy server (cần người dùng chạy) |
| 5 | Dọn dẹp và tài liệu | mục Register-B của README, `ENVIRONMENT.md`, `ROADMAP.md` đúng với kernel mới; không còn tham chiếu tới kernel cũ |
| 6 | Phát hành | version 0.7.0, CHANGELOG, build wheel / pack, kiểm artifact không chứa tên tài khoản |

## Để sau 0.7.0

D3 (thưa 2:4), Phase C, backend Hopper trên phần cứng thật.
