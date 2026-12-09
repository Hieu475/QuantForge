# Entropy-coded INT4 weights for decode: measured, does not pay on an RTX 4050

Idea: decode is bound by the bytes read from DRAM, and GPTQ INT4 weights have entropy below 4 bits, so a lossless code could cut the bytes.

```bash
python prep.py <hf cache dir of a GPTQ model> model.layers.0.mlp.down_proj.qweight     # Huffman-codes one layer, writes data.bin
nvcc -O3 -arch=sm_89 -o bench bench.cu && ./bench
```

Qwen2.5-1.5B GPTQ-Int4, 196 weight tensors: mean entropy **3.42 bits** per weight (4 stored). Layer 0 `down_proj` (13.76 M weights), length-limited
(8 bits) Huffman: 3.47 bits. One stream per thread, 1024 weights per stream; streams differ in length, so padding to the longest costs **8 %**
(5.97 MB without padding, 6.45 MB with, against 6.88 MB at 4 bits). Cold weights (12 rotating buffers), median of 50:

| kernel | time | note |
|---|--:|---|
| read the 4-bit words only | 39.9 us | 172 GB/s, the ceiling |
| 4-bit unpack + multiply-add | 43.0 us | |
| Huffman, 1 symbol per shared-memory lookup | 183 us | 4.3x slower |
| Huffman, up to 2 symbols per lookup | 157 us | 3.6x slower |

Even without the decoder's cost the best case is the 13 % byte saving (8 % after padding). The decoders are latency- and shared-memory-bound
(a random 8-bit lookup per weight, a serial dependency per stream), so a straightforward implementation is far from paying and the
instruction budget of an already instruction-bound decode kernel leaves no room for 8-12 instructions per weight. Caveats: the timing
does not check the decoded values; the baseline kernel is simple (the real decode kernels use packed f16x2 tricks); one GPU.
Not tried: register-only decoding by canonical code boundaries, fixed-rate codes (3 or 3.5 bits per weight, which cost quality, not decode time).
