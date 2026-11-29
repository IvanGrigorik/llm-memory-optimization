Here are the five kernels as math. The definitions come from each benchmark's `driver.cu` (its CPU reference and comments). I haven't touched the images.

---

### 1. `spmv`: sparse matrix × vector

A is an R × C sparse matrix in CSR format: `row_ptr` gives where each row's nonzeros start, `col` gives their column indices and `val` their values.

$$
y_i \;=\; \sum_{p=\text{row\_ptr}_i}^{\text{row\_ptr}_{i+1}-1} \text{val}_p \cdot x_{\text{col}_p},
\qquad i = 0,\dots,R-1
$$

That is y = A·x, computed only over the nonzeros. The timed case has R = C = 16M and about 136M nonzeros, with power-law row lengths.

**Work vs data:** 2 FLOPs per nonzero against about 12 bytes read (value, column index, and a scattered read of x), so about 0.17 FLOP/byte.

---

### 2. `paged_attention`: decode attention over a paged KV cache

There is one query vector per sequence b and query head h, with head dimension d = 128. Sequence b has L_b cached tokens and pages of P = 16 tokens.

Query heads share KV heads (grouped-query attention):

$$
g(h) = \left\lfloor \frac{h}{H_q / H_{kv}} \right\rfloor \qquad (H_q = 32,\; H_{kv} = 8)
$$

Token t sits at a physical slot found through the block table:

$$
\text{slot}_b(t) = \text{table}[b][\lfloor t/P \rfloor] \cdot P + (t \bmod P)
$$

Scores, softmax, then a weighted sum of V:

$$
s_t = \frac{1}{\sqrt{d}}\; q_{b,h} \cdot K_{\text{slot}_b(t),\,g(h)}, \qquad
p_t = \frac{e^{\,s_t}}{\sum_{u=0}^{L_b-1} e^{\,s_u}}, \qquad
\text{out}_{b,h} = \sum_{t=0}^{L_b-1} p_t \, V_{\text{slot}_b(t),\,g(h)}
$$

The inputs are FP16 and the output is FP32. The timed case has batch 64 and lengths from 1 to 16k.

**Work vs data:** each FP16 K or V element (2 bytes) is used by 4 query heads at 2 FLOPs each, so about 4 FLOP/byte.

---

### 3. `scan`: inclusive prefix sum (running total)

$$
y_i \;=\; \left( \sum_{j=0}^{i} x_j \right) \bmod 2^{32}, \qquad i = 0,\dots,n-1
$$

The values are uint32 and wrap around. The timed case has n = 2^28.

**Work vs data:** 1 addition per 8 bytes (4 read, 4 written), so about 0.125 op/byte.

---

### 4. `scatter_add`: embedding-backward scatter-add

There are n gradient rows G_i of width D = 128, each with a target row index idx_i in the table T, which has R rows:

$$
T_{r,d} \;=\; \sum_{\,i \,:\, \text{idx}_i = r} G_{i,d}, \qquad r = 0,\dots,R-1,\;\; d = 0,\dots,127
$$

Rows that no index points to are 0. The indices follow a Zipf distribution, so a few rows receive most of the updates. The timed case has n = 4M and R = 1M.

**Work vs data:** 1 addition per 4-byte gradient value, so about 0.25 FLOP/byte.

---

### 5. `w4a16_gemv`: 4-bit weight × FP16 activation

There are m activation rows x (FP16) and an n × k weight matrix stored as 4-bit integers, 8 per 32-bit word, with one FP16 scale per group of 128 weights.

Unpacking:

$$
q_{j,k} = \big( W_{j,\lfloor k/8 \rfloor} \gg 4\,(k \bmod 8) \big) \;\&\; 15 \;\in [0, 15]
$$

Dequantize and multiply:

$$
y_{i,j} \;=\; \sum_{k=0}^{K-1} x_{i,k} \cdot \big(q_{j,k} - 8\big) \cdot s_{j,\lfloor k/128 \rfloor}
$$

The output is FP32. The timed case has m = 4, n = 57344 and K = 16384.

**Work vs data:** each 4-bit weight (half a byte) does 2·m = 8 FLOPs, so about 16 FLOP/byte.

---

**Why they're all memory-bound:** the GPU's CUDA cores can do about 91 TFLOPS FP32, and DRAM delivers 960 GB/s. A kernel therefore needs roughly **95 FLOPs per byte** before compute becomes the limit. All five are far below that, at 0.125–16 FLOP/byte, so their speed is set by how fast data moves, not by math.