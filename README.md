# memopt: LLM agents for memory-aware CUDA kernel optimization

CS395T (Fall 2026) term project — Group 7: Ivan Grigorik, Thribhuvan Rapolu, Shreyas Chandgothia.

Paper: [LLM Agents for Memory-Aware CUDA Kernel Optimization (PDF)](https://drive.google.com/file/d/1087fn2rL7lS2TaEfGS3Z5D2__Z_b8DmG/view?usp=sharing)

memopt makes CUDA kernels faster by fixing how they use memory. Two LLM agents propose changes, and a Python controller with no LLM builds, checks and times every kernel. Starting from Marlin, the expert-written kernel for 4-bit quantized LLM inference, memopt produced a kernel that is about 6% faster.

## Architecture: two RLM agents

```mermaid
flowchart LR
    K["Kernel<br/>naive or expert CUDA source"] --> F

    subgraph RUN["One optimization run"]
        direction LR
        F["① Persistent Finder<br/>one session for the whole run<br/>picks the round to build on<br/>and the strategies to apply"]
        X["② Fixer<br/>new every round<br/>rewrites the kernel"]
        C["③ Controller<br/>Python, no LLM<br/>builds, checks, times"]
        F -- "base round + strategies" --> X
        X -- "new kernel" --> C
        C -- "fail: error back, up to 3 repairs" --> X
        C -- "pass: kernel, timing and record → next round" --> F
    end

    P[("Full Nsight Compute profile<br/>about 1,700 metrics,<br/>per-source-line counters")] -. "queried in Python" .-> F
    S[("Strategy catalog<br/>9 memory strategies")] -.-> F
    S -.-> X
    C --> B["Best correct kernel"]
```

- **RLM agents.** Both agents work by writing and running Python in a sandboxed session (an RLM, or Recursive Language Model, agent). Data is fetched and filtered in code and stays out of the prompt.
- **Persistent Finder.** One planning agent stays alive for the whole run. It queries the full profiler report in code, keeps its own notes and variables from earlier rounds, and chooses which earlier correct kernel to build on.
- **Fixer.** A new coding agent each round rewrites the whole kernel for the chosen strategies. It has no compiler, profiler or GPU access.
- **Controller.** A Python program with no LLM builds the kernel, compares its outputs with a reference on inputs the agents never see, and times it. Only kernels that pass are kept.

## Result: faster than Marlin

The two agents started from Marlin's own code and ran for 20 rounds. The best kernel (round 16) is compared here with Marlin as the baseline, on the W4A16 GEMM kernel (FP16 inputs times 4-bit weights, a 4,096 → 11,008 layer) on an NVIDIA RTX 6000 Ada.

![Speedup of the memopt kernel over Marlin at three batch sizes](docs/readme/marlin_round16.png)

| Batch size | Marlin (baseline), median (min–max) | memopt, median (min–max) | Speedup over Marlin, median (min–max) |
|---|---|---|---|
| m = 1 | 44.03 µs (43.36–44.37) | 42.99 µs (41.98–43.01) | 1.024× (1.018–1.045) |
| m = 16 | 45.78 µs (45.06–46.08) | 43.01 µs (43.01–43.01) | 1.065× (1.048–1.071) |
| m = 64 | 51.20 µs (50.18–51.74) | 46.30 µs (46.08–47.10) | 1.105× (1.082–1.111) |
| Geometric mean | | | **1.063× (1.052–1.070)** |

- **Measurement:** 20 alternating repeats of 20 timed launches per kernel. The memopt kernel was faster in every repeat at every batch size.
- **Correctness:** checked on 40 new random inputs over 8 shapes, with every output compared against a double-precision CPU sum. There were no wrong outputs.
- **Scope:** one layer shape on one GPU, with Marlin compiled inside our test harness.
