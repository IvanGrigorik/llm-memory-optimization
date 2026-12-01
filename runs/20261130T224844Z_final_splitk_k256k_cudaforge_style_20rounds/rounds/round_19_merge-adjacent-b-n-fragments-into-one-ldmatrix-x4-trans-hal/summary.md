```json
{
  "bottleneck": "Tensor pipe only 17.1%: each k-step issues four B ldmatrix.x2 plus address math for eight MMA, causing short-scoreboard (13.7%) and issue stalls.",
  "optimisation method": "Merge adjacent B n-fragments into one ldmatrix.x4.trans, halving B shared-load and address instructions per k-step while preserving the MMA schedule.",
  "modification plan": "Replace the four x2.trans B loads with two x4.trans loads covering n/n+1; use returned {b0,b1} and {b2,b3} for the two n MMA pairs; keep A loads and accumulators unchanged."
}
```
