Evaluated 30 of 30 cases (15 fraud + 15 normal, held-out split). Failed runs: 0.

| Metric | Model only (score >= 0.20) | Agent (MEDIUM or HIGH) |
|---|---|---|
| Accuracy | 73.3% | 73.3% |
| Precision | 81.8% | 81.8% |
| Recall | 60.0% | 60.0% |

| Agent behaviour | Value |
|---|---|
| Tool-call success rate | 100.0% |
| Cases where all 3 tools were used | 100.0% |
| Average latency per investigation | 5.8 s |
| HIGH risk cases sent to analyst | 4 |