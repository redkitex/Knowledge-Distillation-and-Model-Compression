| Model / Arm | Params (B) | Compression | Accuracy % (range) | Train s/step | Train GPU-h | Eval time (s) | Eval speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher (4B) | 4.0 | 1.0x | 90.3 | - | - | 5017.2 | 1.00x |
| Untrained (0.6B) | 0.6 | 6.7x | 62.0 | - | - | 2809.2 | 1.79x |
| Human (KD) | 0.6 | 6.7x | 57.7 (56.2-60.1) | 1.81 | 0.28 | 3352.7 | 1.50x |
| Teacher (KD) | 0.6 | 6.7x | 62.1 (60.2-63.5) | 2.35 | 0.34 | 3233.9 | 1.55x |
| On-Policy (KD) | 0.6 | 6.7x | 67.6 (65.4-69.1) | 22.31 | 3.12 | 3466.0 | 1.45x |
| Hard Labels (CE) | 0.6 | 6.7x | 41.4 (40.1-42.8) | 1.44 | 0.21 | 2243.4 | 2.24x |
