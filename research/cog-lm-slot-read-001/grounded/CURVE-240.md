# COG-QA-CURVE-001 — paired GPU milestone at 240 steps

Both original parent files were copied into the GPU session and passed their original SHA-256 hashes. An initial import failure occurred before optimization. The corrected launcher trained both native TRI and cached attention on the same 960 distinct official SQuAD 1.1 questions. The 0- and 240-step GPU score archives were downloaded and decoded independently; the 240-step archive SHA-256 is `fcf72c0c13e8e6e21250d68363a0f236008ee46085c2208ae63dfa9a5b2bfc84`. The checkpoint receipts and raw rows are held privately.

| Steps | Model | Supplied-evidence exact | Token F1 | Distinct answers at 240 | Unchanged under evidence removal at 240 |
|---:|---|---:|---:|---:|---:|
| 0 | Native COG | 0/192 | 1.43% | — | — |
| 0 | Cached attention | 0/192 | 1.59% | — | — |
| 240 | Native COG | 0/192 | 0.45% | 6 | 104/192 |
| 240 | Cached attention | 0/192 | 0.85% | 72 | 5/192 |

Mean optimizer-loop loss across the same 240 updates was 1.8852 nats per target for COG and 1.8857 for attention. COG produced its most common answer on 109/192 questions, versus 55/192 for attention. Evidence removal changes prompt structure as well as information; output changes are not proof of grounded answering. Neither model solved the task at this point. The training budget or objective can explain the early failure; it would be premature to attribute it to COG binding.

Next milestones are 960 and 2,522 optimizer steps with the locked configuration. COG had an independently recorded rolling optimizer state at step 480 while the 240-step archive was collected.
