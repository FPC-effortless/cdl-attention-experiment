# Reproducing COG-010

Restore the 006 and 008 result archives to a workspace root. Keep the folder layout of their entries. Extract the nested `cog_agent_memory_008/remote_output/cog-agent-memory-008/executed_source.zip` at that same root to restore the 005 record store, 006 environment and audited native COG factory dependencies. Extract this 010 archive at the workspace root. The scripts locate their dependencies relative to `cog_goal_010/`.

| Source | SHA-256 of archive | Persistent evidence |
|---|---|---|
| COG-006 trained results | `ea750f591a2aaf699305c5696939c802939ceea245c4e8a55373316ae4b23e4f` | [Original COG, GRU and MLP](https://chatgpt.com/library?file_id=libfile_fde3_f-34e065dab98881919f62801ee9c6d9b9_d6ad6c4f86c88191a55fed20a976a353&account_id=personal) |
| COG-008 completed results | `f2aeb13cd8b99581fdc36e0ef46b1e4b8354f683c18b6bdee16f5e333bf6bc53` | [Revised COG and GRU, original source](https://chatgpt.com/library?file_id=libfile_fde3_f-07561f32ac5881919585d54109e41b0e_d6ad6c4f86c88191a55fed20a976a353&account_id=personal) |

The CPU inference runtime used Python 3.12, PyTorch 2.15.0+cpu and NumPy 2.1.3. All neural checkpoints were held fixed. The figure additionally uses Matplotlib. From the restored workspace root, `python cog_goal_010/diagnostic.py --output separate_reproduction` replays the five-checkpoint goal-correction probe. The subdirectory reports describe the permutation, full-session and engineering tests. The matched cases and full logs in this archive allow metric verification without re-executing model inference.

The single-action comparison reuses 24 templates across four targets, five delays and two memory conditions. The permutation comparison uses 32 different histories. The short and medium full-session experiment uses 64 new session specifications. The long full-session experiment uses 16 further specifications. Repeats across checkpoints, candidate orders, conditions and interventions are paired observations.
