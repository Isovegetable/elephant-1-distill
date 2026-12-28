# Elephant-1 enterprise scoring on A10-1

The 2026-12-28 transfer paused the Qwen3.5-2B Stage 1 run. Its last durable checkpoint was `outputs/qwen35-2b-stage1/checkpoint-520`, including adapter, optimizer, scheduler and RNG state. The training token cache remains in place.

## Inputs and runtime

Use the original documents.jsonl and query_candidates.jsonl from enterprise_seed_v0_1. Each query has its source document and four BM25 candidates. Copy the stopped Mac scorer's SQLite backup into scores_a10.sqlite3 once for migration. Keep this database on subsequent runs. Its 40 existing scores retain their original Mac provenance.

Use baselabs/elephant-1 revision `2e80345f1e41b2c1eaff8ae2538c0ac657210c44` in weights/, including the tokenizer and chat template. The serving runtime in OneJev/qev is the same patched copy used on the Mac (OneJev base commit `81ce62f1597c91e46767d4d02d6ac2e18534fe94`). The original upstream patch is serve.patch in the pinned model revision. Verify the weight file before creating the readiness marker.

```sh
(cd weights && echo '682f02348dfe4617dd21bba2915c12e805de8cf16327a61e895a831ea681d0ba  model.safetensors' | sha256sum -c - && touch verified)
nohup bash run_a10.sh >scores_a10.log 2>&1 </dev/null &
```

The launcher uses physical GPU 1. Each new five-grade score and its device are committed in one transaction. Relaunch the same command to resume. To inspect progress, group score_devices by device and check that its row count equals the number of rows in scores.
