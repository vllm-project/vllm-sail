# DeepSeek V4.1 Flash 1017 EP8 Prefill

This opt-in benchmark profile restores the frozen real-router placement used on M890P with the 1224 libraries. The integrated plugin and the EP8 benchmark harness are both needed. Loading the plugin alone leaves the original expert placement intact.

The placement uses the training seed 1741. Each of the 40 layers has 384 logical experts and 392 physical slots. Each rank holds 49 slots. Eight replicated experts per layer use different physical IDs for even and odd source ranks. The logical router, top-k weights and checkpoint files stay unchanged. The harness redistributes the packed weights in the new worker's device memory before memory profiling, checks inverse transport and compares a small expert forward before and after each move. It also chooses a deterministic K512 tie order and packs Index Q with two heads per program and one warp where compatible. Resolving top-k ties can affect selected KV positions.

Run the benchmark on a dedicated eight-card host with TP1, EP8, real routing and the 1017 checkpoint. Use the same common Prefill flags as the control, including bounded replay, 131072 context, 16 sequence slots, the automatic batched-token budget, 0.80 memory utilization and the target plus sampler timer. The original launcher path is the first argument to this script. The example assumes the working directory is the repository root, the environment already points to the built plugin and the common array contains the model and backend options.

```bash
source scripts/dsv41_dp32_profile.sh prefill_ep8
numactl --cpunodebind=0 "$VIRTUAL_ENV/bin/python" -m torch.distributed.run \
  --standalone --nproc-per-node=8 \
  benchmarks/dsv41_ep8/run.py "$LAUNCHER" "${COMMON[@]}" \
  --data-parallel-size 8 --kv-cache-dtype nvfp4_ds_mla \
  --max-num-seqs 16 --gpu-memory-utilization 0.80 --routing real --seed 27183 \
  --case 'p4k=1*4096@131072' --case 'p8k=2*4096@131072' \
  --case 'p16k=4*4096@131072' --case 'p32k=8*4096@131072' \
  --case 'p64k=16*4096@131072' --output-json "$OUTPUT_JSON"
```

Every worker writes per-case placement diagnostics alongside the timing JSON. Check all 40 layer IDs, dispatch counts and finite outputs. Use the same seed and workload for a controlled comparison. The harness is scoped to these standalone benchmark processes. It does not affect service startup, model accuracy runs or DP32 Decode.

The bundled placement targets this specific checkpoint and eight EP ranks.
An alternate calibrated JSON can be passed via `DSV41_EP_PLACEMENT`. It must
declare `world_size`, `logical_experts`, ordered module `prefixes` and a
`layers` entry per module with `ids` and `even_replicas`. The worker checks
the placement against the live model, group, bank shapes and workspace before
moving weights. Use the same file on all ranks. This harness does not select
a placement automatically or change normal serving.
