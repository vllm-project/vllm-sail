#!/usr/bin/env bash
# Source before importing DeepGEMM or capturing graphs. Use a fresh process for each profile.
_dsv41_profile() {
    case "${1:-}" in
        decode|prefill|prefill_ep8) ;;
        *) [[ "${1:-}" =~ ^d[1-9][0-9]*$ ]] || {
            echo 'Expected d<batch-size>, decode, prefill or prefill_ep8' >&2
            return 2
        } ;;
    esac
    local enabled=1 pf=0
    if [[ "$1" == prefill* ]]; then enabled=0; pf=1; fi
    if [[ "$1" == prefill_ep8 ]]; then
        export VLLM_SAIL_SIMULATE_UNIFORM_EXPERTS=0
        export VLLM_SAIL_SIMULATE_ROUND_ROBIN_EXPERTS=0
        export VLLM_MOE_ROUTING_SIMULATION_STRATEGY=
    fi
    local key
    for key in MASK_I32 VERIFY_POS WV_O HS64 MHC_FP8 Q_NORM_FP8 GROUP_QKV GREEDY_MARKOV; do
        export "VLLM_SAIL_DSV41_${key}=$enabled"
    done
    for key in PREFILL_PAIR PREFILL_BLOCK COMPACT_HEAD; do
        export "VLLM_SAIL_DSV41_${key}=$pf"
    done
    export DG_JIT_DISABLE_SHORTCUT_CACHE=1
    export DG_MEGAMOE_FP4_DECODE_BM=0 DG_MEGAMOE_FP4_DECODE_BM128=0
    # Allow the installed SDK and the caller to tune the active path.
    # The disabled BM128 variant does not need a forced token range.
    export DG_MEGAMOE_FP4_DECODE_REG_QUANT="${DG_MEGAMOE_FP4_DECODE_REG_QUANT:-1}" DG_MEGAMOE_L2_PIPELINE_MIN_EXPERTS="${DG_MEGAMOE_L2_PIPELINE_MIN_EXPERTS:-14}"
    # W12 is selected by the SDK using measured expert load, not a batch name.
    export DG_MEGAMOE_FP4_DECODE_MAX_AVG_M="${DG_MEGAMOE_FP4_DECODE_MAX_AVG_M:-44}"
    export DG_MEGAMOE_FP4_DECODE="$enabled"
}
_dsv41_profile "$@" || return 2
unset -f _dsv41_profile
