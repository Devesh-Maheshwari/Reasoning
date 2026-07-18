#!/usr/bin/env bash
# Deterministic checkpoint tarball basename for /staging/$CHTC_USER/checkpoints/.
# Sourced by train_ppo.sh / train_grpo.sh and submit_train_*.sh so Condor echo
# matches the file written on the execute node.
#
# Usage (after sourcing):
#   chtc_ckpt_tar_basename ppo  <variant> <run_name> <dataset> <model_path> <lp_alpha> [<seed>] [<l1_mode>]
#   chtc_ckpt_tar_basename grpo <variant> <run_name> <dataset> <model_path> <lp_alpha> [<seed>] [<l1_mode>]
#
# Pattern:
#   {ppo|grpo}-{variant}-{run}__{dataset}__{model_slug}
#       [__lp{alpha}][__l1{exact|max}][__s{seed}].tar.gz
#
# Suffix rules (so historical runs reproduce bit-for-bit):
#   __lp{alpha}    only if lp_alpha > 0
#   __l1{mode}     only if l1_mode != "" and != "off"
#   __s{seed}      only if seed != "" and != "42" (verl's default)
#
# model_slug: HF id or path with / : → _, non-alnum → _, capped length.

chtc__slug() {
  printf '%s' "$1" | tr '/: ' '___' | LC_ALL=C tr -c 'a-zA-Z0-9._+-' '_' | tr -s '_' | sed 's/^_//;s/_$//'
}

# Args: algo variant run_name dataset model_path [lp_alpha] [seed] [l1_mode]
chtc_ckpt_tar_basename() {
  local algo="$1" variant="$2" run_name="$3" dataset="$4" model_path="$5"
  local lp_alpha="${6:-0}"
  local seed="${7:-}"
  local l1_mode="${8:-off}"
  local ms ds lp sd l1 suf=""
  ms="$(chtc__slug "$model_path")"
  ms="${ms:0:72}"
  [[ -z "$ms" ]] && ms=model
  ds="$(chtc__slug "$dataset")"
  ds="${ds:0:24}"
  [[ -z "$ds" ]] && ds=data
  if awk -v a="${lp_alpha}" 'BEGIN { exit !(a+0 > 0) }'; then
    lp="$(chtc__slug "${lp_alpha}")"
    lp="${lp:0:16}"
    suf="${suf}__lp${lp}"
  fi
  if [[ -n "${l1_mode}" && "${l1_mode}" != "off" ]]; then
    l1="$(chtc__slug "${l1_mode}")"
    l1="${l1:0:12}"
    suf="${suf}__l1${l1}"
  fi
  # Only append seed suffix when it's non-default; keeps legacy paths intact.
  if [[ -n "${seed}" && "${seed}" != "42" ]]; then
    sd="$(chtc__slug "${seed}")"
    sd="${sd:0:8}"
    suf="${suf}__s${sd}"
  fi
  printf '%s' "${algo}-${variant}-${run_name}__${ds}__${ms}${suf}.tar.gz"
}
