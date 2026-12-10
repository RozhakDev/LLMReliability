#!/usr/bin/env bash
set -Eeuo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly QWEN3_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${SCRIPT_DIR}/config.env"
source "${SCRIPT_DIR}/lib/log.sh"
source "${SCRIPT_DIR}/lib/colab.sh"
source "${SCRIPT_DIR}/lib/verify.sh"
source "${SCRIPT_DIR}/lib/execute.sh"

SESSION_ACTIVE=0
RUN_DIR=""
RUNNER_LOG_FILE=""

usage() {
  cat <<'EOF'
Usage: bash Qwen3/colab/run.sh <check-auth|smoke-test|run> [options]

Options:
  -s, --session NAME           Colab session name (default: qwen3_a100)
      --auth oauth2|adc        Auth provider (default: oauth2)
      --max-alloc-attempts N   Max allocation retries, 0=unlimited (default: 0)
      --max-run-retries N      Max auto-resume retries, 0=unlimited (default: 0)
      --exec-timeout SEC       Idle timeout for colab exec, 0=unlimited (default: 1800)
      --keep-session           Keep VM alive on exit (default: stop automatically)
  -h, --help                   Show this help
EOF
}

cleanup() {
  if [[ "$KEEP_SESSION" == "1" ]]; then
    if [[ "$SESSION_ACTIVE" == "1" ]]; then
      log_warn "session_kept" "session=${SESSION_NAME}"
    fi
    return 0
  fi
  colab_stop_session 0
}

on_signal() {
  log_warn "signal_received" "action=abort"
  exit 130
}

init_run_dir() {
  local mode="$1"
  local stamp base
  stamp="$(TZ="$LOG_TIMEZONE" date '+%Y%m%d_%H%M%S')"
  if [[ "$RUNS_ROOT" == /* ]]; then
    base="$RUNS_ROOT"
  else
    base="${QWEN3_DIR}/${RUNS_ROOT}"
  fi
  RUN_DIR="${base}/${mode}_${stamp}"
  mkdir -p "$RUN_DIR"
  RUNNER_LOG_FILE="${RUN_DIR}/runner.log"
}

provision_and_mount() {
  local attempt=0
  local rc
  while true; do
    attempt=$(( attempt + 1 ))
    rc=0
    colab_acquire_a100 || rc=$?
    (( rc == 2 )) && return 2
    (( rc != 0 )) && return 1

    if verify_hardware && mount_and_verify_drive; then
      return 0
    fi

    colab_stop_session 1
    if (( MAX_ALLOC_ATTEMPTS > 0 && attempt >= MAX_ALLOC_ATTEMPTS )); then
      log_error "provision_exhausted" "attempts=${attempt}"
      return 1
    fi
    backoff_sleep "$attempt" "verify_or_mount_retry"
  done
}

cmd_smoke_test() {
  colab_require_auth
  init_run_dir "smoke"
  log_info "smoke_test_start" "run_dir=${RUN_DIR}"
  provision_and_mount
  run_drive_io_probe
  colab_cmd usage </dev/null >&2 || true
  export_session_log "${RUN_DIR}/execution_log.md"
  log_info "smoke_test_ok" "run_dir=${RUN_DIR}"
}

cmd_run() {
  local src_nb="${QWEN3_DIR}/${NOTEBOOK_REL_PATH}"
  if [[ ! -f "$src_nb" ]]; then
    log_error "notebook_missing" "path=${src_nb}"
    return 1
  fi
  colab_require_auth

  init_run_dir "run"
  log_info "run_start" "notebook=${src_nb}" "run_dir=${RUN_DIR}"

  local run_attempt=0
  local rc
  while true; do
    run_attempt=$(( run_attempt + 1 ))
    if (( MAX_RUN_RETRIES > 0 && run_attempt > MAX_RUN_RETRIES )); then
      log_error "run_retries_exhausted" "attempts=$(( run_attempt - 1 ))"
      return 1
    fi

    provision_and_mount

    rc=0
    run_notebook_once "$src_nb" "${RUN_DIR}/attempt_${run_attempt}" || rc=$?

    if (( rc == 0 )); then
      verify_drive_artifacts || true
      log_info "run_completed" "attempts=${run_attempt}" "run_dir=${RUN_DIR}"
      return 0
    fi

    colab_stop_session 1
    if (( rc != 10 )); then
      return "$rc"
    fi

    backoff_sleep "$run_attempt" "auto_resume"
  done
}

main() {
  if (( $# < 1 )); then
    usage
    return 2
  fi

  local subcmd="$1"
  shift
  case "$subcmd" in
    -h|--help) usage; return 0 ;;
    check-auth|smoke-test|run) ;;
    *) log_error "unknown_command" "cmd=${subcmd}"; usage; return 2 ;;
  esac

  while (( $# > 0 )); do
    case "$1" in
      -s|--session) [[ $# -ge 2 ]] || { log_error "missing_value" "opt=${1}"; return 2; }; SESSION_NAME="$2"; shift 2 ;;
      --auth) [[ $# -ge 2 ]] || { log_error "missing_value" "opt=${1}"; return 2; }; AUTH_PROVIDER="$2"; shift 2 ;;
      --max-alloc-attempts) [[ $# -ge 2 ]] || { log_error "missing_value" "opt=${1}"; return 2; }; MAX_ALLOC_ATTEMPTS="$2"; shift 2 ;;
      --max-run-retries) [[ $# -ge 2 ]] || { log_error "missing_value" "opt=${1}"; return 2; }; MAX_RUN_RETRIES="$2"; shift 2 ;;
      --exec-timeout) [[ $# -ge 2 ]] || { log_error "missing_value" "opt=${1}"; return 2; }; EXEC_TIMEOUT_SEC="$2"; shift 2 ;;
      --keep-session) KEEP_SESSION=1; shift ;;
      -h|--help) usage; return 0 ;;
      *) log_error "unknown_option" "opt=${1}"; usage; return 2 ;;
    esac
  done

  trap cleanup EXIT
  trap on_signal INT TERM

  case "$subcmd" in
    check-auth) colab_check_auth ;;
    smoke-test) cmd_smoke_test ;;
    run) cmd_run ;;
  esac
}

main "$@"
