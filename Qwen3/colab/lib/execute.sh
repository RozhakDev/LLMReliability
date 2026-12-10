is_transient_exec_error() {
  local log_file="$1"
  grep -Eiq \
    'connection was lost|kernel dead|kernel restarting|appears to be lost|timeout waiting for|http 401|http 404|websocket|broken pipe|remotedisconnected|readtimeout' \
    "$log_file"
}

export_session_log() {
  local out_file="$1"
  colab_cmd log -s "$SESSION_NAME" -o "$out_file" </dev/null >/dev/null 2>&1 || true
}

run_notebook_once() {
  local src_nb="$1"
  local attempt_dir="$2"
  mkdir -p "$attempt_dir"

  local staged_nb="${attempt_dir}/$(basename "$src_nb")"
  local attempt_log="${attempt_dir}/exec.log"
  cp "$src_nb" "$staged_nb"

  log_info "exec_start" "notebook=${staged_nb}" "timeout_sec=${EXEC_TIMEOUT_SEC}"
  local rc=0
  colab_cmd exec -s "$SESSION_NAME" --timeout "$EXEC_TIMEOUT_SEC" -f "$staged_nb" </dev/null 2>&1 | tee "$attempt_log" || rc="${PIPESTATUS[0]}"

  export_session_log "${attempt_dir}/execution_log.md"

  if (( rc == 0 )); then
    log_info "exec_ok" "output_dir=${attempt_dir}"
    return 0
  fi

  if is_transient_exec_error "$attempt_log"; then
    log_warn "exec_interrupted" "rc=${rc}" "log=${attempt_log}"
    return 10
  fi

  log_error "exec_fatal" "rc=${rc}" "log=${attempt_log}"
  return 1
}

verify_drive_artifacts() {
  local out rc=0
  out="$(timeout "$VERIFY_TIMEOUT_SEC" env COLAB_CLI_ASSIGN_RETRIES="$ASSIGN_RETRIES" COLAB_CLI_REQUEST_TIMEOUT="$REQUEST_TIMEOUT_SEC" \
    colab --auth "$AUTH_PROVIDER" exec -s "$SESSION_NAME" --timeout "$VERIFY_TIMEOUT_SEC" \
    --env "DRIVE_WORKSPACE=${DRIVE_WORKSPACE}" \
    --env "DRIVE_RESULTS_SUBPATH=${DRIVE_RESULTS_SUBPATH}" \
    --env "EXPECTED_ARTIFACTS=${EXPECTED_ARTIFACTS}" <<'PY' 2>&1
import os, sys
from pathlib import Path

results = Path(os.environ["DRIVE_WORKSPACE"]) / os.environ["DRIVE_RESULTS_SUBPATH"]
expected = [x.strip() for x in os.environ["EXPECTED_ARTIFACTS"].split(",") if x.strip()]
missing = [name for name in expected if not (results / name).is_file()]
print(f"results_dir={results} | present={len(expected) - len(missing)}/{len(expected)}")
if missing:
    sys.exit("missing_artifacts:" + ",".join(missing))
PY
)" || rc=$?

  if (( rc != 0 )); then
    log_warn "artifacts_incomplete" "detail=${out//$'\n'/ }"
    return 1
  fi
  log_info "artifacts_verified" "${out//$'\n'/ }"
}
