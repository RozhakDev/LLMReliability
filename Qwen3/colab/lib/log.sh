log_emit() {
  local level="$1"
  local event="$2"
  shift 2
  local ts
  ts="$(TZ="$LOG_TIMEZONE" date '+%Y-%m-%d %H:%M:%S')"
  local line="${ts} | ${level} | ${event}"
  local kv
  for kv in "$@"; do
    line+=" | ${kv}"
  done
  printf '%s\n' "$line" >&2
  if [[ -n "${RUNNER_LOG_FILE:-}" ]]; then
    printf '%s\n' "$line" >> "$RUNNER_LOG_FILE"
  fi
}

log_info() { log_emit "INFO" "$@"; }
log_warn() { log_emit "WARN" "$@"; }
log_error() { log_emit "ERROR" "$@"; }

backoff_delay() {
  local attempt="$1"
  local base="$2"
  local cap="$3"
  local exp=$(( attempt > 10 ? 10 : attempt - 1 ))
  local ceil=$(( base * (1 << exp) ))
  (( ceil > cap )) && ceil="$cap"
  local span=$(( ceil - base + 1 ))
  (( span < 1 )) && span=1
  printf '%d\n' $(( base + (RANDOM % span) ))
}

backoff_sleep() {
  local attempt="$1"
  local reason="$2"
  local delay
  delay="$(backoff_delay "$attempt" "$INITIAL_WAIT_SEC" "$MAX_WAIT_SEC")"
  log_info "backoff_wait" "attempt=${attempt}" "delay_sec=${delay}" "reason=${reason}"
  sleep "$delay" &
  wait $!
}
