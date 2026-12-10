colab_cmd() {
  COLAB_CLI_ASSIGN_RETRIES="$ASSIGN_RETRIES" \
  COLAB_CLI_REQUEST_TIMEOUT="$REQUEST_TIMEOUT_SEC" \
  colab --auth "$AUTH_PROVIDER" "$@"
}

colab_is_fatal_alloc_error() {
  local text="$1"
  grep -Eiq 'http 400|rejected accelerator|http 401|http 403|no valid default credentials|unsupported value|eoferror|enter the authorization code' <<< "$text"
}

colab_has_session() {
  colab_cmd status -s "$SESSION_NAME" </dev/null >/dev/null 2>&1
}

colab_stop_session() {
  local force="${1:-0}"
  if [[ "$force" != "1" && "${SESSION_ACTIVE:-0}" != "1" ]]; then
    return 0
  fi
  log_info "session_stop" "session=${SESSION_NAME}"
  timeout 45 env COLAB_CLI_ASSIGN_RETRIES="$ASSIGN_RETRIES" COLAB_CLI_REQUEST_TIMEOUT="$REQUEST_TIMEOUT_SEC" \
    colab --auth "$AUTH_PROVIDER" stop -s "$SESSION_NAME" </dev/null >/dev/null 2>&1 || true
  SESSION_ACTIVE=0
}

colab_check_keyring() {
  [[ "$AUTH_PROVIDER" == "oauth2" ]] || return 0
  [[ "${SKIP_KEYRING_CHECK:-0}" == "1" ]] && return 0
  local kr
  kr="$(python3 -c 'import keyring; kr=keyring.get_keyring(); print(type(kr).__module__ + "." + type(kr).__name__)' 2>/dev/null || printf 'unknown')"
  log_info "keyring_backend" "backend=${kr}"
  if [[ "$kr" == *"fail.Keyring"* || "$kr" == *"null.Keyring"* ]]; then
    log_error "keyring_not_persistent" "backend=${kr}" "hint=pip_install_keyrings_alt_and_set_keyringrc"
    return 1
  fi
}

colab_require_auth() {
  if ! command -v colab >/dev/null 2>&1; then
    log_error "preflight_failed" "reason=colab_not_found"
    return 1
  fi
  colab_check_keyring || return 1
  local out rc=0
  out="$(colab_cmd whoami </dev/null 2>&1)" || rc=$?
  if (( rc != 0 )); then
    log_error "auth_required" "hint=run_colab_whoami_first" "detail=${out//$'\n'/ }"
    return 1
  fi
  log_info "auth_ok" "provider=${AUTH_PROVIDER}"
}

colab_check_auth() {
  local colab_bin
  if ! colab_bin="$(command -v colab)"; then
    log_error "preflight_failed" "reason=colab_not_found"
    return 1
  fi
  log_info "colab_binary" "path=${colab_bin}"
  colab_check_keyring || return 1

  local out rc=0
  out="$(colab_cmd whoami </dev/null 2>&1)" || rc=$?
  if (( rc != 0 )); then
    log_error "auth_failed" "hint=run_colab_whoami_interactively" "detail=${out//$'\n'/ }"
    return 1
  fi
  log_info "auth_ok" "provider=${AUTH_PROVIDER}"
  printf '%s\n' "$out" >&2

  colab_cmd sessions </dev/null >&2 || true
  colab_cmd usage </dev/null >&2 || true
}

colab_acquire_a100() {
  local attempt=0
  local out rc

  if colab_has_session; then
    log_warn "stale_session_cleanup" "session=${SESSION_NAME}"
    colab_stop_session 1
  fi

  while true; do
    attempt=$(( attempt + 1 ))
    if (( MAX_ALLOC_ATTEMPTS > 0 && attempt > MAX_ALLOC_ATTEMPTS )); then
      log_error "alloc_exhausted" "attempts=$(( attempt - 1 ))"
      return 1
    fi

    log_info "alloc_attempt" "attempt=${attempt}" "gpu=${GPU_TYPE}" "shape=High-RAM" "session=${SESSION_NAME}"
    rc=0
    out="$(colab_cmd new -s "$SESSION_NAME" --gpu "$GPU_TYPE" --high-mem </dev/null 2>&1)" || rc=$?

    if (( rc == 0 )); then
      SESSION_ACTIVE=1
      log_info "alloc_ok" "attempt=${attempt}" "session=${SESSION_NAME}"
      return 0
    fi

    if colab_is_fatal_alloc_error "$out"; then
      log_error "alloc_fatal" "attempt=${attempt}" "detail=${out//$'\n'/ }"
      return 2
    fi

    log_warn "alloc_unavailable" "attempt=${attempt}" "detail=${out//$'\n'/ }"
    backoff_sleep "$attempt" "alloc_retry"
  done
}
