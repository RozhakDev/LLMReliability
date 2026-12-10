verify_hardware() {
  local status_out
  if ! status_out="$(colab_cmd status -s "$SESSION_NAME" </dev/null 2>&1)"; then
    log_warn "hw_status_failed" "detail=${status_out//$'\n'/ }"
    return 1
  fi

  if ! grep -Fq "Hardware: ${GPU_TYPE}" <<< "$status_out" || ! grep -Fq "Shape: High-RAM" <<< "$status_out"; then
    log_warn "hw_shape_mismatch" "expected=${GPU_TYPE}_High-RAM" "actual=${status_out//$'\n'/ }"
    return 1
  fi

  local probe_out rc=0
  probe_out="$(timeout "$VERIFY_TIMEOUT_SEC" env COLAB_CLI_ASSIGN_RETRIES="$ASSIGN_RETRIES" COLAB_CLI_REQUEST_TIMEOUT="$REQUEST_TIMEOUT_SEC" \
    colab --auth "$AUTH_PROVIDER" exec -s "$SESSION_NAME" --timeout "$VERIFY_TIMEOUT_SEC" \
    --env "MIN_VRAM_GB=${MIN_VRAM_GB}" \
    --env "MIN_DISK_GB=${MIN_DISK_GB}" \
    --env "GPU_TYPE=${GPU_TYPE}" <<'PY' 2>&1
import os, shutil, subprocess, sys
import torch

smi = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
    capture_output=True, text=True, check=False,
)
if not torch.cuda.is_available():
    sys.exit("cuda_unavailable")
gpu_name = torch.cuda.get_device_name(0)
free_b, total_b = torch.cuda.mem_get_info(0)
vram_gb = total_b / (1024 ** 3)
free_vram_gb = free_b / (1024 ** 3)
mem_kb = 0
with open("/proc/meminfo", encoding="utf-8") as f:
    for line in f:
        if line.startswith("MemTotal:"):
            mem_kb = int(line.split()[1])
            break
ram_gb = mem_kb / (1024 ** 2)
disk_gb = shutil.disk_usage("/content").free / (1024 ** 3)
print(f"gpu={gpu_name} | vram_gb={vram_gb:.2f} | free_vram_gb={free_vram_gb:.2f} | ram_gb={ram_gb:.2f} | disk_gb={disk_gb:.2f} | smi={smi.stdout.strip()}")
if os.environ["GPU_TYPE"].lower() not in gpu_name.lower():
    sys.exit(f"gpu_mismatch:{gpu_name}")
if vram_gb < float(os.environ["MIN_VRAM_GB"]):
    sys.exit(f"vram_low:{vram_gb:.2f}")
if disk_gb < float(os.environ["MIN_DISK_GB"]):
    sys.exit(f"disk_low:{disk_gb:.2f}")
PY
)" || rc=$?

  if (( rc != 0 )); then
    log_warn "hw_probe_failed" "detail=${probe_out//$'\n'/ }"
    return 1
  fi
  log_info "hw_verified" "${probe_out//$'\n'/ }"
}

mount_and_verify_drive() {
  log_info "drive_mount_start" "mount=${DRIVE_MOUNT}"
  colab_cmd drivemount -s "$SESSION_NAME" "$DRIVE_MOUNT" || true

  local out rc=0
  out="$(timeout "$VERIFY_TIMEOUT_SEC" env COLAB_CLI_ASSIGN_RETRIES="$ASSIGN_RETRIES" COLAB_CLI_REQUEST_TIMEOUT="$REQUEST_TIMEOUT_SEC" \
    colab --auth "$AUTH_PROVIDER" exec -s "$SESSION_NAME" --timeout "$VERIFY_TIMEOUT_SEC" \
    --env "DRIVE_MOUNT=${DRIVE_MOUNT}" \
    --env "DRIVE_WORKSPACE=${DRIVE_WORKSPACE}" \
    --env "DRIVE_REQUIRED_SUBPATH=${DRIVE_REQUIRED_SUBPATH}" <<'PY' 2>&1
import os, sys
from pathlib import Path

mount = os.environ["DRIVE_MOUNT"]
ws = Path(os.environ["DRIVE_WORKSPACE"])
req = ws / os.environ["DRIVE_REQUIRED_SUBPATH"]
if not os.path.ismount(mount):
    sys.exit(f"not_mounted:{mount}")
if not req.is_dir():
    sys.exit(f"missing_subpath:{req}")
print(f"mount={mount} | workspace={ws}")
PY
)" || rc=$?

  if (( rc != 0 )); then
    log_warn "drive_verify_failed" "detail=${out//$'\n'/ }"
    return 1
  fi
  log_info "drive_verified" "${out//$'\n'/ }"
}

run_drive_io_probe() {
  local out rc=0
  out="$(timeout "$VERIFY_TIMEOUT_SEC" env COLAB_CLI_ASSIGN_RETRIES="$ASSIGN_RETRIES" COLAB_CLI_REQUEST_TIMEOUT="$REQUEST_TIMEOUT_SEC" \
    colab --auth "$AUTH_PROVIDER" exec -s "$SESSION_NAME" --timeout "$VERIFY_TIMEOUT_SEC" \
    --env "DRIVE_WORKSPACE=${DRIVE_WORKSPACE}" <<'PY' 2>&1
import os, sys, uuid
from pathlib import Path

probe = Path(os.environ["DRIVE_WORKSPACE"]) / f".colab_smoke_{uuid.uuid4().hex[:8]}.tmp"
payload = f"ok:{uuid.uuid4().hex}"
try:
    probe.write_text(payload, encoding="utf-8")
    if probe.read_text(encoding="utf-8") != payload:
        sys.exit("io_probe_mismatch")
    print(f"probe={probe.name}")
finally:
    if probe.exists():
        probe.unlink()
PY
)" || rc=$?

  if (( rc != 0 )); then
    log_error "drive_io_failed" "detail=${out//$'\n'/ }"
    return 1
  fi
  log_info "drive_io_ok" "${out//$'\n'/ }"
}
