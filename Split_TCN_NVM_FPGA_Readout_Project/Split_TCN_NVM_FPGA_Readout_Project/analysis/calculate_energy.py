from __future__ import annotations
import argparse, json

p = argparse.ArgumentParser()
p.add_argument("--cycles", type=int, required=True)
p.add_argument("--frequency_mhz", type=float, default=80.0)
p.add_argument("--active_power_w", type=float, required=True)
p.add_argument("--idle_power_w", type=float, required=True)
p.add_argument("--window_rate_hz", type=float, default=10.0)
args = p.parse_args()

latency_s = args.cycles / (args.frequency_mhz * 1e6)
result = {
    "latency_ms": latency_s * 1e3,
    "total_energy_mJ": args.active_power_w * latency_s * 1e3,
    "incremental_energy_mJ":
        (args.active_power_w - args.idle_power_w) * latency_s * 1e3,
    "communication_bytes_per_window": 64,
    "communication_bytes_per_second": 64 * args.window_rate_hz,
}
print(json.dumps(result, indent=2))
