#!/usr/bin/env python3
"""Check saved benchmark artifacts without starting workloads or changing Git history."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LIMIT = 45 * 1024 * 1024
SECRET_PATTERNS = {
    "private_key": rb"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----",
    "github_token": rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b",
    "huggingface_token": rb"\bhf_[A-Za-z0-9]{24,}\b",
    "aws_access_key": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
}


def read_json(path):
    return json.loads(path.read_text())


def records(folder, stream):
    for path in sorted(folder.glob(f"{stream}_part*.jsonl.gz")):
        with gzip.open(path, "rt") as source:
            for line in source:
                yield json.loads(line)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def classify(path, run):
    if not path.is_relative_to(run):
        return "repository_code_config_or_documentation"
    relative = path.relative_to(run)
    if relative.parts[0] == "source_snapshots":
        return "historical_source_snapshot"
    if relative.parts[0] in ("native_matrix", "native_matrix_stable_tools"):
        return "matrix_reference_pilot_first_attempt_or_repeat"
    if len(relative.parts) > 1:
        return "preflight_smoke_concurrency_or_failure_evidence"
    return "run_metadata_or_review_documentation"


def summarize_runs(folders):
    result = Counter()
    for folder in folders:
        manifest = read_json(folder / "exp_manifest.json")
        requests = list(records(folder, "requests"))
        require(all(row["http_status"] == 200 and not row["error"] for row in requests),
                f"Unsuccessful model request: {folder}")
        episodes_path = folder / "episodes.json"
        if episodes_path.exists():
            episodes = read_json(episodes_path)
            count = len(episodes)
            passed = sum(row["status"] == "passed" for row in episodes)
        else:
            # Replay sessions have no newly executed tool episodes.
            count = manifest["episodes"]
            require(len({row["session_id"] for row in requests}) == count,
                    f"Replay session count mismatch: {folder}")
            require(len(requests) == count * 3, f"Replay turn count mismatch: {folder}")
            passed = count
        require(count == manifest["episodes"], f"Episode count mismatch: {folder}")
        result.update(runs=1, episodes_including_replay=count, passed=passed,
                      failed=count - passed, successful_requests=len(requests))
    return dict(result)


def validate(run):
    generated = {run / "review_manifest.json", run / "review_validation.json"}
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    ).decode().split("\0")
    paths = sorted({ROOT / name for name in names if name} - generated)
    inventory = []
    counts = Counter()
    streams = Counter()
    for path in paths:
        require(path.is_file() and not path.is_symlink(), f"Missing file or symlink: {path}")
        payload = path.read_bytes()
        relative = path.relative_to(ROOT).as_posix()
        require(len(payload) <= LIMIT, f"File exceeds 45 MiB: {relative}")
        require(path.suffix not in (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".tar"),
                f"Model or archive artifact in bundle: {relative}")
        entry = {"path": relative, "bytes": len(payload),
                 "sha256": hashlib.sha256(payload).hexdigest(), "category": classify(path, run)}
        decoded = gzip.decompress(payload) if path.name.endswith(".jsonl.gz") else payload
        for label, pattern in SECRET_PATTERNS.items():
            require(not re.search(pattern, decoded), f"Credential pattern {label}: {relative}")
        if path.suffix == ".json":
            json.loads(decoded)
            counts["json_files"] += 1
        if path.name.endswith(".jsonl.gz"):
            rows = [json.loads(line) for line in decoded.splitlines()]
            entry["jsonl_records"] = len(rows)
            counts["gzip_files"] += 1
            counts["jsonl_records"] += len(rows)
            streams[path.name.split("_part")[0]] += len(rows)
        if path.name.endswith("_tail.log"):
            require(len(decoded.splitlines()) <= 500, f"Engine tail exceeds 500 lines: {relative}")
        inventory.append(entry)

    provenance = read_json(run / "source_snapshots/provenance.json")
    immutable = provenance["preserved_original_artifacts"]
    for item in immutable:
        require(hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() == item["sha256"],
                f"Existing measurement changed: {item['path']}")

    historical_hashes = read_json(run / "native_shard_sha256.json")
    for name, expected in historical_hashes.items():
        require(hashlib.sha256((run / name).read_bytes()).hexdigest() == expected,
                f"Historical shard hash mismatch: {name}")
    require(len(historical_hashes) == 149, "Historical matrix shard list is incomplete")
    snapshot_count = 0
    for snapshot in provenance["snapshots"]:
        for item in snapshot["files"]:
            require(hashlib.sha256((ROOT / item["snapshot_path"]).read_bytes()).hexdigest() == item["sha256"],
                    f"Snapshot hash mismatch: {item['snapshot_path']}")
            snapshot_count += 1
    for directory, protocol in [("native_matrix", "protocol_a"), ("native_matrix_stable_tools", "protocol_b")]:
        frozen = read_json(run / directory / "workload_hashes.json")
        for name, expected in frozen.items():
            path = ROOT / name if name.startswith("data/") else run / "source_snapshots" / protocol / name
            require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                    f"Frozen source/task mismatch: {directory}: {name}")

    first = sorted(path.parent for path in (run / "native_matrix").glob("native*/exp_manifest.json"))
    repeat = sorted(path.parent for path in (run / "native_matrix_stable_tools").glob("native*/exp_manifest.json"))
    final = read_json(run / "native_final_validation.json")
    selected = [run / item["relative_directory"] for item in final["selected_runs"]]
    require(len(first) == 12 and len(repeat) == 6 and len(selected) == 12, "Matrix coverage mismatch")
    selected_summary = summarize_runs(selected)
    require(selected_summary["episodes_including_replay"] == final["selected_episodes_including_replay"],
            "Selected episode total differs from saved validation")
    require(selected_summary["successful_requests"] == final["selected_successful_requests"],
            "Selected request total differs from saved validation")
    require(selected_summary["failed"] == 0, "Selected runs include failed episodes")
    native_commands = 0
    for folder in selected:
        requests = list(records(folder, "requests"))
        require(all(row["ttft_ms"] is not None and row["chunk_mono_ns"]
                    and row["finish_reason"] != "length" for row in requests),
                f"Missing timing or truncated request: {folder}")
        systems = list(records(folder, "sys_metrics"))
        require(systems and all(len(row["gpus"]) == 8 and row["sandbox_cgroups"]["active_sandbox_count"] == 0
                                for row in systems), f"Native GPU/container telemetry mismatch: {folder}")
        require(any(records(folder, "vllm_prom")), f"Missing engine metrics: {folder}")
        require(not list(records(folder, "sandbox_events")), f"Unexpected task container events: {folder}")
        for row in records(folder, "native_events"):
            if row["event"] == "process_exit":
                require(row["exit_code"] == 0, f"Native command failure: {folder}")
                native_commands += 1
    require(native_commands == final["selected_native_commands"], "Native command total mismatch")
    progress = read_json(run / "PROGRESS.json")
    require(all(item["status"] == "not_started" for item in progress["experiments"].values()),
            "Original container matrix status has changed")
    require(not (run / "locked_tasks.txt").exists(), "Unexpected original oracle-frozen task list")

    report = {
        "status": "passed",
        "scope": "Saved artifact integrity and consistency only; no workload execution or performance analysis.",
        "generated_files_excluded_from_inventory": [str(path.relative_to(ROOT)) for path in sorted(generated)],
        "inventory_files": len(inventory),
        "inventory_bytes": sum(item["bytes"] for item in inventory),
        "largest_file": max(inventory, key=lambda item: item["bytes"])["path"],
        "largest_file_bytes": max(item["bytes"] for item in inventory),
        "file_limit_bytes": LIMIT,
        "counts": dict(counts),
        "stream_record_counts": dict(sorted(streams.items())),
        "original_non_markdown_run_files_sha256_verified": len(immutable),
        "historical_matrix_shards_sha256_verified": len(historical_hashes),
        "source_snapshot_files_sha256_verified": snapshot_count,
        "frozen_protocol_a_and_b_sources_and_tasks_verified": True,
        "credential_pattern_hits": 0,
        "credential_scan_scope": "Private-key headers, GitHub/Hugging Face token formats and AWS access-key IDs; not an exhaustive secret detector.",
        "first_matrix": summarize_runs(first),
        "repeat_matrix": summarize_runs(repeat),
        "selected_matrix": {**selected_summary, "native_commands": native_commands},
        "original_container_matrix": "not_started; this bundle does not satisfy its oracle/container gates",
    }
    return inventory, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Saved data/<run_id> directory")
    parser.add_argument("--write", action="store_true", help="Regenerate only review_manifest.json and review_validation.json")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    require(run.is_relative_to(ROOT / "data"), "Run directory must be below this repository's data/")
    inventory, report = validate(run)
    manifest_path, validation_path = run / "review_manifest.json", run / "review_validation.json"
    if args.write:
        timestamp = datetime.now(timezone.utc).isoformat()
        manifest = {"schema_version": "review-1.0", "generated_at_utc": timestamp, "files": inventory}
        report["validated_at_utc"] = timestamp
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        validation_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    else:
        require(read_json(manifest_path)["files"] == inventory, "Inventory changed; review changes before regenerating with --write")
        saved = read_json(validation_path)
        require(all(saved.get(key) == value for key, value in report.items()), "Saved validation differs from current artifacts")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
