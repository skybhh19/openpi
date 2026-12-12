"""Submit validated Ethernet experiments in human-label-first order."""

import datetime
import fcntl
import json
import os
import re
import subprocess
import uuid

from experiment import HERE
from experiment import MANIFEST
from experiment import REPO
from experiment import SUBSETS
from experiment import VALIDATION
from experiment import config_name
from experiment import filter_path
from experiment import provenance
from experiment import sha256

RECORD = HERE / "submitted_jobs.json"
NODES = (
    ("iris", "iris-hi", "iris-hgx-1", "h100"),
    ("iris", "iris-hi", "iris-hgx-2", "h200"),
    ("iliad", "iliad", "iliad-hgx-1", "h200"),
)


def save(record):
    temporary = RECORD.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(RECORD)


def command(args):
    result = subprocess.run(args, cwd=REPO, text=True, capture_output=True, timeout=45, check=False)
    return {
        "command": args,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def main():
    validation = json.loads(VALIDATION.read_text())
    manifest = json.loads(MANIFEST.read_text())
    assert validation["status"] == "passed"
    assert validation["provenance_sha256"] == provenance()
    assert validation["selection_manifest_sha256"] == sha256(MANIFEST)
    assert set(validation["configs"]) == set(SUBSETS)
    for subset in SUBSETS:
        if subset != "full":
            assert json.loads(filter_path(subset).read_text()) == manifest["filters"][subset]["episode_indices"]
        path = REPO / "checkpoints" / config_name(subset) / config_name(subset)
        if path.exists():
            raise FileExistsError(f"Existing experiment must be reconciled before submission: {path}")
    queue = command(["squeue", "-h", "-u", str(os.getuid()), "-o", "%i|%200j"])
    if queue["returncode"] or "eth1210-" in queue["stdout"]:
        raise RuntimeError(f"Cannot safely establish that Ethernet jobs are absent: {queue}")
    (HERE / "logs").mkdir(exist_ok=True)
    with (HERE / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if RECORD.exists():
            raise FileExistsError(f"Refusing duplicate submission; inspect {RECORD}")
        record = {
            "created_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "submission_order": list(SUBSETS),
            "selection_manifest_sha256": sha256(MANIFEST),
            "validation_sha256": sha256(VALIDATION),
            "provenance_sha256": provenance(),
            "resources": {"gpus": 1, "cpus": 16, "memory": "128G", "time": "24:00:00"},
            "placement": "Earliest successful sbatch --test-only estimate, refreshed before each job",
            "execution_order": "Human-label jobs submitted first; final-only saving permits concurrent full/random runs",
            "camera_selection": {"exterior": "23404442", "wrist": "17471093"},
            "jobs": [],
        }
        save(record)
        for subset in SUBSETS:
            probes = []
            for account, partition, node, gpu in NODES:
                args = [
                    f"--account={account}",
                    f"--partition={partition}",
                    f"--nodelist={node}",
                    f"--gres=gpu:{gpu}:1",
                    f"--job-name=eth1210-{subset}",
                    f"--export=ALL,SUBSET={subset}",
                    str(HERE / "train.slurm"),
                ]
                probe = command(["sbatch", "--test-only", *args])
                output = probe["stdout"] + "\n" + probe["stderr"]
                start = re.search(r"to start at (\d{4}-\d{2}-\d{2}T[\d:]+)", output)
                probes.append(
                    {
                        **probe,
                        "node": node,
                        "account": account,
                        "partition": partition,
                        "args": args,
                        "estimate": start[1] if start else None,
                    }
                )
            candidates = [probe for probe in probes if probe["returncode"] == 0 and probe["estimate"]]
            if not candidates:
                record["failed_probes"] = probes
                save(record)
                raise RuntimeError("No successful comparable estimates; no further jobs submitted")
            selected = min(candidates, key=lambda probe: probe["estimate"])
            token = f"ethernet1210-{subset}-{uuid.uuid4().hex[:12]}"
            args = ["sbatch", "--parsable", f"--comment={token}", *selected["args"]]
            entry = {
                "subset": subset,
                "config": config_name(subset),
                "experiment_name": config_name(subset),
                **manifest["filters"][subset],
                "node": selected["node"],
                "account": selected["account"],
                "partition": selected["partition"],
                "estimate_scheduler_time": selected["estimate"],
                "probes": probes,
                "submission_token": token,
                "command": args,
                "status": "submission_intent",
            }
            record["jobs"].append(entry)
            save(record)
            # Intent is persisted before sbatch, so an ambiguous outcome cannot be retried silently.
            result = command(args)
            entry["submission_result"] = result
            save(record)
            if result["returncode"] != 0 or not re.fullmatch(r"\d+(;[^\s]+)?", result["stdout"]):
                raise RuntimeError(f"Submission needs reconciliation: {result}")
            entry.update(job_id=int(result["stdout"].split(";")[0]), status="submitted")
            entry["log"] = str(HERE / "logs" / f"train-{entry['job_id']}.log")
            save(record)
            print(f"Submitted {entry['job_id']} {subset} -> {entry['node']}/{entry['partition']}", flush=True)


if __name__ == "__main__":
    main()
