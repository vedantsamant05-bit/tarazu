"""Send a batch of applications to /api/drift and report it. Run: python monitor.py [batch.csv]

Exits 1 only if the model score drifts; drifting inputs are reported as warnings.
"""
import csv
import json
import os
import sys
import urllib.request

URL = os.environ.get("API_URL", "https://credit-default-risk.vercel.app")
TEXT = {"home_ownership", "purpose"}


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: v if k in TEXT else float(v) if v else None for k, v in row.items()}
                for row in csv.DictReader(f)]


def check(features):
    """Return (lines to print, exit code) for a /api/drift response."""
    lines = []
    for name, r in sorted(features.items(), key=lambda kv: -kv[1]["psi"]):
        prefix = "::warning::" if r["status"] == "drift" else ""
        lines.append(f"{prefix}{name}: PSI {r['psi']:.3f} ({r['status']})")
    return lines, int(features["score"]["status"] == "drift")


def main(path="monitor/batch.csv"):
    body = json.dumps({"applications": load(path)}).encode()
    request = urllib.request.Request(f"{URL}/api/drift", body, {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        lines, code = check(json.load(response)["features"])
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
