"""Rebuild the B-M1 publication from restored, already computed measurements."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MANIFESTS = HERE.parent / "results" / "manifests"


def read(path):
    return json.loads(path.read_bytes())


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected bytes in {path.name}")


def replay(root, output):
    # Import only the pinned .py files copied into a fresh directory (no cached bytecode).
    from bm1_plan import load_prior_assets, build_bm1_graph
    from bm1_report import publish_bm1

    plus = root / "study_results" / "plus"
    ax = root / "study_results" / "ax"
    folder = root / "B" / "evaluation"
    original = root / "B" / "published" / "experiment_manifest.json"
    with (MANIFESTS / "publication.csv").open(encoding="utf-8") as f:
        receipt = next(r for r in csv.DictReader(f) if r["source"] == original.name)
    check(original, receipt["original_sha256"])
    meta = read(original)
    expected = meta.pop("files")
    refs, predictions, features, servers, provenance = load_prior_assets(plus, ax)
    graph, matrix, _ = build_bm1_graph(refs, predictions, features, servers, options=meta["options"])
    graph = json.loads(json.dumps(graph))
    if graph != read(folder / "graph.json") or provenance != meta["provenance"]:
        raise ValueError("Upstream graph or lineage mismatch")
    if set(graph) != set(meta["tasks"]) or any(t["status"] != "verified" for t in meta["tasks"].values()):
        raise ValueError("Incomplete B-M1 evaluation")
    # Preserve the controller's recorded iteration order.
    graph = read(folder / "graph.json")
    results = {k: read(folder / "units" / k / "result.json") for k in graph}
    output.mkdir(parents=True, exist_ok=False)
    publish_bm1(output, folder, graph, results, meta, ax_published_dir=ax / "published",
                matrix_rows=matrix, plus_root=plus, ax_root=ax)
    actual = read(output / "experiment_manifest.json")["files"]
    if actual == expected:
        check(output / "experiment_manifest.json", receipt["original_sha256"])
    changed = sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
    print(json.dumps(dict(nodes=len(graph), matrix=len(matrix), files=len(actual), byte_differences=changed)))
    if changed:
        raise SystemExit("Review differing files before using this replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=os.getenv("M1_ASSETS"))
    parser.add_argument("--out", required=True, type=Path, help="Fresh private directory outside the repository")
    args = parser.parse_args()
    if args.assets is None:
        parser.error("Set M1_ASSETS or pass --assets")
    dest = args.out.resolve()
    if dest.is_relative_to(HERE.parent) or dest.is_relative_to(args.assets.resolve()):
        parser.error("Keep private replay outputs separate from source and restored assets")
    with tempfile.TemporaryDirectory() as sandbox:
        for name, digest in read(HERE / "source.json").items():
            source = args.assets / "code" / name
            target = Path(sandbox) / name
            target.write_bytes(source.read_bytes())
            check(target, digest)
        sys.path.insert(0, sandbox)
        replay(args.assets, dest)
