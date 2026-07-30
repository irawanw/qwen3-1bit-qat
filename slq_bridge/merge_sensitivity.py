"""python -m slq_bridge.merge_sensitivity -- combine bit-sharded sensitivity runs.

The Shapley sweep is independent per target bitwidth, so the bits are sharded across
GPUs and their per-shard reports merged here into the single
`sensitivity_p<N>.json` the allocator expects.
"""
import argparse
import glob
import json
import os

from . import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--permutations", type=int, required=True)
    ap.add_argument("--pattern", default=None)
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    pat = a.pattern or os.path.join(run, "reports",
                                    f"sensitivity_p{a.permutations}_*.json")
    shards = sorted(glob.glob(pat))
    if not shards:
        raise SystemExit(f"no shards matching {pat}")

    merged = None
    bits = []
    for p in shards:
        s = json.load(open(p))
        bits.extend(s["bits"])
        if merged is None:
            merged = s
            merged["shards"] = [os.path.basename(p)]
            continue
        for gkey, row in s["groups"].items():
            merged["groups"][gkey]["by_bits"].update(row["by_bits"])
        merged["shards"].append(os.path.basename(p))

    merged["bits"] = sorted(set(bits))
    name = f"sensitivity_p{a.permutations}.json"
    common.write_report(run, name, merged)
    common.event(run, "sensitivity", "shards merged", permutations=a.permutations,
                 shards=len(shards), bits=merged["bits"], report=name)
    print(f"merged {len(shards)} shards -> reports/{name}  bits={merged['bits']}")


if __name__ == "__main__":
    main()
