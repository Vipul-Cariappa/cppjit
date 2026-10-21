"""Turn the benchmarks' callgrind counts into results.

  collect: read the dumps of a callgrind.sh run into a results JSON:
           {"benchmarks": {test name: instructions}, "commit": ...,
            "fingerprint": ...}.
"""

import argparse
import glob
import json
import os
import sys

TRIGGER = "desc: Trigger: Client Request: "


def collect(args):
    counts = {}
    for path in glob.glob(os.path.join(args.dumps, "callgrind.out*")):
        name = total = None
        with open(path) as f:
            for line in f:
                if line.startswith(TRIGGER):
                    name = line[len(TRIGGER) :].rstrip("\n")
                elif line.startswith(("totals:", "summary:")):
                    total = int(line.split()[1])
        if name is not None and total is not None:
            counts[name] = total
    baseline = counts.pop("baseline", None)
    if baseline is None or not counts:
        sys.exit("%s has no benchmark dumps; did callgrind run?" % args.dumps)
    results = {
        "commit": args.commit,
        "fingerprint": args.fingerprint,
        "benchmarks": {k: max(v - baseline, 0) for k, v in sorted(counts.items())},
    }
    with open(args.output, "w") as f:
        json.dump(results, f, indent=1)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("collect", help="callgrind dumps to results")
    p.add_argument("dumps", help="directory of callgrind.out* files")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--commit", help="the measured commit, for the report")
    p.add_argument(
        "--fingerprint",
        help="the toolchain and environment; counts compare only within one",
    )
    p.set_defaults(func=collect)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
