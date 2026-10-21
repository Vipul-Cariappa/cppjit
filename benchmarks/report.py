"""Turn pytest-benchmark JSON results into CI reports.

  compare: compare a head build against a base build, write a markdown report
           (the PR comment) and exit 1 when a benchmark got slower than the
           threshold allows.
  export:  convert results to github-action-benchmark's customSmallerIsBetter
           format, one file per kind of call.

Each benchmark is summarised by its fastest round (--stat min): unlike the
median or the mean, it barely moves with the load of a shared CI runner.
Several JSON files per side are reduced to the smallest such value.
"""

import argparse
import json
import math
import sys

KINDS = {
    "first_call": ("First call", "us", 1e6),
    "successive_call": ("Successive calls", "ns", 1e9),
}
SHORT = {"first_call": "first", "successive_call": "hot"}


def load(paths, stat):
    """{name: (kind, group, case, seconds)} over all `paths`."""

    results = {}
    for path in paths:
        with open(path) as f:
            benchmarks = json.load(f)["benchmarks"]
        for b in benchmarks:
            # name is test_<kind>[<group>/<case>]
            test, _, param = b["name"].partition("[")
            kind = test[len("test_") :]
            group, _, case = param[:-1].partition("/")
            t = b["stats"][stat]
            prev = results.get(b["name"])
            if prev is None or t < prev[3]:
                results[b["name"]] = (kind, group, case, t)
    return results


def fmt_time(seconds):
    for unit, scale in (("s", 1), ("ms", 1e3), ("us", 1e6), ("ns", 1e9)):
        if seconds * scale >= 1 or unit == "ns":
            return "%.4g %s" % (seconds * scale, unit)


def fmt_change(ratio):
    return "%+.2f%%" % ((ratio - 1) * 100)


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def compare(args):
    base, head = load(args.base, args.stat), load(args.head, args.stat)
    limit = 1 + args.threshold / 100
    common = sorted(set(base) & set(head))
    rows = []
    for name in common:
        kind, group, case, b = base[name]
        h = head[name][3]
        rows.append((kind, group, case, b, h, h / b, name))
    slower = [r for r in rows if r[5] > limit]
    faster = [r for r in rows if r[5] < 1 / limit]
    added = sorted(set(head) - set(base))
    removed = sorted(set(base) - set(head))

    base_label = "`%s`" % args.base_name
    head_label = "`%s`" % args.head_name

    out = ["<!-- cppjit-benchmark -->", "## Benchmark Report"]
    if slower:
        out.append(
            ":x: %d of %d benchmarks are more than %g%% slower than %s."
            % (len(slower), len(rows), args.threshold, base_label)
        )
    else:
        out.append(
            ":white_check_mark: No benchmark is more than %g%% slower than %s."
            % (args.threshold, base_label)
        )
    if args.base_sha and args.head_sha:
        url = "%s/commit/" % args.repo_url if args.repo_url else None

        def commit(sha):
            return "[`%s`](%s%s)" % (sha[:7], url, sha) if url else "`%s`" % sha[:7]

        out.append(
            "Comparing base (%s) to head (%s), %s times on the same runner."
            % (commit(args.base_sha), commit(args.head_sha), args.stat)
        )
    if args.charts_url:
        out.append("History of `main`: [benchmark charts](%s)." % args.charts_url)
    out.append("")

    # codecov-style summary: one line per kind and group with the geometric
    # mean of its medians; '-' marks a regression and '+' an improvement
    def line(sign, label, b, h, change):
        return "%s %-26s%11s%11s%10s" % (sign, label, b, h, change)

    width = len(line(" ", "", "", "", ""))
    out += [
        "```diff",
        "@@%s@@" % " Benchmark Diff (geomean) ".center(width - 4),
        "##%25s%11s%11s%8s ##" % ("", args.base_name[:10], args.head_name[:10], "+/-"),
        "=" * width,
    ]
    for kind in KINDS:
        for group in sorted({r[1] for r in rows if r[0] == kind}):
            sel = [r for r in rows if r[0] == kind and r[1] == group]
            b = geomean([r[3] for r in sel])
            h = geomean([r[4] for r in sel])
            sign = "-" if h / b > limit else "+" if h / b < 1 / limit else " "
            label = "%s/%s" % (SHORT[kind], group)
            out.append(line(sign, label, fmt_time(b), fmt_time(h), fmt_change(h / b)))
    out.append("=" * width)
    out.append(line("-", "Slower", "", "", str(len(slower))))
    out.append(line("+", "Faster", "", "", str(len(faster))))
    unchanged = len(rows) - len(slower) - len(faster)
    out.append(line(" ", "Unchanged", "", "", str(unchanged)))
    if added:
        out.append(line(" ", "New", "", "", str(len(added))))
    if removed:
        out.append(line(" ", "Removed", "", "", str(len(removed))))
    out += ["```", ""]

    def table(selected):
        lines = [
            "| Benchmark | %s | %s | Δ | |" % (base_label, head_label),
            "|---|---:|---:|---:|---|",
        ]
        for kind, group, case, b, h, ratio, _ in selected:
            mark = ":x:" if ratio > limit else ":rocket:" if ratio < 1 / limit else ""
            lines.append(
                "| %s/%s/`%s` | %s | %s | `%s` | %s |"
                % (
                    SHORT[kind],
                    group,
                    case,
                    fmt_time(b),
                    fmt_time(h),
                    fmt_change(ratio),
                    mark,
                )
            )
        return lines

    changed = sorted(slower, key=lambda r: -r[5]) + sorted(faster, key=lambda r: r[5])
    if changed:
        out += table(changed) + [""]
    out += ["<details><summary>All benchmarks</summary>", ""]
    out += table(rows)
    for name in added:
        out.append("| `%s` | | %s | new | |" % (name, fmt_time(head[name][3])))
    for name in removed:
        out.append("| `%s` | %s | | removed | |" % (name, fmt_time(base[name][3])))
    out += ["", "</details>", ""]

    if args.slower:
        # pytest node ids, to re-run just these and confirm the regression
        with open(args.slower, "w") as f:
            f.writelines("test_calls.py::%s\n" % r[6] for r in slower)

    report = "\n".join(out)
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(report)
    else:
        print(report)
    return 1 if slower else 0


def export(args):
    results = load(args.results, args.stat)
    for kind, path in ((k, getattr(args, k)) for k in KINDS):
        _, unit, scale = KINDS[kind]
        data = [
            {
                "name": "%s/%s" % (group, case),
                "unit": unit,
                "value": round(t * scale, 3),
            }
            for k, group, case, t in sorted(results.values())
            if k == kind
        ]
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("compare", help="compare head against base")
    p.add_argument("--base", nargs="+", required=True, metavar="JSON")
    p.add_argument("--head", nargs="+", required=True, metavar="JSON")
    p.add_argument("--threshold", type=float, default=5.0, help="percent")
    p.add_argument("--base-name", default="main")
    p.add_argument("--head-name", default="head")
    p.add_argument("--base-sha")
    p.add_argument("--head-sha")
    p.add_argument("--repo-url", help="for commit links")
    p.add_argument("--charts-url")
    p.add_argument("--markdown", help="write the report here, not to stdout")
    p.add_argument("--slower", help="write the slower benchmarks' node ids here")
    p.set_defaults(func=compare)

    p = sub.add_parser("export", help="github-action-benchmark input")
    p.add_argument("results", nargs="+", metavar="JSON")
    for kind in KINDS:
        p.add_argument("--" + kind.replace("_", "-"), dest=kind, required=True)
    p.set_defaults(func=export)

    for p in sub.choices.values():
        p.add_argument(
            "--stat",
            default="min",
            choices=("min", "median", "mean"),
            help="pytest-benchmark statistic to compare (default: min)",
        )

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
