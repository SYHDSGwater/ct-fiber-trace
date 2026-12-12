"""Internal checks that can be done with aggregate tables alone."""

from __future__ import annotations

from itertools import product
from math import ceil, fsum, isclose, isfinite

from summarize import read, THRESHOLDS


def ensure(flag, message):
    if not flag:
        raise ValueError(message)


def eq(v, w):
    ensure(isclose(float(v), float(w), rel_tol=1e-9, abs_tol=1e-10), f"Expected {w}, got {v}")


def index(path, fields, keys):
    data = read(path)
    table = {tuple(row[key] for key in fields): row for row in data}
    ensure(
        len(table) == len(data) and set(table) == set(keys),
        f"Incomplete or duplicate keys in {path}",
    )
    for row in data:
        for k, v in row.items():
            if k not in fields and v != "":
                ensure(isfinite(float(v)), f"Nonfinite {k} in {path}")
    return table


def mean(table, key):
    return fsum(float(t[key]) * int(t["n"]) for t in table) / sum(int(t["n"]) for t in table)


def aggregate(all_rows, rows, sums, means):
    for name in sums:
        eq(all_rows[name], sum(int(t[name]) for t in rows))
    for name in means:
        eq(all_rows[name], mean(rows, name))
    if "worst" in all_rows:
        eq(all_rows["worst"], max(float(t["worst"]) for t in rows))


def check_curve(row):
    n = int(row["n"])
    ensure(n > 0 and 0 <= int(row["over4"]) <= n, "Invalid tail count")
    eq(row["rate4"], int(row["over4"]) / n)
    ensure(
        0 <= float(row["median"]) <= float(row["p90"]) <= float(row["worst"]),
        "Invalid error quantiles",
    )
    ensure(0 <= float(row["mean"]) <= float(row["worst"]), "Invalid error mean")
    if "max_over4" in row:
        ensure(int(row["over4"]) <= int(row["max_over4"]) <= n, "Invalid excursion count")
        ensure(0 <= float(row["median_ms"]) <= float(row["p90_ms"]), "Invalid timing quantiles")


def audit(home, summary, spans, totals, main, rank, with_external):
    """Check identities across tables. Quantiles require local runs to reproduce."""
    cubes = list(totals)
    groups = cubes + ["pooled"]
    expected = index(home / "skeleton/counts.csv", ["cube", "span"], product(cubes, spans))
    for (cube, span), r in expected.items():
        eq(
            sum(int(r[k]) for k in ("nonsimple", "outside", "short", "coincident", "included")),
            totals[cube],
        )
    for s, n in spans.items():
        eq(sum(int(expected[c, s]["included"]) for c in cubes), n)
    methods = set(main)
    if with_external:
        methods.add("sd2_beam8")
    fields = ["span", "method", "cube"]

    def tracing(name, modes):
        table = index(summary / (name + ".csv"), fields, product(spans, modes, groups))
        for (s, m, c), r in table.items():
            check_curve(r)
            eq(r["n"], spans[s] if c == "pooled" else expected[c, s]["included"])
            if c != "pooled":
                eq(r["macro"], r["mean"])
                continue
            rows = [table[s, m, k] for k in cubes]
            aggregate(
                r,
                rows,
                ["n", "over4", "max_over4", "fallback", "used_model"],
                ["mean", "mean_max", "symmetric"],
            )
            eq(r["macro"], fsum(float(t["mean"]) for t in rows) / len(rows))
        return table

    table = tracing("tracing", methods)
    fitted = ("combined", "registration")
    tracing("jitter", (*fitted, "chord"))
    paired = index(
        summary / "paired.csv",
        ["span", "method", "compared_to"],
        ((s, m, b) for s, m, b in product(spans, fitted, methods) if m != b),
    )
    for (s, m, b), r in paired.items():
        eq(r["n"], spans[s])
        eq(sum(int(r[k]) for k in ("wins", "ties", "losses")), spans[s])
        baseline = table[s, b, "pooled"]
        for x, y in [("mean_gain", "mean"), ("macro_gain", "macro")]:
            eq(r[x], float(baseline[y]) - float(table[s, m, "pooled"][y]))
        eq(r["relative_gain"], float(r["mean_gain"]) / float(baseline["mean"]))
        gaps = [float(table[s, b, k]["mean"]) - float(table[s, m, k]["mean"]) for k in cubes]
        eq(r["cubes_better"], sum(x > 0 for x in gaps))
        eq(r["cubes"], len(gaps))
        leave = [(fsum(gaps) - x) / (len(gaps) - 1) for x in gaps]
        eq(r["leave_one_out_min"], min(leave))
        eq(r["leave_one_out_max"], max(leave))

    ranks = index(summary / "connections.csv", fields, product(spans, rank, groups))
    for (s, m, c), r in ranks.items():
        n = int(r["n"])
        eq(r["missing"], 0)
        ensure(0 < n <= int(table[s, "chord", c]["n"]), "Invalid connection sample size")
        ensure(
            0 <= int(r["wins"]) + int(r["ties"]) <= n and 0 <= float(r["auc"]) <= 1,
            "Invalid ranking summary",
        )
        eq(r["accuracy"], (int(r["wins"]) + 0.5 * int(r["ties"])) / n)
        rates = []
        if m in THRESHOLDS:
            eq(r["threshold"], THRESHOLDS[m][int(s)])
            rates = ["retain", "distractor_pass"]
            for key in rates:
                eq(n * float(r[key]), round(n * float(r[key])))
                ensure(0 <= float(r[key]) <= 1, "Invalid threshold rate")
        if c == "pooled":
            eq(n, {"64": 528, "128": 602}[s])
            aggregate(
                r, [ranks[s, m, k] for k in cubes], ["n", "wins", "ties"], ["accuracy", *rates]
            )
    curves = index(
        summary / "coverage.csv",
        fields + ["coverage"],
        product(spans, fitted, groups, ("0.5", "0.75", "0.9", "1.0")),
    )
    for (s, m, c, q), r in curves.items():
        check_curve(r)
        parent = table[s, m, c]
        eq(r["eligible"], parent["n"])
        eq(r["n"], ceil(int(parent["n"]) * float(q)))
        if q == "1.0":
            for k in ("mean", "median", "p90", "over4", "worst"):
                eq(r[k], parent[k])
    edited = index(
        summary / "review.csv",
        ["method", "location", "cube"],
        product(fitted, ("review", "center"), groups),
    )
    for (m, loc, c), r in edited.items():
        check_curve(r)
        base = table["128", m, c]
        eq(r["n"], base["n"])
        eq(r["before"], base["mean"])
        ensure(int(r["improved"]) + int(r["worse"]) <= int(r["n"]), "Invalid edit counts")
        if c == "pooled":
            aggregate(
                r,
                [edited[m, loc, k] for k in cubes],
                ["n", "over4", "fallback", "improved", "worse", "used_neural_spans"],
                ["before", "mean", "polyline"],
            )
    keys = [
        (s, group, m)
        for s, group, m in product(("0332", "paris"), ("all", "with_outer_controls"), main)
        if group != "all" or m != "extra_tangents"
    ]
    control = index(home / "transfer/summary.csv", ["source", "subset", "method"], keys)
    for (s, group, m), r in control.items():
        n = int(r["n"])
        eq(n, control[s, group, "chord"]["n"])
        if group == "all":
            eq(n, 43 if s == "0332" else 47)
        for col in (
            "over4",
            "wins_vs_chord",
            "ties_vs_chord",
            "wins_by_combined",
            "ties_with_combined",
        ):
            ensure(0 <= int(r[col]) <= n, "Invalid control counts")
        if m == "combined":
            eq(r["wins_vs_chord"], control[s, group, "chord"]["wins_by_combined"])
            eq(r["ties_with_combined"], n)
    print(
        f"Verified {len(cubes)} blocks, {sum(spans.values())} arcs, {len(methods)} methods, 1,130 alternatives and 90 omitted controls in aggregate."
    )
    if (home / "review-budget.csv").is_file():
        budget_check(home / "review-budget.csv", table, edited, groups)


def budget_check(path, tracing, edited, groups):
    """Verify the fixed-size expectation and all count identities."""
    percents = (0, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100)
    policies = ("uniform", "weakest", "priority")
    budget = index(
        path,
        ["method", "location", "cube", "policy", "percent"],
        product(
            ("combined", "registration"), ("center", "review"), groups, policies, map(str, percents)
        ),
    )
    for (method, loc, cube, policy, pct), r in budget.items():
        parent = tracing["128", method, cube]
        finish = edited[method, loc, cube]
        n = int(r["n"])
        k = int(r["clicks"])
        eq(n, parent["n"])
        eq(k, round(n * int(pct) / 100))
        eq(r["baseline"], parent["mean"])
        eq(r["prior_over4"], parent["over4"])
        eq(r["over4"], float(r["prior_over4"]) - float(r["fixed"]) + float(r["added"]))
        ensure(
            -1e-8 <= float(r["fixed"]) <= float(r["touched"]) + 1e-8 <= k + 2e-8,
            "Invalid review counts",
        )
        ensure(float(r["improved"]) + float(r["worsened"]) <= k + 1e-8, "Invalid direction counts")
        ensure(
            -1e-8 <= float(r["over4"]) <= float(r["peak_over4"]) + 1e-8 <= n + 2e-8,
            "Invalid review tails",
        )
        if k:
            eq((float(r["baseline"]) - float(r["mean"])) * n / k, r["per_click"])
        if k == 0 or policy == "uniform" or k == n:
            for field in ("mean", "over4"):
                eq(r[field], (1 - k / n) * float(parent[field]) + k / n * float(finish[field]))
            for dest, source in [("improved", "improved"), ("worsened", "worse")]:
                eq(r[dest], float(finish[source]) * k / n)
        if k == n:
            eq(r["peak_over4"], budget[method, loc, cube, "uniform", "100"]["peak_over4"])
        if k == 0:
            eq(r["peak_over4"], parent["max_over4"])
    print(f"Verified {len(budget)} review budget conditions.")
