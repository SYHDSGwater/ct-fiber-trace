"""Print the main comparisons from released aggregate tables, without downloads.

This checks arithmetic across the saved tables. It cannot validate an input
mesh, run a geometric proof, establish surface identity or verify readability.
"""
import json
import math
from pathlib import Path


TABLES = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((TABLES / (name + ".json")).read_bytes())


def check(actual, expected, context):
    if isinstance(actual, float) or isinstance(expected, float):
        same = math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-7)
    else:
        same = actual == expected
    if not same:
        raise ValueError(f"{context} mismatch ({actual} vs {expected})")


def effect(label, before, after):
    delta = after - before
    print(f"  {label:<33} {before:>12,.0f} -> {after:>12,.0f}"
          f"   {delta:+,.0f} ({100 * delta / before:+.3f}%)")


def passes(label, n, base, alt, gain, loss):
    check(base + gain - loss, alt, label)
    print(f"  {label}    {base}/{n} -> {alt}/{n}"
          f"    rescued {gain}, new failures {loss}")


def cuts():
    print("Connectivity on inputs with verified identities")
    b = read("benchmark")
    s = b["strip"]
    passes("Benchmark", b["n"], s["ref"]["passed"], s["alternative"]["passed"],
           s["rescued"], s["new_failures"])
    h = read("reference_replay")
    r = h["strip"]
    passes("Additional", h["charts"], h["reference_pass"], r["passes"],
           r["gained"], r["lost"])
    print("\nComplete cells on overlapping exports")
    t = s["post_trim"]
    check(t["increases"] + t["equal"] + t["declines"], b["n"], "trim counts")
    effect("Benchmark after cleanup", t["quads_base"], t["quads_candidate"])
    f = read("post_union_bench")
    v = f["paired"]["quads_1.25"]
    check(v["higher"] + v["tied"] + v["lower"], f["n"], "post counts")
    check(v["total_strip"] - v["total_reference"], v["delta"], "post change")
    effect("Crossing inputs, flat at 1.25", v["total_reference"], v["total_strip"])
    print(f"  Of {f['n']} paired outputs, {v['higher']} gained,"
          f" {v['tied']} tied and {v['lower']} lost qualifying cells.")


def extension():
    print("\nAdditions to a fixed raster in the fresh paired replay")
    d = read("selection")
    a = d["all"]["all"]
    for key in ("cases", "before", "individual", "conservative", "chosen",
                "further", "further_positive", "independent", "bound"):
        check(a[key], sum(d[group]["all"][key] for group in ("bench", "extra")), key)
    check(a["chosen"] - a["conservative"], a["further"], "margin change")
    check(a["further"], a["bound"], "margin upper bound")
    check(a["independent"], a["cases"], "independent checks")
    effect("Conservative to selected", a["conservative"], a["chosen"])
    print(f"  {a['further_positive']}/{a['cases']} improved."
          f" All additions are {100 * a['chosen'] / a['before']:.4f}%"
          f" of {a['before']:,} starting cells.")
    print(f"  {a['individual'] - a['chosen']:,} individually admissible cells"
          " cannot fit in the maximum count with these positions and locks.")
    frames = read("shared_area")["all"]["all"]
    prior, selected, extra = (frames[k] for k in ("conservative", "selected", "extra"))
    check(prior["cells"] + extra["cells"], selected["cells"], "shared count")
    for metric in ("outside_prior_cm2", "outside_other_new_too_cm2"):
        for u, v, w in zip(prior[metric], extra[metric], selected[metric], strict=True):
            check(u + v, w, metric)
    key = "outside_other_new_too_cm2"
    print(f"  On {selected['charts']} exports with frame metadata, the estimate"
          " beyond other surfaces at 40 um")
    print(f"  changes from {prior[key][2]:.4f} to {selected[key][2]:.4f} cm^2."
          " This does not establish unique material.")


def patches():
    p = read("patch_transfer")
    base = total = after = refused = 0
    for a in p.values():
        check(a["accepted"] + a["declined"], a["windows"], "local windows")
        base += a["density_1"]["passed"]
        total += a["windows"]
        after += a["accepted"]
        refused += a["declined"]
    print("\nLocal patches on separate inputs")
    print(f"  {base:,}/{total:,} coarse -> {after:,}/{total:,} after refinement,"
          f" {refused:,} still refused.")


def fibers():
    print("\nPHercParis4 at 40 um after flattening, Strip minus matched reference")
    print("  Charts     Order     Gained mm      Lost mm       Net mm    Longest mm")
    for group in ("bench", "extra"):
        q = read("cross_traces_" + group)
        v = q["radius_um"]["40"]
        for order in ("early", "late"):
            a, b = order + "_strip", order + "_ref"
            m = v["changes"][a + "_vs_" + b]
            for field, net in (("length_mm", "net_mm"), ("longest_sum_mm", "net_longest_mm")):
                check(v["totals"][a][field] - v["totals"][b][field], m[net], net)
            check(m["gained_mm"] - m["lost_mm"], m["net_mm"], "reassigned steps")
            print(f"  {q['n']:6d}     {order:5s}     {m['gained_mm']:9.3f}"
                  f"    {m['lost_mm']:9.3f}    {m['net_mm']:+9.3f}   {m['net_longest_mm']:+11.3f}")
    print("  Longest is the change in summed longest runs. Keep the two groups separate.")


if __name__ == "__main__":
    print("Offline arithmetic check of published aggregates only.\n")
    cuts()
    extension()
    patches()
    fibers()
    print("\nConsistent arithmetic. No geometry or text was remeasured.")
