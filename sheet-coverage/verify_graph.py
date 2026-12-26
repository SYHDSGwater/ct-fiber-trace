"""Independent arithmetic check on the saved pair. No model or tensor library."""
from pathlib import Path
import argparse, json
import numpy as np


def verify(folder,result):
    with np.load(folder/"s1.npz",allow_pickle=False) as s1, np.load(folder/"s2.npz",allow_pickle=False) as s2:
        same = s1["eligible"] & s2["eligible"]
        covered = same & s1["support"] & s2["support"]
        h = s1["heights"].astype(float)
        key = s1["tag"]
        np.testing.assert_array_equal(s1["tag"],s2["tag"])
        np.testing.assert_array_equal(s1["area"],s2["area"])
        np.testing.assert_array_equal(s1["heights"],s2["heights"])
        np.testing.assert_array_equal(s1["area"],np.full(len(key),400.))
        assert len(key)==418437 and result["roi_area"]==400.*len(key)
        assert result["coverage"]==same.mean()
        assert result["inside_fraction_all"]==covered.mean()
        runs=[s1["distance"],s2["distance"]]
    for name,sel in [("matched",same),("inside",covered)]:
        x=result[name]
        assert x["centers"]==sel.sum() and x["area"]==400.*sel.sum()
        assert x["patches"]==len(set(key[sel]))
        by_patch = {}
        for i in np.flatnonzero(sel):
            by_patch.setdefault(int(key[i]),[]).append(i)
        order = sorted(by_patch,key=lambda i:(h[by_patch[i]].mean(),i))
        groups = np.array_split(order,10)
        rng=np.random.default_rng(261227)
        counts=rng.integers(low=0,high=10,size=(4000,10))
        for diag,t in enumerate(("center","facet")):
            before,after=[[arr[j,diag,sel]for arr in runs]for j in (0,1)]
            for caption,func in [("mean24",lambda q: q.clip(max=24.)), ("within2",lambda q:q<=2),("within6",lambda q:q<=6)]:
                a=np.asarray([func(q)for q in before],float)
                b=np.asarray([func(q)for q in after],float)
                r=x["metrics"][t+"_"+caption]
                np.testing.assert_allclose([a.mean(),b.mean(),(b-a).mean()],[r["initial"],r["band"],r["delta"]],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose((b-a).mean(1),r["by_seed_delta"],atol=1.e-10,rtol=0.)
                full=np.zeros(len(key))
                full[sel]=.5*((b[0]-a[0])+(b[1]-a[1]))
                eq=np.mean([np.mean(full[by_patch[i]])for i in order])
                np.testing.assert_allclose(eq,r["equal_patch_delta"],atol=1.e-10,rtol=0.)
                if caption=="mean24":
                    vals=[np.concatenate([full[by_patch[int(i)]]for i in block])for block in groups]
                    hist=np.array([np.bincount(c,minlength=10)for c in counts])
                    means=(hist @ [arr.sum()for arr in vals]) / (hist @ [len(arr)for arr in vals])
                    np.testing.assert_allclose(np.percentile(means,[2.5,97.5]),r["paired_ci95"],atol=1.e-10,rtol=0.)
                    assert sum(float(v.mean()) < -1.e-6 for v in vals)==r["block_changes"]["improved"]
            for field,pre,post in [("adverse",before,after),("reverse",after,before)]:
                r=x["metrics"][t+"_transitions"][field]
                n=[int(np.count_nonzero((y>12)&(y0<=6)))for y0,y in zip(pre,post)]
                assert n==r["counts"]
                np.testing.assert_allclose(r["fraction"],sum(n)/(2*int(sel.sum())),rtol=0.,atol=1.e-12)
    print("Verified both windows, both seeds, 12 metrics, 4 intervals and 8 transition counts per seed.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("result",type=Path)
    a=p.parse_args()
    verify(a.folder,json.loads(a.result.read_text("utf8")))
