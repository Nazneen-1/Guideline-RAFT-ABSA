"""Run from repository root with Python 3.10+. No GPU or third-party dependencies."""
import csv, json, re, itertools
from pathlib import Path
from collections import Counter
from statistics import mean

import sys
reference = "--reference" in sys.argv
root = Path("results" if reference else "outputs") / "aspect_contrastive_raft"
evals = root / ("evaluations" if reference else "evals")
benchmarks = root / "retriever_benchmarks" if reference else root

def read(path):
    return json.loads(path.read_bytes())

def rows(path):
    with open(path,encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))
def signed_p(d):
    # Exact two-sided signed-rank test, with average ranks for ties.
    d = [round(x, 5) for x in d if round(x,5)]
    ranks = [mean(i for i,v in enumerate(sorted(map(abs,d)),1) if v==abs(x)) for x in d]
    def score(signs):
        return abs(sum(r*s for r,s in zip(ranks,signs)))
    obs = score([1 if x>0 else -1 for x in d])
    return mean(score(s)>=obs for s in itertools.product([-1,1],repeat=len(d)))

for ds in ["rest-16","GERestaurant"]:
    for size in [0,500,50]:
        pairs=[]
        cats={}
        for i in range(1,6):
            base=f"{ds}_acsa_split{i}_lr{size}_"
            suffix=f"_{size}" if size else ""
            paths=[evals/(base+t+suffix+"_summary.json") for t in ("no_rag","raft_k3_toperr0")]
            if not all(p.exists() for p in paths):
                if any(p.exists() for p in paths):
                    print("Incomplete", base)
                continue
            a,b=map(read,paths)
            assert a["eval_samples"]==b["eval_samples"]
            pairs.append((a,b))
            metrics=[]
            for p in paths:
                with p.with_name(p.name.replace("_summary.json", "_metrics.csv")).open(encoding="utf8") as f:
                    metrics.append({r[0]:float(r[3]) for r in list(csv.reader(f))[1:]})
            for key,val in metrics[0].items():
                cats.setdefault(key,[]).append(100*(metrics[1][key]-val))
        if reference and len(pairs) != 5:
            raise ValueError(f"Incomplete reference: {ds} {size}")
        if not pairs:
            continue
        print(ds,size,"pairs",len(pairs))
        for metric in ["micro_f1","macro_f1","total_seconds"]:
            factor=1 if metric=="total_seconds" else 100
            x,y=zip(*[(factor*a[metric],factor*b[metric]) for a,b in pairs])
            d=[b-a for a,b in zip(x,y)]
            print(metric,*(round(t,4) for t in [mean(x),mean(y),mean(d)]), "wins",sum(t>0 for t in d),"p",signed_p(d))
        if ds=="rest-16" and size==50:
            print({k:round(mean(v),3) for k,v in cats.items()})
        for k in ("tfidf_baseline","zeroshot_dense","aspect_contrastive_ft"):
            pattern = f"retriever_benchmark_{ds}_split?_lr{size}.json"
            files = list(benchmarks.glob(pattern))
            if files:
                print(k,len(files),round(100*mean(read(f)[k]["Recall@3"] for f in files),3))

if reference:
    sys.exit(0)
gold=rows("data/rest-16/test.tsv")
pred=next(Path("models/fehle_reproduction_acsa_basic").glob("*/stopped_predictions.txt")).read_text(encoding="utf8").splitlines()
assert len(pred)==len(gold)==587
def parse(s):
    return Counter(re.findall(r"\(([A-Z_]+#[A-Z_]+),\s*(POSITIVE|NEGATIVE|NEUTRAL)\)",s))
for trim in (False,True):
    tp=ng=np=0
    for row,s in zip(gold,pred):
        g=parse(row["labels"])
        p=parse(s.split("]")[0] if trim else s)
        tp+=(p&g).total()
        ng+=g.total()
        np+=p.total()
    print("Literal tuple audit, first bracket only",trim,tp,np,ng,round(200*tp/(np+ng),3))
