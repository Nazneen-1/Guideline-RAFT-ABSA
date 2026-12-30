"""Optional exact replay with project dependencies, no generation."""
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,"src")
from utils.preprocessing import createPrompts,loadDataset
from utils.evaluation import extractAspects,convertLabels,createResults
a,b,space=loadDataset("data","rest-16",0,"acsa",0,True)
args=SimpleNamespace(dataset="rest-16",task="acsa",lang="en",prompt_style="basic")
gold=createPrompts(a,b,args)[2]
pred=next(Path("models/fehle_reproduction_acsa_basic").glob("*/stopped_predictions.txt")).read_text(encoding="utf8").splitlines()
assert len(pred)==len(gold)==587
def labels(lines):
    return convertLabels([extractAspects(x,"acsa",False) for x in lines],"acsa",space)[0]
for trim in (False,True):
    p=labels([s[s.index("["):s.index("]",s.index("["))+1] if trim and "[" in s and "]" in s[s.index("["):] else s for s in pred])
    scores=createResults(p,labels(gold),space,"acsa")[1]
    print(trim,sum(not x for x in p),scores["Micro-AVG"],scores["Macro-AVG"])
from collections import Counter
import ast
g=labels(gold)
direct=[ast.literal_eval(x) if isinstance(x,str) else x for x in b["labels"]]
print(sum(map(len,g)),sum(len(set(x)) for x in g),sum(map(len,direct)))
for i,x in enumerate(g):
    if len(x)!=len(direct[i]):
        print(i,x,direct[i])
        break
print("bad parentheses",sum(s.count("(")!=s.count(")") for s in pred))
