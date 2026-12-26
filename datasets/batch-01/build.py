"""Rebuild and audit the first synthetic batch. No network, third-party packages or training."""
import argparse
import hashlib
import json
import random
import re

from compose import ROOT, SOURCE, SPECS, lines, compose, reviewer, second_reader, revisions
from verify import verify, pilot_doc, check, SIZES

SPLITS = tuple(SIZES)
REGISTERS = {"f":"full","c":"casual","s":"terse"}
EMPTY = {"I":"INSUFFICIENT_CONTEXT","N":"NO_DIRECT_REPLY","":None}
REV = ROOT/"review"
DATA = ROOT/"data"


def compact(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"))


def notation(d):
    fixed=",".join(map(str,d["hits"]))
    possibles=",".join(map(str,d["maybe"]))
    return d["none"] or fixed+("?" + possibles if possibles else "")


def audit_votes():
    """Independently submitted labels. A correction invalidates BOTH votes for that window."""
    result={}
    votes={}
    text_seen={}
    for phase in ("first","recheck","final"):
        groups=compose(phase)
        readers={}
        if phase=="first":
            readers={k:reviewer(k) for k in groups}
        elif phase=="recheck":
            readers={k:"re-"+second_reader(k) for k in revisions()}
        else:
            readers={k:"final" for k in revisions("adjudication.tsv")}
        if phase!="first":
            check({k for k in groups if compact(groups[k])!=text_seen[k]}==set(readers),"unexpected change outside review")
        text_seen={k:compact(g) for k,g in groups.items()}
        errors=[]
        count=0
        for who in sorted(set(readers.values())):
            batch={}
            for line in lines(REV/("blind-"+who+".txt")):
                k,x,y=line.split()
                check(k not in batch and readers.get(k)==who,(who,k))
                batch[k]=[x,y]
            check(set(batch)=={k for k in readers if readers[k]==who},"missing reviews "+who)
            for k,marks in batch.items():
                g=groups[k]
                expected=[notation(d) for d in g["drafts"]]
                for i,(x,y) in enumerate(zip(marks,expected),1):
                    count+=1
                    if x!=y:
                        errors.append(dict(group=k,draft=i,author=y,blind=x,pilot=g["pool"]=="pilot"))
                votes[k]=(who,marks)
        result[phase]=dict(checked=count,agreed=count-len(errors),differences=sorted(errors,key=lambda e:e["group"]))
    for k,g in groups.items():
        check(votes[k][1]==[notation(d) for d in g["drafts"]],("unresolved disagreement",k))
    return groups,votes,result


def features(g,d):
    """Diagnostic annotations only. Never used by the model input projection."""
    ctx=g["context"]
    who=d["hits"]+d["maybe"]
    flags=[]
    if not ctx: flags.append("empty_context")
    if len(ctx)>=8: flags.append("long_context")
    if any(i<len(ctx) for i in d["hits"]): flags.append("older_target")
    if len(d["hits"])>1: flags.append("multi_answer")
    if d["maybe"]: flags.append("parallel_requests")
    if d["hits"] and d["maybe"]: flags.append("mixed")
    if d["none"]=="N": flags.append("independent")
    if d["none"]=="I": flags.append("missing_reference")
    if d["style"]=="s": flags.append("short_reply")
    if d["style"]=="c": flags.append("colloquial")
    if len(ctx)==1: flags.append("one_message")
    if len({m["language"] for m in ctx})>=2: flags.append("multilingual")
    if any(m["language"]=="und" for m in ctx): flags.append("unknown_language")
    if any(ctx[i-1]["language"]=="und" for i in who): flags.append("unknown_target_language")
    if any("□" in m["text"] for m in ctx): flags.append("ocr_partial")
    if any(m["revision"]>1 for m in ctx): flags.append("revised")
    if any(m["speaker_name"] and m["speaker_name"] in d["text"] for m in ctx):
        flags.append("name_cue")
    ids=[m["speaker_id"] for m in ctx if m["speaker_id"]]
    if len(ids)>len(set(ids)): flags.append("same_speaker")
    if len({m["channel"] for m in ctx if m["channel"]})>1: flags.append("cross_channel")
    if any(m["speaker_name"] and m["speaker_id"] is None for m in ctx): flags.append("same_name")
    if re.search(r"\d",d["text"]): flags.append("digits")
    if not flags: flags.append("direct_answer")
    difficulty=("hard" if d["maybe"] or d["none"]=="I" or len(ctx)>=16 else
                "medium" if len(who)>1 or len(ctx)>3 or d["style"]=="s" else "easy")
    return flags,difficulty


def records(groups,votes):
    reasons={}
    for author in SPECS:
        vals=lines(SOURCE/("reason-"+author+".txt"))
        check(len(vals)==125,author)
        for i,s in enumerate(vals,1):
            k,a,b=s.split("|")
            check(k==author[0]+str(i).zfill(3) and min(len(a),len(b))>=6,("reason",k))
            reasons[k]=[a,b]
    order=list(groups)
    random.Random(7117).shuffle(order)
    rows={s:[] for s in SPLITS}
    for n,k in enumerate(order,1):
        g=groups[k]
        pilot=g["pool"]=="pilot"
        split="train" if pilot else g["pool"]
        for i,d in enumerate(g["drafts"]):
            flags,diff=features(g,d)
            answer=dict(target_message_ids=["m"+str(j) for j in d["hits"]],
                        candidate_groups=[dict(draft_evidence=d["span"],message_ids=["m"+str(j) for j in d["maybe"]])] if d["maybe"] else [],
                        no_target_reason=EMPTY[d["none"]])
            ann=dict(register=REGISTERS[d["style"]],difficulty=diff,phenomena=flags,
                     reason=reasons[k][i],review_status="approved",review_method="ai_blind",
                     human_reviewed=False,blind_round=votes[k][0])
            rows[split].append(dict(schema_version="2.0-batch.1",sample_id="mix01-"+k+"-"+str(i+1),
                               conversation_id=f"mix01-c{n:03}",group_id="mix01-"+k,source="simulator",
                               scenario=g["scenario"],split=split,pilot=pilot,
                               context=g["context"],draft={"text":d["text"],"language":"zh-CN"},
                               label=answer,annotation=ann))
    for split in SPLITS: random.Random("mix01"+split).shuffle(rows[split])
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true",help="Refresh generated deliverables (default: only check)")
    args=parser.parse_args()
    groups,votes,review=audit_votes()
    out=records(groups,votes)
    files={DATA/(s+".jsonl"):"".join(compact(r)+"\n" for r in out[s]) for s in SPLITS}
    parsed={p.stem:[json.loads(s) for s in txt.splitlines()] for p,txt in files.items()}
    report=verify(parsed)
    report["blind_comparisons"]=review
    report["sha256"]={p.name:hashlib.sha256(txt.encode()).hexdigest() for p,txt in files.items()}
    files[ROOT/"quality.json"]=json.dumps(report,ensure_ascii=False,indent=2)+"\n"
    files[ROOT/"pilot.md"]=pilot_doc(parsed["train"])
    if args.write:
        DATA.mkdir(exist_ok=True)
        for path,txt in files.items():
            path.write_bytes(txt.encode())
    for path,txt in files.items():
        check(path.read_bytes()==txt.encode(),f"{path} differs from source")
    print("OK: regenerated and verified",report["samples"],"samples,",report["groups"],"groups")
    print("Blind comparisons",[(k,v["agreed"],v["checked"]) for k,v in review.items()])
    print("Final splits:",SIZES,"; pilot is part of train")
    print("Message labels:",report["message_labels"])


if __name__=="__main__":
    main()
