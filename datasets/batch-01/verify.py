"""Content, leakage and training projection checks. Run with python build.py."""
from collections import Counter, defaultdict
import unicodedata

from dataset import project, CLASSES, INPUT_FIELDS

QUOTAS={"single":4,"ambiguous":2,"multiple":1,"mixed":1,"no_direct_reply":1,"insufficient_context":1}
TYPES={"single":"回复一条","ambiguous":"有歧义","multiple":"回复多条","mixed":"确定与可能并存",
       "no_direct_reply":"无回复对象","insufficient_context":"上下文不足"}
FORM={"full":"完整句","casual":"日常口语","terse":"极简短答"}
SIZES={"train":660,"validation":170,"test":170}
SCENES={"组队集合":150,"房间联机":100,"装备交易":150,"采集制作":100,
        "副本配合":150,"竞技协作":100,"公会闲聊":150,"探索解谜":100}


def check(ok,error):
    if not ok: raise ValueError(error)


def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFKC",s).lower() if c.isalnum())


def classify(label):
    if label["no_target_reason"]:
        return label["no_target_reason"].lower()
    if label["candidate_groups"]:
        return "mixed" if label["target_message_ids"] else "ambiguous"
    return "multiple" if len(label["target_message_ids"])>1 else "single"


def check_row(row):
    k=row["sample_id"]
    ctx=row["context"]
    d=row["draft"]["text"]
    a=row["annotation"]
    l=row["label"]
    check(0<=len(ctx)<=32 and sum(len(m["text"].encode("utf-16-le"))//2 for m in ctx)<=12000,k)
    check(d.strip() and not any(c in d for c in "[]|") and row["draft"]["language"]=="zh-CN",k)
    check(row["source"]=="simulator" and a["review_status"]=="approved" and
          a["review_method"]=="ai_blind" and not a["human_reviewed"] and a["reason"].strip(),k)
    ids=[m["message_id"] for m in ctx]
    check(ids==["m"+str(j+1) for j in range(len(ctx))],k)
    for m in ctx:
        check(m["text"].strip() and m["revision"]>0 and m["language"] in ("ja","en","ko","zh-CN","und"),k)
    times=[m["seconds_ago"] for m in ctx if m["seconds_ago"] is not None]
    check(times==sorted(times,reverse=True) and all(t>=0 for t in times),k)
    check(set(l)=={"target_message_ids","candidate_groups","no_target_reason"},k)
    hits=l["target_message_ids"]
    guesses=l["candidate_groups"]
    check([i for i in ids if i in hits]==hits,k)
    for g in guesses:
        members=g["message_ids"]
        check(len(members)>=2 and members==[i for i in ids if i in members],k)
        check(g["draft_evidence"].strip() and g["draft_evidence"] in d,k)
    if hits or guesses:
        check(l["no_target_reason"] is None,k)
    else:
        check(l["no_target_reason"] in {"NO_DIRECT_REPLY","INSUFFICIENT_CONTEXT"},k)
    x,y=project(row)
    check(set(x)=={"context","draft"} and x["draft"]==d and len(ctx)==len(y)==len(x["context"]),k)
    check(all(set(m)==set(INPUT_FIELDS) for m in x["context"]),k)
    check([idx for idx,z in zip(ids,y) if z==2]==hits,k)
    check(set(i for i,z in zip(ids,y) if z==1)=={i for g in guesses for i in g["message_ids"]}-set(hits),k)
    # A deliberately perturbed copy must not affect either model input or supervision.
    perturbed=dict(row,annotation={},scenario="",pilot=False,split="",group_id="",sample_id="",
                   label=dict(l,no_target_reason="ignored"),context=[dict(m,speaker_id="ignored",seconds_ago=0) for m in ctx])
    check((x,y)==project(perturbed),k)


def length_bin(n):
    return "empty" if n==0 else "1-3" if n<=3 else "4-7" if n<=7 else "8-15" if n<=15 else "16-32"


def stats(rows):
    data=[project(r)[1] for r in rows]
    kinds=Counter(classify(r["label"]) for r in rows)
    forms=Counter(r["annotation"]["register"] for r in rows)
    size=len(rows)
    check(kinds=={k:v*size//10 for k,v in QUOTAS.items()},kinds)
    check(forms=={k:v*size//10 for k,v in zip(FORM,(2,5,3))},forms)
    single=[y for y in data if y.count(2)==1 and 1 not in y]
    c=Counter(m["language"] for r in rows for m in r["context"])
    labels=Counter(CLASSES[z] for y in data for z in y)
    return dict(samples=size,groups=len({r["group_id"] for r in rows}),
                nonempty=sum(bool(y) for y in data),message_labels=labels,
                main_cases=kinds,registers=forms,scenarios=Counter(r["scenario"] for r in rows),
                history_lengths=Counter(length_bin(len(y)) for y in data),
                languages_per_message_position=c,
                single_targets={"last":sum(y[-1]==2 for y in single),"earlier":sum(y[-1]!=2 for y in single)},
                max_history=max(map(len,data)))


def verify(splits):
    check({s:len(rows) for s,rows in splits.items()}==SIZES,"wrong split sizes")
    rows=[r for vals in splits.values() for r in vals]
    report=stats(rows)
    check(report["scenarios"]==SCENES and report["groups"]==500,"unexpected group/scene counts")
    check(len(set(r["sample_id"] for r in rows))==1000,"repeat ID")
    check(len(set(normalize(r["draft"]["text"]) for r in rows))==1000,"reused normalized draft")
    report["splits"]={s:stats(vals) for s,vals in splits.items()}
    pilot=[r for r in rows if r["pilot"]]
    report["pilot_subset"]=stats(pilot)
    check(len(pilot)==200 and report["pilot_subset"]["groups"]==100 and
          all(r["split"]=="train" for r in pilot),"pilot membership")
    groups=defaultdict(list)
    for file,rs in splits.items():
        for r in rs:
            check(file==r["split"],r["sample_id"])
            check_row(r)
            groups[r["group_id"]].append(r)
    check(len({r["conversation_id"] for r in rows})==len(groups),"shared conversation")
    hist={}
    bodies={}
    for gid,pair in groups.items():
        check(len(pair)==2,gid)
        a,b=pair
        for field in ("split","conversation_id","scenario","context","pilot"):
            check(a[field]==b[field],(gid,field))
        texts=tuple(normalize(m["text"]) for m in a["context"])
        check(texts not in hist,("duplicate history",gid))
        hist[texts]=gid
        for txt in texts:
            if txt:
                check(bodies.setdefault(txt,gid)==gid,("reused message",gid,txt))
    # Punctuation/case-insensitive character bigram Dice over all 124,750 pairs.
    bigrams=[]
    highest=0
    for window in hist:
        s="".join(window)
        s2={s[i:i+2] for i in range(len(s)-1)}
        for other in bigrams:
            score=2*len(s2 & other)/max(1,len(s2)+len(other))
            highest=max(score,highest)
        bigrams.append(s2)
    check(highest<0.8,"near duplicate contexts")
    report["dedup"]=dict(normalized_unique_drafts=len(rows),unique_histories=len(hist),
                         max_history_bigram_dice=round(highest,4),cross_group_reused_nonempty_messages=0,
                         cross_split_groups=0)
    report["cases_by_register"]={k:Counter(classify(r["label"]) for r in rows if r["annotation"]["register"]==k)
                                 for k in FORM}
    report["sample_flags"]=Counter(flag for r in rows for flag in r["annotation"]["phenomena"])
    report["mean_draft_characters"]={k:round(sum(len(r["draft"]["text"]) for r in rows if
                                r["annotation"]["register"]==k)/n,2) for k,n in report["registers"].items()}
    report["confirmed_languages"]=Counter(m["language"] for r in rows for m in r["context"]
                                  if m["message_id"] in r["label"]["target_message_ids"])
    report["possible_languages"]=Counter(m["language"] for r in rows for m,z in zip(r["context"],project(r)[1]) if z==1)
    return report


def pilot_doc(train):
    groups=defaultdict(list)
    for r in train:
        if r["pilot"]: groups[r["group_id"]].append(r)
    markdown=["# Mix · 首批 200 条试标阅读版","",
              "[批次说明](README.md) · [训练集原文](data/train.jsonl) · [质量统计](quality.json)","",
              "100 段模拟公屏，每段对应两次独立预览。两条草稿互不接续。公屏的每条消息都有一个训练答案，以下只列确定和可能目标，其余均为未直接回复。整句判断与语体只用于复核。空窗口保留样本，跳过训练。","",
              "下表各组均属于训练集，已做 AI 交叉复核，尚未由人工验收。列表中的编号只在本段公屏内有效。",""]
    def esc(text): return text.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('|','&#124;')
    for scene in SCENES:
        markdown.extend(["## "+scene,""])
        for gid,pair in sorted(groups.items()):
            if pair[0]["scenario"]!=scene: continue
            ctx=pair[0]["context"]
            markdown.extend(["### "+gid+" · "+str(len(ctx))+" 条历史消息",""])
            if not ctx: markdown.append("*当前公屏为空。*")
            for m in ctx:
                who=m["speaker_name"] or "显示名未知"
                ch=m["channel"] or "频道未知"
                markdown.append("- **{}**　{} · {} · {}　{}".format(m["message_id"],who,ch,m["language"],esc(m["text"])))
            markdown.extend(["","| 草稿 | 语体 | 确定 | 可能及原文依据 | 整句判断 | 标注依据 |",
                            "|---|---|---|---|---|---|"])
            for r in sorted(pair,key=lambda row:row["sample_id"]):
                l=r["label"]
                pos="；".join("“"+g["draft_evidence"]+"” → "+"、".join(g["message_ids"]) for g in l["candidate_groups"])
                cells=[r["sample_id"][-1]+". "+r["draft"]["text"],FORM[r["annotation"]["register"]],
                       "、".join(l["target_message_ids"]) or "—",pos or "—",TYPES[classify(l)],r["annotation"]["reason"]]
                markdown.append("| "+" | ".join(map(esc,cells))+" |")
            markdown.append("")
    return "\n".join(markdown).rstrip()+"\n"
