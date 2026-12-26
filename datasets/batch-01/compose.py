"""Compose fixed preview windows from the manually written sources. Python 3.10+."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
SPECS = {
    # 15 packs for the first scene, 10 for the second. Each pack holds five pairs.
    "party":  (("组队集合","party"),("房间联机","lobby"), (4,9,15,19), (6,12,18,22)),
    "life":   (("装备交易","trade"),("采集制作","party"), (6,12,20,25), (5,9,14,18,22)),
    "action": (("副本配合","party"),("竞技协作","team"), (7,10,14,18,23), (4,11,20,24)),
    "social": (("公会闲聊","guild"),("探索解谜","party"), (5,11,19,22), (6,9,14,21)),
}
PILOT = (1,2,3,16,17)
LANGS = {"j":"ja","k":"ko","z":"zh-CN","e":"en","u":"und"}
NAMES = """Ash Lux Doro Koala Pine Plum Milo 棉花 糯团 星砂 鱼仔 琥珀 团子 ニコ みどり 夜風 蒼 きのこ カナ ゆき はる ユキト はち 몽이 코코 별비 라라 여름 Hibi Teo Kiwi Lulu Mint 77 Rio Fenn Leaf Jax 蕉糖 薯片 白粥 点点 凉茶 枫糖 Nico Max Pia Ruru Uma Yan Nox Rem Tori Hana Haze Lia Ally June 霜月 咖喱 Otto Mei Noa Tess Wu Fio Una Kai ひな モカ 黒猫 雪音 Yoko Rin Fox Riko Cid Red Bee Mio Pico Dove Lyn Tag 小梨 斑鸠 Sol Rock Echo Zoe Lin Pax Vivi Roy Ora 泡泡 微雨 叶子 柚子 雨晴 ゆず タロ ハル 나비 달빛 토리 별빛 ぴよ 柊 陸 쿠키 栗子 狸猫 果冻 仓鼠 抹茶 羊毛 眠眠 夏目 Sam Tim Lia Cloud Joy Arc Lola Rui Liv Zan Ian Kim Mori Kai Rika 兰舟 羽毛 汽水""".split()


def lines(path):
    return [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines()
            if s.strip() and not s.lstrip().startswith("#")]


def draft(x):
    m = re.fullmatch(r"([scf])@([NI]|[1-9]+|[1-9]*\?[1-9]+):(.+)",x)
    assert m, x
    style,key,raw = m.groups()
    text = raw.replace("[","").replace("]","")
    first,mark,second = key.partition("?")
    evidence = re.findall(r"\[([^\[\]]+)\]",raw)
    if mark:
        assert len(second)>=2 and (len(evidence)==1 or not first),x
    assert (not evidence or mark) and raw.count("[")==raw.count("]")==len(evidence),x
    return dict(style=style, text=text, hits=[] if key in ("N","I") else list(map(int,first)),
                maybe=list(map(int,second)), span=(evidence or [text])[0] if mark else "",
                none=key if key in ("N","I") else "")


def revisions(filename="edits.tsv"):
    changes=defaultdict(list)
    for line in lines(SOURCE/filename)[1:]:
        k,before,after,why=line.split("\t")
        changes[k].append((before,after,why))
    return changes


def base_windows(phase):
    groups = {}
    if phase not in ("first","recheck","final"):
        raise ValueError(phase)
    edits = revisions() if phase != "first" else {}
    if phase == "final":
        for key,values in revisions("adjudication.tsv").items():
            edits[key].extend(values)
    for author,(first,last,dev,test) in SPECS.items():
        inputs = lines(SOURCE/(author+".txt"))
        assert len(inputs)==125
        for i,line in enumerate(inputs,1):
            pack = (i-1)//5+1
            pool = ("pilot" if pack in PILOT else "validation" if pack in dev else
                    "test" if pack in test else "train")
            scene,channel = first if i<=75 else last
            gid = author[0]+str(i).zfill(3)
            for before,after,why in edits.get(gid,[]):
                assert line.count(before)==1, (gid,before,line)
                line=line.replace(before,after)
            h,x,y = line.split("|")
            # Explicit empty-window contrast with two independent drafts.
            history = [] if h=="-" else h.split(";")
            groups[gid]=dict(gid=gid, pool=pool, scenario=scene, channel=channel,
                             raw=history, drafts=[draft(x),draft(y)])
    assert Counter(g["pool"] for g in groups.values())==dict(pilot=100,train=230,validation=85,test=85)
    return groups


def add_background(groups):
    # Each incidental exchange is used at most once. No shared prefabricated history.
    blocks=[line.split(";") for writer in SPECS for line in lines(SOURCE/("bg-"+writer+".txt"))]
    assert len(blocks)==250
    rng=random.Random(8794)
    rng.shuffle(blocks)
    for pool,size in (("pilot",50),("train",115),("validation",42),("test",43)):
        keys=[k for k,g in groups.items() if g["pool"]==pool and len(g["raw"])>1]
        rng.shuffle(keys)
        weights = [7,5,4,4,3,3,2,2,2,2,2]+[1]*14
        n,extra=divmod(size,50)
        more = [4,3,2]+[1]*(extra-9) if 9<=extra<=25 else ([6,4,3,3,2,2,2,2]+[1]*(extra-24) if extra else [])
        schedule=weights*n+more
        assert sum(schedule)==size
        for k,count in zip(keys,schedule):
            g=groups[k]
            insertion=defaultdict(list)
            nbase=len(g["raw"])
            for _ in range(count):
                offset=rng.choice([0,0,0,0,0,nbase,rng.randint(1,nbase-1),rng.randint(1,nbase-1)])
                insertion[offset].extend(blocks.pop())
            g["noise"]=insertion
    assert not blocks
    short = lines(SOURCE/"aside.txt")
    keys = [k for k,g in groups.items() if "noise" not in g and len(g["raw"])>1]
    rng.shuffle(keys)
    for k, fragment in zip(keys,short):
        g=groups[k]
        g["noise"]={rng.randint(0,len(g["raw"])):fragment.split(";")}


def parse_msg(m):
    match=re.fullmatch(r"([jekzu])(?:\[([^/\]]+)(?:/([^\]]+))?\])?(.+)",m)
    assert match,m
    return match.groups()


def compose(phase="final"):
    groups=base_windows(phase)
    add_background(groups)
    for key,g in groups.items():
        rng=random.Random("mix-09-"+key)
        raws=g["raw"]
        reserved={parse_msg(s)[1] for s in raws}
        names=sorted(set(NAMES)-reserved)
        rng.shuffle(names)
        assembled=[]
        extra=g.get("noise",{})
        total=sum(map(len,extra.values()))+len(raws)
        for j in range(len(raws)+1):
            seq=extra.get(j,[])
            bg_channel=rng.choice([g["channel"],"guild","world","world"])
            for val in seq[min(len(seq),max(0,total-32)):]:
                assembled.append((None,val,bg_channel))
            total-=min(len(seq),max(0,total-32))
            if j<len(raws):
                assembled.append((j+1,raws[j],g["channel"]))
        assert len(assembled)<=32
        msgs=[]
        index={}
        speakers={}
        regulars=defaultdict(list)
        for i,(origin,token,default_channel) in enumerate(assembled,1):
            if origin:
                index[origin]=i
            lang,nick,ch,text=parse_msg(token)
            name=nick or names.pop()
            channel=ch or default_channel
            pool=regulars[lang,channel]
            if not nick and len(pool)>=2 and rng.random()<.72:
                picks=[p for p in pool if p!=msgs[-1]["speaker_name"]]
                if picks: name=rng.choice(picks)
            if not nick and name not in pool:
                pool.append(name)
            if not nick and rng.random()<0.05:
                name=None
            if not ch and rng.random()<0.055:
                channel=None
            sid=speakers.setdefault(name,"u"+str(len(speakers)+1)) if name and not ch else None
            msgs.append(dict(message_id="m"+str(i),speaker_id=sid,speaker_name=name,language=LANGS[lang],
                             channel=channel,seconds_ago=None,text=text,revision=2 if rng.random()<0.038 else 1))
        t=rng.randint(1,9)
        for m in reversed(msgs):
            if rng.random()>.06: m["seconds_ago"]=t
            t+=rng.choice([0,1,2,3,4,6,7,10,17])
        for d in g["drafts"]:
            for part in ("hits","maybe"):
                d[part]=sorted(index[j] for j in d[part])
            assert len(set(d["hits"]+d["maybe"]))==len(d["hits"]+d["maybe"]),key
        g["context"]=msgs
    return groups


def reviewer(gid):
    i=int(gid[1:])
    return {"p":"C","l":"A" if i<=42 else "B","a":"A","s":"B" if i<=83 else "C"}[gid[0]]


def second_reader(k):
    if k.startswith("l"):
        return "B" if reviewer(k)=="A" else "A"
    return {"p":"B","a":"C","s":"A"}[k[0]]


def blind(groups,name):
    if name=="final":
        lst=[groups[k] for k in revisions("adjudication.tsv")]
    elif name.startswith("re-"):
        lst=[groups[k] for k in revisions() if second_reader(k)==name[-1]]
    else:
        lst=[g for g in groups.values() if reviewer(g["gid"])==name]
    rng=random.Random("independent-"+name)
    rng.shuffle(lst)
    lst.sort(key=lambda e:e["pool"]!="pilot")
    for i,g in enumerate(lst,1):
        ctx=" ".join("{}[{}{}]{}".format(k,m["speaker_name"] or "-",("/"+m["channel"]) if m["channel"] else "",m["text"])
                     for k,m in enumerate(g["context"],1))
        d1,d2=g["drafts"]
        print(g["gid"],ctx or "(空)","|",d1["text"],"|",d2["text"])


if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in ("A","B","C","re-A","re-B","re-C","final"):
        sys.exit("Usage: python compose.py A|B|C|re-A|re-B|re-C|final")
    name=sys.argv[1]
    phase="final" if name=="final" else "recheck" if name.startswith("re-") else "first"
    blind(compose(phase),name)
