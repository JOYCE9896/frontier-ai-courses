"""用 Python 3 复算静态快照。默认不联网。--local 可选本地 Ollama。"""
from pathlib import Path
import argparse
import collections
import csv
import json
import random
import urllib.request

ROOT = Path(__file__).resolve().parent

def read(name):
    return (ROOT / name).read_text(encoding="utf-8-sig")

def records(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def snapshot():
    source = records("catalog.csv")
    samples = records("sample.csv")
    assert len(source) == len(set(r["视频ID"] for r in source)) == 332
    rng = random.Random(2939)
    chosen = [source[i + rng.randrange(4)] for i in range(0, len(source), 4)]
    assert chosen == [r for r in source if int(r["入选1是0否"])]
    assert [r["视频ID"] for r in chosen] == [r["视频ID"] for r in samples]
    assert len(samples) == 83
    for i, row in enumerate(samples, 1):
        assert (i % 5 == 0) == (row["用途"] == "留出")
    print("332 → 83（归纳 67，留出 16）")
    print("第 14 组", chosen[13]["快照序位"], chosen[13]["公开链接"])
    print("拍法初标", dict(collections.Counter(r["初标拍法"] for r in samples)))
    test = [r for r in samples if r["用途"] == "留出"]
    p1 = json.loads(read("pred.json"))
    p2 = json.loads(read("second.json"))
    for row in test:
        assert row["模型首轮"] == p1[row["编号"]]
        assert row["模型复测"] == p2[row["编号"]]["label"]
    for k in ("模型首轮", "模型复测"):
        miss = [r["编号"] for r in test if r[k] != r["初标代码"]]
        print(k, "与初标一致", 16-len(miss), "/ 16，分歧", ", ".join(miss))
    assert sum(int(x["图3计数"]) for x in records("xu.csv")) == 83
    assert len(records("audit.csv")) == 19
    return test

def select(sku, version):
    cards = json.loads(read("knowledge.json"))
    if not any(c["sku"] == sku and c["kind"] == "产品说明" for c in cards):
        raise ValueError("缺少本产品说明，停止。")
    excluded = {1: "R2", 2: "V12"}[version]
    return [c for c in cards if c["sku"] in (sku, "*") and c["id"] != excluded]

def assemble(sku="PAD-JAR", version=2):
    # 模拟研究过程。实际在企业上线时还需校验授权、签核、启停和版本日期。
    selected = select(sku, version)
    original = read("brief.txt" if version == 1 else "brief2.txt")
    lines = [" ".join(c[k] for k in ("id", "kind", "evidence", "action", "exclude"))
             for c in selected]
    prompt = original.splitlines()[0] + "\n" + "\n".join(lines)
    print("第", version, "次选卡", [c["id"] for c in selected])
    assert prompt == original, "卡片或模板与实验记录不一致"
    return prompt

def ask(text, props, cap):
    body = dict(model="qwen3:8b", think=False, stream=False,
                options=dict(num_ctx=6500, num_predict=cap, temperature=0, seed=2939),
                format=dict(type="object", properties=props, required=list(props),
                            additionalProperties=False),
                messages=[dict(role="user", content=text)])
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=300) as res:
        return json.loads(json.load(res)["message"]["content"])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", choices=["scripts","labels"])
    opts = parser.parse_args()
    test = snapshot()
    briefs = [assemble(version=n) for n in (1, 2)]
    try:
        select("EYE", 2)
    except ValueError:
        print("负例通过，眼贴无产品说明。")
    else:
        raise AssertionError("跨产品判断异常")
    if opts.local == "scripts":
        for p in briefs:
            out = ask(p, {k:dict(type="string") for k in ("hook","shot1","shot2","stop")}, 540 if p==briefs[0] else 420)
            print(json.dumps(out, ensure_ascii=False))
    elif opts.local == "labels":
        label = dict(type="string",enum=list("ABCDEFGU"))
        print(ask(read("prompt.txt"), {r["编号"]:label for r in test}, 900))
        for n, p in json.loads(read("prompts2.json")).items():
            print(n, ask(p, dict(reason=dict(type="string",description="15字内，只写主要可见动作"),label=label), 160))

if __name__ == "__main__":
    main()
