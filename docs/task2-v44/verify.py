"""Recompute the V44 study's primary results offline from the published tables."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = "AVNWXTY"
DIMS = ("幽默", "文化", "口语", "结构", "可信")


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sign_test(wins, losses):
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (2**n))


def verify():
    html = (HERE / "新版幽默对照.html").read_text(encoding="utf-8")
    payload = html.split('<script type="application/json" id="data">', 1)[1]
    report = json.loads(payload.split("</script>", 1)[0])
    ballots = rows("468次盲评分.csv")
    readings = defaultdict(dict)
    groups = defaultdict(dict)
    for row in ballots:
        key, turn = row["稿件号"], int(row["轮次"])
        batch = groups[int(row["批号"]), turn]
        require(turn not in readings[key] and row["位置"] not in batch, "Duplicate vote")
        require(all(1 <= int(row[k]) <= 5 for k in DIMS), "Invalid scale")
        batch[row["位置"]] = key
        readings[key][turn] = row
    require(len(readings) == 234 and len(ballots) == 468, "Wrong sample count")
    for (number, turn), batch in groups.items():
        order = [batch[k] for k in sorted(batch)]
        require(len({key[:2] for key in order}) == len(order), "Same topic in a batch")
        other = groups[number, 3 - turn]
        require(order == [other[k] for k in sorted(other, reverse=True)], "Order mismatch")

    drafts = rows("234篇匿名稿与均分.csv")
    require(len(drafts) == len({v["正文"] for v in drafts}) == 234, "Duplicate text")
    require({v["稿件号"] for v in drafts} == readings.keys(), "Draft IDs")
    grades = {}
    for row in drafts:
        key = row["稿件号"]
        item = report["outputs"][key]
        require(row["正文"] == item["text"], key)
        require(set(readings[key]) == {1, 2}, "Missing second rating")
        for dim, field in zip(DIMS, "hcosr"):
            value = mean(int(r[dim]) for r in readings[key].values())
            require(value == float(row[dim]) == item["score"][field], key + dim)
        grades[key] = float(row["幽默"])

    topics = rows("50题逐步对照.csv")
    require({int(t["题号"]) for t in topics} == set(range(1, 51)) and len(topics) == 50, "Topics")
    votes = {k: [] for k in ARMS}
    for topic in topics:
        j = topic["题号"].zfill(2)
        x = j + topic["首选来源"]
        t = j + "T" if topic["修改路径"] in ("whole", "span") else x
        y = t if topic["复审选择"] == "采用返稿" else x
        for a in ARMS:
            key = {"X": x, "T": t, "Y": y}.get(a, j + a)
            field = next(col for col in topic if col.startswith(a + " "))
            require(grades[key] == float(topic[field]), "Arm mismatch " + j + a)
            require(report["ids"][j]["labels"][a] == key, "Mapping mismatch")
            votes[a].append(grades[key])
    for a, points in votes.items():
        require(mean(points) == report["stats"][a]["h"], a)
        print(f"{a}  mean {mean(points):.2f}  >=4 {sum(v >= 4 for v in points)}/50")
    tests = rows("四项配对检验.csv")
    require(len(tests) == 4, "Expected four planned tests")
    for result in tests:
        tag = result["比较"]
        a, b = tag.split("-")
        delta = [v - w for v, w in zip(votes[a], votes[b])]
        w, t, l = sum(x > 0 for x in delta), delta.count(0), sum(x < 0 for x in delta)
        require([w, t, l] == [int(result[k]) for k in ("胜", "平", "负")], tag)
        require(mean(delta) == float(result["均差"]), tag)
        require(math.isclose(sign_test(w, l), float(result["原始p"])), tag)
    peak = 0
    for i, row in enumerate(sorted(tests, key=lambda r: float(r["原始p"]))):
        peak = min(1, max(peak, (len(tests) - i) * float(row["原始p"])))
        require(math.isclose(peak, float(row["Holm校正p"])), "Holm")
        print(f"{row['比较']}  delta {float(row['均差']):+.2f}  adjusted p {peak:.3f}")
    first = Counter(r["幽默"] for r in ballots if r["位置"] == "A")
    require(first == {"4": 118}, "First-position diagnostic")
    print("OK: 50 topics, 234 texts, 468 ratings. First slot: 118/118 fours.")


if __name__ == "__main__":
    verify()
