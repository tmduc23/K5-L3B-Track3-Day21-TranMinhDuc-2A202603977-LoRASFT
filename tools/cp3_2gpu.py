# CP3 trên 2 GPU: cùng evaluate.run, cùng tham số với steps/3_compare.py; base ở GPU0, adapted ở GPU1.
import argparse, json, sys
sys.path.insert(0, "steps"); sys.path.insert(0, ".")
from _common import ROOT, banner
from labkit import data, evaluate
from labkit.generate import HFBackend
ap = argparse.ArgumentParser()
ap.add_argument("part", choices=["base", "adapted", "merge"])
ap.add_argument("--adapter", default="adapters/n21-lora")
ap.add_argument("--k", type=int, default=3); ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--batch", type=int, default=4); ap.add_argument("--label", default="live")
a = ap.parse_args()
trained, other = "tool", "sql"
dev = [t for t in data.load_tasks() if t["split"] == "dev"]
pick = lambda c: [t for t in dev if t["contract"] == c]
if a.part == "base":
    be = HFBackend()
    for c, mode in ((trained, "zero"), (trained, "few"), (other, "few")):
        banner(f"base · {c} · {mode}")
        r = evaluate.run(be, pick(c), c, mode=mode, k=a.k, temperature=a.temperature, batch_size=a.batch, label="live")
        r["name"] = f"base-{c}-{mode}"; evaluate.save(r, r["name"])
elif a.part == "adapted":
    be = HFBackend(adapter=str(ROOT / a.adapter))
    for c, mode in ((trained, "zero"), (other, "few")):
        banner(f"adapted · {c} · {mode}")
        r = evaluate.run(be, pick(c), c, mode=mode, k=a.k, temperature=a.temperature, batch_size=a.batch, label=a.label)
        r["name"] = f"adapted-{c}-{mode}"; r["adapter"] = a.adapter
        r["adapter_origin"] = "instructor" if a.label == "recorded" else "student"; r["evaluation"] = "live"
        evaluate.save(r, r["name"])
else:
    names = ["base-tool-zero", "base-tool-few", "base-sql-few", "adapted-tool-zero", "adapted-sql-few"]
    results = [json.loads((ROOT / "results" / f"{n}.json").read_text(encoding="utf-8")) for n in names]
    best = max((r for r in results if r["name"].startswith("base") and r["contract"] == trained), key=lambda r: r["pass_k"])
    ad = next(r for r in results if r["name"] == f"adapted-{trained}-zero")
    reg_b = next(r for r in results if r["name"] == f"base-{other}-few")
    reg_a = next(r for r in results if r["name"] == f"adapted-{other}-few")
    assert ad["task_ids"] == best["task_ids"], "base and adapted must be scored on the same task IDs"
    verdict = {"trained_contract": trained, "best_base_prompt": best["mode"], "k": a.k,
        "pass_k": {"base_best": best["pass_k"], "adapted": ad["pass_k"]},
        "tokens_per_solved": {"base_best": best["tokens_per_solved"], "adapted": ad["tokens_per_solved"]},
        "regression": {"contract": other, "base": reg_b["pass_k"], "adapted": reg_a["pass_k"],
                       "delta": round(reg_a["pass_k"] - reg_b["pass_k"], 4)}}
    (ROOT / "results" / "compare.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    md = "# Kết quả bước 3\n\n" + evaluate.table(results) + "\n\n```json\n" + json.dumps(verdict, indent=1) + "\n```\n"
    (ROOT / "results" / "summary.md").write_text(md, encoding="utf-8")
    print(evaluate.table(results)); print(json.dumps(verdict, indent=1))
