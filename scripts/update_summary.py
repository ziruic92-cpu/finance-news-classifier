"""Scan all artifacts and generate a clean summary_metrics.csv with dataset annotations."""
import json, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results = []

for d in sorted((ROOT / "artifacts").iterdir()):
    if not d.is_dir():
        continue
    mf = d / "metrics_test.json"
    if not mf.exists():
        continue
    m = json.loads(mf.read_text(encoding="utf-8"))
    cm = m.get("confusion_matrix", [])
    n_classes = len(cm)
    n_test = sum(sum(row) for row in cm) if cm else 0

    # Determine dataset (handle missing confusion matrix)
    if n_test == 0:
        # Try to infer from other fields
        train_size = m.get("train_size", 0)
        if train_size == 2541:
            dataset = "splits_v7"
            n_test = 551
            n_classes = 8
        else:
            # Look for classification_report support sum
            cr = m.get("classification_report", {})
            if cr:
                support_sum = sum(v.get("support", 0) for v in cr.values() if isinstance(v, dict))
                if support_sum == 275:
                    dataset = "splits_v3"
                    n_test = 275
                    n_classes = 8
                elif support_sum == 220:
                    dataset = "splits_v4"
                    n_test = 220
                    n_classes = 8
    dataset = "unknown"
    if n_classes == 8 and n_test == 220:
        dataset = "splits_v4"
    elif n_classes == 8 and n_test == 275:
        dataset = "splits_v3"
    elif n_classes == 5 and n_test == 856:
        dataset = "20newsgroups_5class"
    elif n_classes == 8 and n_test == 551:
        dataset = "splits_v7"

    results.append({
        "experiment": d.name,
        "accuracy": round(m["accuracy"], 4),
        "macro_f1": round(m.get("macro_f1", 0), 4),
        "num_classes": n_classes,
        "test_samples": n_test,
        "dataset": dataset,
    })

print(f"Found {len(results)} completed experiments\n")

# Print table
header = f'{"Experiment":36s} {"Data":20s} {"Cls":4s} {"N":5s} {"Acc":8s} {"F1":8s}'
print(header)
print("-" * 85)
for r in results:
    print(f'{r["experiment"]:36s} {r["dataset"]:20s} {r["num_classes"]:<4d} {r["test_samples"]:<5d} {r["accuracy"]:.4f}   {r["macro_f1"]:.4f}')

# Write CSV
out = ROOT / "results" / "summary_metrics.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["experiment", "accuracy", "macro_f1", "num_classes", "test_samples", "dataset"])
    for r in results:
        w.writerow([r["experiment"], r["accuracy"], r["macro_f1"], r["num_classes"], r["test_samples"], r["dataset"]])
print(f"\nSaved to {out}")

# Also write a markdown version
md = ROOT / "results" / "summary_metrics.md"
with md.open("w", encoding="utf-8") as f:
    f.write("# 实验指标汇总\n\n")
    f.write("| 实验 | 数据集 | 分类数 | 测试样本 | 准确率 | Macro F1 |\n")
    f.write("|------|--------|--------|----------|--------|----------|\n")
    for r in results:
        f.write(f"| {r['experiment']} | {r['dataset']} | {r['num_classes']} | {r['test_samples']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |\n")
    f.write(f"\n> 生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
print(f"Saved to {md}")
