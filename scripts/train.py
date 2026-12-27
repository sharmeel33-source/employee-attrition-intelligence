"""Train both model variants and save the bundle: python scripts/train.py"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attrition.train import comparison_table, save_bundle, train_bundle  # noqa: E402

start = time.time()
bundle = train_bundle()
path = save_bundle(bundle)
for key, variant in bundle["variants"].items():
    print(f"\n== {key}: selected {variant['selected']} (threshold {variant['threshold']:.3f})")
    table = comparison_table(variant)
    print(table[["model", "cv_pr_auc", "cv_pr_auc_std", "cv_roc_auc", "test_pr_auc",
                 "test_roc_auc", "test_precision", "test_recall", "test_f1",
                 "test_accuracy", "test_brier"]].round(3).to_string(index=False))
    print("params:", variant["models"][variant["selected"]]["params"])
print(f"\nSaved {path} in {time.time() - start:.0f}s")
