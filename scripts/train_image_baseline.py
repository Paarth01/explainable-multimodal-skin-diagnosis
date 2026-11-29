import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.baselines.image_baseline import run

def main():
    p=argparse.ArgumentParser(description="Train frozen-DINOv2 image-only baselines.")
    p.add_argument("--models",choices=["all","linear","mlp"],default="all")
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--patience",type=int,default=12)
    p.add_argument("--learning-rate",type=float,default=1e-3)
    p.add_argument("--hidden-dim",type=int,default=256)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts"/"image_baseline")
    p.add_argument("--force",action="store_true",help="allow writing into an existing output folder")
    a=p.parse_args()
    if (a.output_dir/'mlp_best.pt').exists() and not a.force:  # guard added 2026-11-29: v1 artifacts are committed
        sys.exit(f'{a.output_dir} holds the committed v1 baseline; refusing to overwrite (use --force or a new --output-dir).')
    results=run(ROOT,a.output_dir,a.models,a.epochs,a.batch_size,a.patience,
        a.learning_rate,a.hidden_dim,a.seed)
    for name,m in results.items():
        print(f"{name}: accuracy={m['accuracy']:.4f}, balanced_accuracy={m['balanced_accuracy']:.4f}, macro_f1={m['macro_f1']:.4f}, weighted_f1={m['weighted_f1']:.4f}")
    print("Saved:",a.output_dir/"validation_metrics.json")
if __name__=="__main__": main()
