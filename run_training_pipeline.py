#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("\n>>", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def resolve_path(path_str: str | None, base: Path) -> Path:
    if path_str is None:
        return base
    path = Path(path_str)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise SystemExit(f"Missing {label}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full training pipeline: preprocess → phase1 → autoencoder → synthetic → phase2."
    )
    parser.add_argument("--data-dir", default="data", help="Directory with raw inputs.")
    parser.add_argument("--out-dir", default="training_artifacts", help="Root output directory.")

    # Preprocess options
    parser.add_argument("--norm", choices=["z", "0-5"], default=None, help="Normalize outputs (urban/rural).")
    parser.add_argument("--k-income", type=int, default=5, help="KNN neighbors for income imputation.")
    parser.add_argument("--k-fac", type=int, default=5, help="KNN neighbors for facilities/distance imputation.")
    parser.add_argument(
        "--z-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use z-norm inside KNN models.",
    )

    # Label files
    parser.add_argument("--p1y-rural", default=None, help="Phase1 rural labels CSV.")
    parser.add_argument("--p1y-urban", default=None, help="Phase1 urban labels CSV.")
    parser.add_argument("--p2y-rural", default=None, help="Phase2 rural target CSV.")
    parser.add_argument("--p2y-urban", default=None, help="Phase2 urban target CSV.")

    # Phase1 hyperparams
    parser.add_argument("--p1-epochs", type=int, default=None)
    parser.add_argument("--p1-lr", type=float, default=0.001)
    parser.add_argument("--p1-batch", type=int, default=32)

    # Autoencoder hyperparams
    parser.add_argument("--ae-epochs", type=int, default=100)
    parser.add_argument("--ae-lr", type=float, default=None)
    parser.add_argument("--ae-batch-size", type=int, default=32)

    # Synthetic options
    parser.add_argument("--synthetic-use-gmm", action="store_true", help="Use GMM sampling for tails.")

    args = parser.parse_args()

    data_dir = resolve_path(args.data_dir, REPO_ROOT / "data")
    out_dir = resolve_path(args.out_dir, REPO_ROOT / "training_artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Raw inputs
    long_df = data_dir / "long_df.csv"
    completed = data_dir / "completed_surveys.csv"
    urban_list = data_dir / "hh_urban.txt"
    rural_list = data_dir / "hh_rural.txt"
    require_exists(long_df, "long_df.csv")
    require_exists(completed, "completed_surveys.csv")
    require_exists(urban_list, "hh_urban.txt")
    require_exists(rural_list, "hh_rural.txt")

    # Label inputs
    p1y_rural = resolve_path(args.p1y_rural, data_dir / "p1y_rural.csv")
    p1y_urban = resolve_path(args.p1y_urban, data_dir / "p1y_urban.csv")
    p2y_rural = resolve_path(args.p2y_rural, data_dir / "y_rural.csv")
    p2y_urban = resolve_path(args.p2y_urban, data_dir / "y_urban.csv")
    require_exists(p1y_rural, "Phase1 rural labels")
    require_exists(p1y_urban, "Phase1 urban labels")
    require_exists(p2y_rural, "Phase2 rural targets")
    require_exists(p2y_urban, "Phase2 urban targets")

    # Output structure
    preprocess_dir = out_dir / "preprocess"
    phase1_dir = out_dir / "phase1"
    ae_dir = out_dir / "autoencoder"
    synthetic_dir = out_dir / "synthetic"
    phase2_dir = out_dir / "phase2"

    preprocess_dir.mkdir(parents=True, exist_ok=True)
    phase1_dir.mkdir(parents=True, exist_ok=True)
    ae_dir.mkdir(parents=True, exist_ok=True)
    synthetic_dir.mkdir(parents=True, exist_ok=True)
    phase2_dir.mkdir(parents=True, exist_ok=True)

    # 1) Preprocess
    subset_csv = preprocess_dir / "subset.csv"
    modified_txt = preprocess_dir / "modified_households.txt"
    preprocess_cmd = [
        sys.executable, str(REPO_ROOT / "preprocess.py"),
        "--long", str(long_df),
        "--completed", str(completed),
        "--urban-list", str(urban_list),
        "--rural-list", str(rural_list),
        "--out", str(subset_csv),
        "--modified", str(modified_txt),
        "--k-income", str(args.k_income),
        "--k-fac", str(args.k_fac),
    ]
    if args.z_norm:
        preprocess_cmd.append("--z-norm")
    if args.norm:
        preprocess_cmd += ["--norm", args.norm]
    run(preprocess_cmd)

    rural_x = preprocess_dir / "rural.csv"
    urban_x = preprocess_dir / "urban.csv"
    require_exists(rural_x, "preprocess output rural.csv")
    require_exists(urban_x, "preprocess output urban.csv")

    # 2) Phase 1 training (rural + urban)
    phase1_rural_out = phase1_dir / "rural"
    phase1_urban_out = phase1_dir / "urban"
    phase1_rural_out.mkdir(parents=True, exist_ok=True)
    phase1_urban_out.mkdir(parents=True, exist_ok=True)

    p1_base = [sys.executable, str(REPO_ROOT / "phase1.py")]

    p1_rural_cmd = [
        *p1_base,
        "--preset", "rural",
        "--xfile", str(rural_x),
        "--yfile", str(p1y_rural),
        "--outdir", str(phase1_rural_out),
        "--lr", str(args.p1_lr),
        "--batch", str(args.p1_batch),
    ]
    if args.p1_epochs is not None:
        p1_rural_cmd += ["--epochs", str(args.p1_epochs)]
    run(p1_rural_cmd)

    p1_urban_cmd = [
        *p1_base,
        "--preset", "urban",
        "--xfile", str(urban_x),
        "--yfile", str(p1y_urban),
        "--outdir", str(phase1_urban_out),
        "--lr", str(args.p1_lr),
        "--batch", str(args.p1_batch),
    ]
    if args.p1_epochs is not None:
        p1_urban_cmd += ["--epochs", str(args.p1_epochs)]
    run(p1_urban_cmd)

    # Save Phase 1 weights in w_p1/
    w_p1 = REPO_ROOT / "w_p1"
    w_p1.mkdir(parents=True, exist_ok=True)
    shutil.copy2(phase1_rural_out / "all_models.pt", w_p1 / "rural.pt")
    shutil.copy2(phase1_urban_out / "all_models.pt", w_p1 / "urban.pt")

    # 3) Phase 1 inference to generate AE inputs
    p1_pred_rural = phase1_rural_out / "p1_pred_rural.csv"
    p1_pred_urban = phase1_urban_out / "p1_pred_urban.csv"

    run([
        sys.executable, str(REPO_ROOT / "inference_phase1.py"),
        "--preset", "rural",
        "--xfile", str(rural_x),
        "--weights", str(w_p1 / "rural.pt"),
        "--output", str(p1_pred_rural),
    ])
    run([
        sys.executable, str(REPO_ROOT / "inference_phase1.py"),
        "--preset", "urban",
        "--xfile", str(urban_x),
        "--weights", str(w_p1 / "urban.pt"),
        "--output", str(p1_pred_urban),
    ])

    # 4) Train autoencoder and export latent CSVs
    w_ae = REPO_ROOT / "w_ae"
    w_ae.mkdir(parents=True, exist_ok=True)

    ae_rural_csv = ae_dir / "rural_autoencoder.csv"
    ae_urban_csv = ae_dir / "urban_autoencoder.csv"

    ae_base = [
        sys.executable, str(REPO_ROOT / "autoencoder.py"),
        "--preset", "none",
        "--epochs", str(args.ae_epochs),
        "--batch-size", str(args.ae_batch_size),
    ]
    if args.ae_lr is not None:
        ae_base += ["--lr", str(args.ae_lr)]

    run([
        *ae_base,
        "--input", str(p1_pred_rural),
        "--output", str(ae_rural_csv),
        "--save-model", str(w_ae / "autoencoder_rural.pt"),
    ])
    run([
        *ae_base,
        "--input", str(p1_pred_urban),
        "--output", str(ae_urban_csv),
        "--save-model", str(w_ae / "autoencoder_urban.pt"),
    ])

    # 5) Synthetic augmentation
    syn_rural_root = synthetic_dir / "rural"
    syn_urban_root = synthetic_dir / "urban"
    syn_rural_root.mkdir(parents=True, exist_ok=True)
    syn_urban_root.mkdir(parents=True, exist_ok=True)

    syn_rural_cmd = [
        sys.executable, str(REPO_ROOT / "synthetic_rural.py"),
        "--x-path", str(rural_x),
        "--ae-path", str(ae_rural_csv),
        "--y-path", str(p2y_rural),
        "--output-root", str(syn_rural_root),
    ]
    if args.synthetic_use_gmm:
        syn_rural_cmd.append("--use-gmm")
    run(syn_rural_cmd)

    syn_urban_cmd = [
        sys.executable, str(REPO_ROOT / "synthetic_urban.py"),
        "--x-path", str(urban_x),
        "--ae-path", str(ae_urban_csv),
        "--y-path", str(p2y_urban),
        "--output-root", str(syn_urban_root),
    ]
    if args.synthetic_use_gmm:
        syn_urban_cmd.append("--use-gmm")
    run(syn_urban_cmd)

    # 6) Phase 2 training (rural + urban)
    p2x_rural = syn_rural_root / "inputs" / "p2x_rural.csv"
    p2y_rural_out = syn_rural_root / "inputs" / "p2y_rural.csv"
    p2x_urban = syn_urban_root / "inputs" / "p2x_urban.csv"
    p2y_urban_out = syn_urban_root / "inputs" / "p2y_urban.csv"
    require_exists(p2x_rural, "synthetic rural p2x")
    require_exists(p2y_rural_out, "synthetic rural p2y")
    require_exists(p2x_urban, "synthetic urban p2x")
    require_exists(p2y_urban_out, "synthetic urban p2y")

    phase2_rural_out = phase2_dir / "rural"
    phase2_urban_out = phase2_dir / "urban"
    phase2_rural_out.mkdir(parents=True, exist_ok=True)
    phase2_urban_out.mkdir(parents=True, exist_ok=True)

    run([
        sys.executable, str(REPO_ROOT / "phase2.py"),
        "--preset", "rural",
        "--xfile", str(p2x_rural),
        "--yfile", str(p2y_rural_out),
        "--outdir", str(phase2_rural_out),
    ])
    run([
        sys.executable, str(REPO_ROOT / "phase2.py"),
        "--preset", "urban",
        "--xfile", str(p2x_urban),
        "--yfile", str(p2y_urban_out),
        "--outdir", str(phase2_urban_out),
    ])

    # Save Phase 2 inference bundle in w_p2/
    w_p2 = REPO_ROOT / "w_p2"
    w_p2.mkdir(parents=True, exist_ok=True)
    shutil.copy2(phase2_rural_out / "stack_inference_bundle.joblib", w_p2 / "rural.joblib")
    shutil.copy2(phase2_urban_out / "stack_inference_bundle.joblib", w_p2 / "urban.joblib")

    print("\nTraining pipeline complete.")
    print(f"Artifacts in: {out_dir}")
    print(f"Weights in: {w_p1}, {w_ae}, {w_p2}")


if __name__ == "__main__":
    main()
