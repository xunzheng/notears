"""Write prior-constrained SHD for the Linear and NoCurl path experiments."""

import argparse
from pathlib import Path

from add_mec_accuracy import main as update_folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Compute scores without modifying JSON files")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    experiments = (
        ("linear_exist_path_pairs", "acc_MEC_linear_", (
            "W_est_no_prior_l2", "W_est_prior_perfect_l2",
        )),
        ("linear_nocurl_exist_path_pairs", "acc_MEC_nocurl_", (
            "W_est_no_prior_l2", "W_est_prior_perfect_l2_soft", "W_est_prior_perfect_l2_hard",
        )),
    )
    status = 0
    for folder, prefix, keys in experiments:
        print(f"Processing {folder}", flush=True)
        command = [str(root / folder), "--output-prefix", prefix, "--keys", *keys]
        if args.dry_run:
            command.append("--dry-run")
        status |= update_folder(command)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
