"""Run with python -m lineshape_ml from dev/Arnav Jain."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .data import DEFAULT_DATA, audit_data, load_dataset, read_archive, unpack_array


def write_json(value, path):
    text = json.dumps(value, indent=2, allow_nan=False)
    if path is None:
        print(text)
    else:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate supervised lineshape models.")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Validate the supplied spectra and parameters.")
    audit.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    audit.add_argument("--output", type=Path)
    training = commands.add_parser("train", help="Select using CV, test once, then save a fitted model.")
    training.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    training.add_argument("--metadata", type=Path, help="Optional CSV for the other five requested parameters.")
    training.add_argument("--model", choices=("random_forest", "extra_trees", "auto"), default="auto")
    training.add_argument("--split", choices=("random", "archive"), default="random")
    training.add_argument("--trees", type=int, default=200)
    training.add_argument("--folds", type=int, default=5)
    training.add_argument("--search-folds", type=int, default=3)
    training.add_argument("--representations", nargs="+", choices=("raw_linear", "raw_log", "peak_features", "combined_linear", "combined_log", "voigt_features"))
    training.add_argument("--jobs", type=int, default=4)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    inference = commands.add_parser("predict", help="Predict from a single spectrum or a named batch NPZ.")
    inference.add_argument("--model", type=Path, required=True, help="Trusted model.joblib created by train.")
    inference.add_argument("--input", type=Path, required=True, help="Single .npy spectrum or .npz intensity/x batch.")
    inference.add_argument("--samples", type=int, default=1, help="Number of spectra in an NPZ (default: 1).")
    inference.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            report = audit_data(args.data_dir)
            write_json(report, args.output)
            if args.output:
                print(f"Audit saved to {args.output}: ready_to_train={report['ready_to_train']}")
            return 0 if report["ready_to_train"] else 2
        if args.command == "train":
            # Validate real inputs before importing estimators or producing artifacts.
            dataset = load_dataset(args.data_dir, args.metadata)
            from .modeling import save_bundle, train
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):
                bundle, report = train(dataset, args.model, args.trees, args.jobs, args.folds,
                                       args.seed, args.split, representations=args.representations,
                                       search_folds=args.search_folds)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            write_json(report, args.output_dir / "metrics.json")
            evaluation_models = bundle.pop("evaluation_models")
            evaluation_bundle = {**bundle, "models": evaluation_models, "fit_scope": "development_only"}
            save_bundle(evaluation_bundle, args.output_dir / "evaluation_model.joblib")
            bundle["fit_scope"] = "all_samples"
            save_bundle(bundle, args.output_dir / "model.joblib")
            from .reporting import export_results
            export_results(report, args.output_dir)
            print(f"Saved metrics and fitted model to {args.output_dir.resolve()}")
            return 0
        import joblib
        from .modeling import predict
        if args.samples < 1:
            raise ValueError("--samples must be positive.")
        if args.input.suffix == ".npz":
            intensity, axis, _ = read_archive(args.input, args.samples)
        elif args.input.suffix == ".npy":
            if args.samples != 1:
                raise ValueError("Use NPZ named intensity/x arrays for batch inference.")
            intensity, axis = unpack_array(np.load(args.input, allow_pickle=False), 1)
        else:
            raise ValueError("Prediction input must be .npy or .npz.")
        # joblib uses pickle: load only models created by this project or another trusted source.
        bundle = joblib.load(args.model)
        write_json(predict(bundle, intensity, axis), args.output)
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
