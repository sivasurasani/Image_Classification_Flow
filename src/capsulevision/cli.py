"""CapsuleVision command-line entry point."""
import argparse
import json
from pathlib import Path

from capsulevision.preflight import environment_report, smoke_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    environment = commands.add_parser("check-environment")
    environment.add_argument("--data-root", type=Path, default=Path("data/raw"))
    environment.add_argument("--output", type=Path)
    smoke = commands.add_parser("smoke-models")
    smoke.add_argument("--model", choices=("resnet50", "mambavision_t"))
    smoke.add_argument("--resnet-weights", type=Path)
    smoke.add_argument("--mamba-weights", type=Path)
    smoke.add_argument("--output", type=Path)
    for command in ("train", "smoke-training"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--config", type=Path, required=True)
        subparser.add_argument("--weights", type=Path, required=True)
        subparser.add_argument("--data-root", type=Path)
        subparser.add_argument("--micro-batch-size", type=int)
        subparser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
        if command == "train":
            subparser.add_argument("--resume", action="store_true")
        else:
            subparser.add_argument("--steps", type=int, default=5)
    for command in ("inspect-data", "build-manifests", "audit-data", "split-validation"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--config", type=Path, default=Path("configs/project.yaml"))
        subparser.add_argument("--data-root", type=Path)
        if command == "audit-data":
            subparser.add_argument("--threshold", type=int, choices=range(7), default=6)
    args = parser.parse_args()
    if args.command == "check-environment":
        return environment_report(args.data_root, args.output)
    if args.command == "smoke-models":
        return smoke_models(args.model, args.resnet_weights, args.mamba_weights, args.output)
    try:
        if args.command in ("train", "smoke-training"):
            from capsulevision.training import run_training

            run_training(args)
        else:
            run_data_command(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.command}: {error}\n")
    return 0


def run_data_command(args):
    import yaml

    from capsulevision import data
    from capsulevision.audit import audit_data

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.data_root or Path(config["data"]["root"])).resolve()
    manifests = Path(config["data"]["manifests_dir"])
    audit = Path(config["data"]["audit_dir"])
    if args.command == "audit-data":
        result = audit_data(manifests, audit, args.threshold)
    elif args.command == "split-validation":
        result = data.split_validation(
            manifests, config["data"]["val_calibrate_fraction"], config["seed"]
        )
    else:
        aliases = yaml.safe_load(
            Path(config["data"]["aliases_file"]).read_text(encoding="utf-8")
        )["classes"]
        classes = json.loads(Path(config["classes_file"]).read_text(encoding="utf-8"))
        if len(aliases) != 10 or set(aliases.values()) != set(classes.values()):
            raise ValueError("CV2024 aliases must map exactly to the canonical classes")
        if args.command == "build-manifests":
            data.build_manifests(root, manifests, aliases, classes)
            return
        result = data.inspection(root, aliases)
        data.write_json(audit / "inspection.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
