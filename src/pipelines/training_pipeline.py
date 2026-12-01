"""Command-line entry point for reproducible diamond regression."""
import argparse
import json
from src.diamond_ml import train_run

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="notebooks/data/gemstone.csv")
    parser.add_argument("--output", required=True, help="New run directory; never overwrite an existing run")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional sampled smoke run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = train_run(args.data, args.output, args.max_rows, args.seed)
    print(json.dumps(report, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
