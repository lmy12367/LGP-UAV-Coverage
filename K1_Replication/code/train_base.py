"""Train Full LGP or Human Linear with the default settings for this coverage level."""
import argparse
from dataclasses import replace
from pathlib import Path
import main_V5

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scorer', choices=['lgp', 'human_linear'])
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    train = Path(__file__).resolve().parents[1] / 'data/train'
    paths = sorted(str(p) for p in train.glob('*.json'))
    if len(paths) != 9:
        parser.error('Expected nine training instances.')
    config = replace(main_V5.DEFAULT_CONFIG, scorer_type=args.scorer, seed=42,
                     base_results_dir=str(args.destination), resume_training=False, resume_run_dir='')
    main_V5.run_training(config, json_paths=paths)
