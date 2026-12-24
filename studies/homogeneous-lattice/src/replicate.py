"""Select configurations without opening any test arrays. Repeat without reselection."""
import argparse
import json
from pathlib import Path
import torch

from compare import PILOTS, FOLLOWUP, fit, DATA

REPEATS = [(28002, 28102), (28003, 28103)]


def select(root):
    plans = {r[0]:r for r in PILOTS + FOLLOWUP}
    records = {name: json.loads((root/'validation'/name/'run.json').read_text(encoding='utf8'))
               for name in plans}

    def choose(names):
        return max(names, key=lambda n: (records[n]['selected_correct'], -records[n]['learned'], n))

    compact = choose(n for n, r in records.items() if r['learned'] <= 1000)
    primary = choose(records)
    selected = {'primary':primary, 'compact':compact, 'one_pixel_per_site':'pixel',
                'one_pixel_compact':'pixel784', 'matched_large':'fine', 'matched_small':'fine784'}
    repeat = list(dict.fromkeys([primary, compact]))
    return dict(selected=selected, repeats=repeat, repeat_seeds=REPEATS,
                primary_seeds=[28001,28101], criteria='Maximum validation count, then fewer trained values, then name',
                validation={n: dict(correct=r['selected_correct'], learned=r['learned'],
                                    selected_step=r['selected_step'], sha256=r['sha256'])
                            for n,r in records.items()})


def main(args):
    record = select(args.root)
    plan = args.root / 'selection.json'
    payload = json.dumps(record, indent=2, allow_nan=False) + '\n'
    if plan.exists() and plan.read_text(encoding='utf8') != payload:
        raise ValueError('Selection changed. Use a fresh output directory.')
    plan.write_text(payload, encoding='utf8')
    print(record['selected'], flush=True)
    by_name = {r[0]:r for r in PILOTS + FOLLOWUP}
    for name in record['repeats']:
        for rule_seed, seed in REPEATS:
            fit(by_name[name], args.root/'repeats', args.data, rule_seed, seed, args.device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/comparison'))
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    main(parser.parse_args())
