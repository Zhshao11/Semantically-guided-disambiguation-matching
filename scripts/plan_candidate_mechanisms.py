"""Print future plan only. Training/full evaluation are intentionally unavailable."""
import argparse
import json
from pathlib import Path

from sdgm.candidate_mechanism_future import require_training_protocol,evaluation_eligibility


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--phase',choices=['plan','train','evaluate','resume'],default='plan')
    a=p.parse_args();config=json.loads(Path(a.config).read_text())
    if a.phase=='plan':
        print(json.dumps({k:config[k] for k in ['mechanism','label_policy','future_training','future_evaluation']},indent=2,ensure_ascii=False))
        return
    require_training_protocol(config)
    if a.phase=='evaluate':evaluation_eligibility(config)
    raise NotImplementedError('Review deliverable prepares contracts only; a future authorized driver must be reviewed before execution')


if __name__=='__main__':main()
