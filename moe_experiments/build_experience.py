"""Seed an on-policy experience buffer from earlier measured runs.

Every measured slot of the given run roots (experiment rounds and gate-cycle
epochs) becomes a record in the JSONL buffer used by ``--experience-file``.

    python moe_experiments/build_experience.py --out out/gatex/experience.jsonl \
        --roots out/moex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moe_cycle.experience import ExperienceBuffer, _prompt_config, harvest_round  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--test-prompt-config", default="NN_gen.json")
    parser.add_argument("--conf-key", default="improve_classification_only")
    args = parser.parse_args()

    conf = _prompt_config(args.test_prompt_config, args.conf_key)
    buffer = ExperienceBuffer(args.out)
    total = 0
    for root in args.roots:
        epoch_dirs = sorted({path.parent for path in root.glob("**/synth_nn")})
        for epoch_path in epoch_dirs:
            origin = {"run": str(epoch_path.relative_to(root.parent)), "seeded_from": str(root)}
            added = buffer.add(harvest_round(epoch_path, conf, origin=origin))
            total += added
            if added:
                print(f"{added:4d}  {epoch_path}")
    records = buffer.load()
    prompts = {record["source_nn"] for record in records}
    print(f"added {total}; buffer {args.out} now holds {len(records)} records over "
          f"{len(prompts)} prompts")


if __name__ == "__main__":
    main()
