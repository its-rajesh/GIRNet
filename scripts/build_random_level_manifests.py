#!/usr/bin/env python3
"""Random per-edge level manifests used in the paper (built from the heterogeneous_v1 rows).

Every mixture keeps its song, segment, and room; only the 12 directed path levels change.
* train: no fixed levels; ``random_edge_levels=[-40, 0]`` makes ConvolutiveRenderDataset draw
  i.i.d. U(-40, 0) dB levels per edge, redrawn every epoch (seeded by render_seed and epoch).
* val / test: one fixed i.i.d. U(-40, 0) dB draw per mixture (seeds 20261122 / 20261120).
"""
import argparse
import json
from pathlib import Path

import numpy as np

MASK = ~np.eye(4, dtype=bool)


def rows(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def fixed(rows_in, seed, prefix, relabel):
    rng = np.random.default_rng(seed)
    out = []
    for r in rows_in:
        m = np.zeros((4, 4))
        m[MASK] = rng.uniform(-40.0, 0.0, size=12)
        r = dict(r)
        r.update(example_id=prefix + r["example_id"], edge_levels_db=m.round(4).tolist(),
                 nominal_bleed_db=float(m[MASK].mean()), graph_pattern_id=-1)
        if relabel:
            r["heterogeneous_target_definition"] = f"iid uniform [-40.0,0.0] dB per edge, seed {seed}"
        out.append(r)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-dir", type=Path, required=True, help="directory with heterogeneous_v1 train/val/test.jsonl")
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    train = []
    for r in rows(a.source_dir / "train.jsonl"):
        r = dict(r)
        r.pop("edge_levels_db"); r.pop("graph_pattern_id")
        r.update(example_id="rnd_" + r["example_id"], random_edge_levels=[-40.0, 0.0],
                 heterogeneous_target_definition="iid U(-40,0) dB per edge, redrawn each epoch")
        train.append(r)
    splits = {"train_random.jsonl": train,
              "val_random.jsonl": fixed(rows(a.source_dir / "val.jsonl"), 20261122, "rnd_", relabel=False),
              "test_random.jsonl": fixed(rows(a.source_dir / "test.jsonl"), 20261120, "rand_", relabel=True)}
    for name, rs in splits.items():
        with (a.output_dir / name).open("w") as f:
            for r in rs:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        print(name, len(rs))


if __name__ == "__main__":
    main()
