"""Build query-scoped spatial GT from the paired requests and original instance IDs."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path


def build(test_root):
    folder = test_root / 'spatial_reasoning'
    source = json.loads((test_root / 'in_the_wild/InTheWild_v3_val.json').read_bytes())
    images = {i['id']: i for i in source['images']}
    anns = {a['id']: a for a in source['annotations']}
    out = dict(source, images=[], annotations=[])
    seen = set()
    def key(row):
        return (row['meta_info']['image_id'], row['images'][0],
                [(t['annotation_id'], t['category_name']) for t in row['meta_info']['targets']])
    with (folder / 'spatial_reasoning.with_depth.jsonl').open() as wd, (folder / 'spatial_reasoning.wo_depth.jsonl').open() as wo:
        for left, right in zip_longest(wd, wo):
            if left is None or right is None or key(json.loads(left)) != key(json.loads(right)):
                raise ValueError('Spatial requests differ across depth modes')
            row = json.loads(left)
            qid, path, targets = key(row)
            if qid in seen or not targets or len({t[0] for t in targets}) != len(targets):
                raise ValueError(f'Duplicate query or invalid targets: {qid}')
            seen.add(qid)
            for index, (aid, category) in enumerate(targets):
                ann = anns[aid]
                image = images[ann['image_id']]
                if image['file_path'] != path or ann['category_name'] != category:
                    raise ValueError(f'Source instance mismatch: query={qid}, target={aid}')
                if index == 0:
                    out['images'].append(dict(image, id=qid))
                out['annotations'].append(dict(ann, id=len(out['annotations']), image_id=qid))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('test_root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = build(args.test_root)
    with args.output.open('x') as fp:
        json.dump(result, fp, separators=(',', ':'))
    print(f"{len(result['images'])} queries, {len(result['annotations'])} target annotations")
