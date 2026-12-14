"""InTheWild validation: raw labels and media live in separate roots."""

import os

from vis4d.config import class_config
from vis4d.data.io import FileBackend
from grounding_eval.data.datasets.in_the_wild import (
    InTheWild3DDataset,
    load_in_the_wild_class_map,
)
from configs._common import detection_callbacks, test_config


def build(name, with_depth, collate_fn):
    root = os.environ["ARCHEONE_BENCH_ROOT"]
    dataset_name = "InTheWild_v3_val"
    annotation = os.path.join(os.environ["ARCHEONE_PREPARED_ROOT"], "in_the_wild", dataset_name + ".json")
    class_map = load_in_the_wild_class_map(annotation)
    dataset = class_config(
        InTheWild3DDataset,
        data_root=root,
        dataset_name=dataset_name,
        annotation_file=annotation,
        class_map=class_map,
        with_depth=with_depth,
        data_backend=class_config(FileBackend),
        data_prefix=root,
        cache_as_binary=False,
        min_height_thres=0.0,
    )
    config = test_config(name, dataset, with_depth, collate_fn)
    config.callbacks = detection_callbacks(
        config, annotation, class_map, freq_thresh=20
    )
    return config.value_mode()
