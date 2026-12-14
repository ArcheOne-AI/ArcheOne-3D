"""Detection metrics on the ground truth paired with a request file."""
import os

from vis4d.zoo.base import get_default_cfg
from configs._common import detection_callbacks
from grounding_eval.data.datasets.in_the_wild import load_in_the_wild_class_map


def get_config():
    annotation = os.environ["ARCHEONE_EVAL_GROUND_TRUTH"]
    config = get_default_cfg(exp_name="archeone_jsonl")
    config.callbacks = detection_callbacks(config, annotation, load_in_the_wild_class_map(annotation), freq_thresh=20)
    return config.value_mode()
