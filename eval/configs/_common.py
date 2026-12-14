"""The inference dataloader and evaluator callbacks used by the benchmark configs."""

from functools import lru_cache

from vis4d.config import class_config
from vis4d.config.typing import DataConfig
from vis4d.data.data_pipe import DataPipe
from vis4d.data.transforms.base import compose
from vis4d.data.transforms.normalize import NormalizeImages
from vis4d.data.transforms.resize import ResizeDepthMaps, ResizeImages, ResizeIntrinsics
from vis4d.data.transforms.to_tensor import ToTensor
from vis4d.zoo.base import get_default_cfg, get_inference_dataloaders_cfg


@lru_cache(maxsize=2)
def _collator(oracle):
    from grounding_eval.connector import GroundingCollator

    mode = {"oracle_eval": True} if oracle else {"text_query_prob": 1.0}
    return GroundingCollator(
        max_prompts_per_image=50,
        use_text_prompts=True,
        filter_empty_boxes=False,
        **mode,
    )


# These function names are part of the runner's task/config check.
def text_collate_fn(batch, **kwargs):
    return _collator(False)(batch)


def oracle_collate_fn(batch, **kwargs):
    return _collator(True)(batch)


def test_config(name, dataset, with_depth, collate_fn):
    shape = (1008, 1008)
    pad = "grounding_eval.data.transforms.pad."
    transforms = [
        class_config(
            "grounding_eval.data.transforms.resize.GenResizeParameters", shape=shape
        ),
        class_config(ResizeImages),
        class_config(ResizeIntrinsics),
    ]
    if with_depth:
        transforms.append(class_config(ResizeDepthMaps))
    transforms.extend(
        [
            class_config(NormalizeImages),
            class_config(
                pad + "CenterPadImages", stride=1, shape=shape, update_input_hw=True
            ),
            class_config(pad + "CenterPadIntrinsics"),
        ]
    )
    if with_depth:
        transforms.append(class_config(pad + "CenterPadDepthMaps"))

    pipe = class_config(
        DataPipe,
        datasets=dataset,
        preprocess_fn=class_config(compose, transforms=transforms),
    )
    config = get_default_cfg(exp_name=name)
    data = DataConfig()
    data.test_dataloader = get_inference_dataloaders_cfg(
        datasets_cfg=class_config(DataPipe, datasets=[pipe]),
        batchprocess_cfg=class_config(compose, transforms=[class_config(ToTensor)]),
        samples_per_gpu=1,
        workers_per_gpu=4,
        collate_fn=collate_fn,
    )
    config.data = data
    return config


def callback(config, evaluator, connector, metrics, prefix):
    return class_config(
        "vis4d.engine.callbacks.evaluator.EvaluatorCallback",
        evaluator=evaluator,
        test_connector=class_config("grounding_eval.connector." + connector),
        metrics_to_eval=metrics,
        save_predictions=True,
        output_dir=config.output_dir,
        save_prefix=prefix,
    )


def detection_callbacks(config, annotation, class_map, freq_thresh):
    det_map = {name: i for i, name in enumerate(sorted(class_map))}
    callbacks = []
    for mode, metrics in (("bbox", ["2D", "3D"]), ("dist", ["3D"])):
        evaluator = class_config(
            "grounding_eval.eval.detect3d.Detect3DEvaluator",
            det_map=det_map,
            cat_map=class_map,
            eval_prox=False,
            iou_type=mode,
            num_columns=4,
            annotation=annotation,
            freq_rare_thresh=5,
            freq_freq_thresh=freq_thresh,
            enable_aprel3d=False,
        )
        callbacks.append(
            callback(
                config,
                evaluator,
                "DetectionEvalConnector",
                metrics,
                f"detection_{mode}",
            )
        )
    return callbacks
