from configs._common import oracle_collate_fn
from configs.in_the_wild._config import build


def get_config():
    return build(
        "archeone_in_the_wild_box_prompt_v3_with_depth",
        with_depth=True,
        collate_fn=oracle_collate_fn,
    )
