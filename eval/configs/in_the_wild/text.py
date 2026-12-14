from configs._common import text_collate_fn
from configs.in_the_wild._config import build


def get_config():
    return build(
        "archeone_in_the_wild_v3",
        with_depth=False,
        collate_fn=text_collate_fn,
    )
