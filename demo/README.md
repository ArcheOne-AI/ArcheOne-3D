# Single-image grounding examples

Run `python scripts/inference.py --list-examples` from the repository root to list 21 prompts on seven images. Select one with `--example`, for example `--example microphone-point`. Point and box coordinates are measured in the original image, from the top left.

The images are from the Objects365 validation split of ArcheOne-3D-Bench. They retain their original terms and are not covered by the project code license.

Each named example loads its paired millimeter depth map from `depth/`. For RGB-only inference, pass `--type`, `--prompt`, and `--image` without `--depth`.

On the concert image, try `microphone-point`, `stage-guitar`, and `stage-cymbal` to ground three different objects. Natural-language examples include category-aware and category-free descriptions, knowledge questions, and spatial reasoning.

Each `task` has three examples. `type` selects the CLI input format; all four language tasks use `type: 3`.

| Task | Example IDs |
|---|---|
| box | `bottle-box`, `laundry-iron-box`, `tea-cup-box` |
| point | `microphone-point`, `laundry-bottle-point`, `field-football` |
| label | `washing-machine`, `stage-guitar`, `shop-fan` |
| category_aware_description | `teapot`, `kitchen-faucet`, `tea-hat` |
| category_free_description | `kitchen-stovetop`, `stage-cymbal`, `field-cone` |
| knowledge_reasoning | `helmet`, `kitchen-oven`, `tea-sunglasses` |
| spatial_reasoning | `herd-farthest`, `storage-box`, `field-cone-nearest` |
