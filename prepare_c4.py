"""Prepare the first English C4 train and validation shards in reference order."""
from pathlib import Path

from datasets import load_dataset

from datautils import DATASETS_DIR


def main():
    root = Path(DATASETS_DIR) / "allenai___c4" / "save_to_disk"
    for split, folder, count in [
        ("train", "train", "01024"),
        ("validation", "val", "00008"),
    ]:
        target = root / folder
        if (target / "state.json").is_file():
            continue
        filename = f"en/c4-{split}.00000-of-{count}.json.gz"
        data = load_dataset(
            "allenai/c4",
            data_files={split: filename},
            split=split,
            cache_dir=DATASETS_DIR,
        )
        data.save_to_disk(str(target))


if __name__ == "__main__":
    main()
