"""Zero-shot lm-eval using the cluster's offline Hugging Face Arrow cache."""
import argparse
import json
import os
from pathlib import Path

import lm_eval
from datasets import Dataset, DatasetDict, concatenate_datasets, disable_caching
from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks import TaskManager
from lm_eval.utils import load_yaml_config, make_table

TASKS = (
    "super_glue/boolq/default", "super_glue/copa/default",
    "lambada/lambada_openai", "lambada/lambada_standard",
    "piqa/piqa", "openbookqa/openbookqa", "winogrande/default",
    "arc/arc_easy", "arc/arc_challenge", "hellaswag/hellaswag",
)


class CachedTask(ConfigurableTask):
    def download(self, dataset_kwargs=None, **kwargs):
        # datasets 2.x cannot resolve Hub IDs offline from Arrow files alone.
        name = self.DATASET_PATH.replace("/", "___")
        variant = self.DATASET_NAME or ("plain_text" if name == "lambada" else "default")
        root = Path(os.environ["HF_DATASETS_CACHE"]) / name / variant
        versions = list(root.glob("*/*/dataset_info.json"))
        if len(versions) != 1:
            raise RuntimeError(f"Expected one cached revision under {root}, got {versions}")
        folder = versions[0].parent
        prefix = self.DATASET_PATH.split("/")[-1]
        self.dataset = DatasetDict()
        for split in (self.config.training_split, self.config.validation_split, self.config.test_split):
            if not split:
                continue
            files = sorted(folder.glob(f"{prefix}-{split}*.arrow"))
            if not files:
                raise FileNotFoundError(f"Missing {split} under {folder}")
            parts = [Dataset.from_file(str(path)) for path in files]
            self.dataset[split] = parts[0] if len(parts) == 1 else concatenate_datasets(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("tokenizer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    # Keep transformed examples in temporary storage, outside the shared cache.
    disable_caching()
    root = Path(lm_eval.__file__).parent / "tasks"
    tasks = []
    for name in TASKS:
        config = load_yaml_config(str(root / (name + ".yaml")))
        task = CachedTask(config=config)
        print(task.config.task, len(task.eval_docs))
        tasks.append(task)
    if args.check:
        from transformers import AutoConfig, AutoTokenizer
        config = AutoConfig.from_pretrained(args.checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        print(config.model_type, tokenizer.encode("test"))
        return
    result = lm_eval.simple_evaluate(
        model="hf", model_args=f"pretrained={args.checkpoint},tokenizer={args.tokenizer},dtype=bfloat16",
        tasks=tasks, task_manager=TaskManager(include_defaults=False),
        num_fewshot=0, device="cuda:0", batch_size="auto", max_batch_size=128,
        log_samples=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str))
    print(make_table(result))


if __name__ == "__main__":
    main()
