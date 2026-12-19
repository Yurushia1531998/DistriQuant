import random
import numpy as np
import torch
import os
from pathlib import Path
from transformers import AutoTokenizer, LlamaTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent
STORAGE_ROOT = (
    Path(os.environ.get("OOD_QUANT_STORAGE_ROOT", PROJECT_ROOT / "artifacts"))
    .expanduser()
    .resolve()
)
DATASETS_DIR = str(
    Path(os.environ.get("OOD_QUANT_DATASETS_ROOT", STORAGE_ROOT / "datasets"))
    .expanduser()
    .resolve()
)
LOADERS_CACHE_DIR = (
    Path(os.environ.get("OOD_QUANT_LOADERS_CACHE_ROOT", PROJECT_ROOT / "cache"))
    .expanduser()
    .resolve()
)


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)


def get_tokenizer(model):
    if "llama" in model.lower():
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise RuntimeError(
                "HF_TOKEN is not set. Export a token approved for the Llama repository."
            )
        if "3" in model:
            tokenizer = AutoTokenizer.from_pretrained(
                model, use_fast=False, use_auth_token=hf_token
            )
        else:
            tokenizer = LlamaTokenizer.from_pretrained(
                model, use_fast=False, use_auth_token=hf_token
            )
        if tokenizer.bos_token_id != 1 or tokenizer.eos_token_id != 2:
            try:
                tokenizer.bos_token_id = 1
                tokenizer.eos_token_id = 2
            except AttributeError:
                pass
    else:
        tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    return tokenizer


def _load_text_split(name, variant, split):
    """Allow an explicit local Arrow cache when the Hub is unavailable."""
    from datasets import Dataset, load_dataset

    directory = os.environ.get(f"OOD_QUANT_{name.upper()}_ARROW_DIR")
    if directory:
        return Dataset.from_file(str(Path(directory) / f"{name}-{split}.arrow"))
    return load_dataset(name, variant, split=split, cache_dir=DATASETS_DIR)


def get_wikitext2(nsamples, seed, seqlen, model, tokenizer):
    traindata = _load_text_split("wikitext", "wikitext-2-raw-v1", "train")
    testdata = _load_text_split("wikitext", "wikitext-2-raw-v1", "test")
    trainenc = tokenizer(" ".join(traindata["text"]), return_tensors="pt")
    testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return (trainloader, testenc)


def get_ptb(nsamples, seed, seqlen, model, tokenizer):
    traindata = _load_text_split("ptb_text_only", "penn_treebank", "train")
    testdata = _load_text_split("ptb_text_only", "penn_treebank", "test")
    trainenc = tokenizer(" ".join(traindata["sentence"]), return_tensors="pt")
    testenc = tokenizer(" ".join(testdata["sentence"]), return_tensors="pt")
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return (trainloader, testenc)


class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids


def get_c4(nsamples, seed, seqlen, model, tokenizer):
    from datasets import load_from_disk

    traindata = load_from_disk(
        os.path.join(DATASETS_DIR, "allenai___c4", "save_to_disk", "train")
    )
    valdata = load_from_disk(
        os.path.join(DATASETS_DIR, "allenai___c4", "save_to_disk", "val")
    )
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]["text"], return_tensors="pt")
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    valenc = tokenizer(" ".join(valdata[:1100]["text"]), return_tensors="pt")
    valenc = valenc.input_ids[:, : 256 * seqlen]
    valenc = TokenizerWrapper(valenc)
    return (trainloader, valenc)


def get_loaders(name, nsamples=128, seed=0, seqlen=2048, model="", tokenizer=None):
    cache_file = str(
        LOADERS_CACHE_DIR / f"{name}_{nsamples}_{seed}_{seqlen}_{model}.pt"
    )
    try:
        return torch.load(cache_file)
    except:
        pass
    if tokenizer is None:
        tokenizer = get_tokenizer(model)
    if "wikitext2" in name:
        loaders = get_wikitext2(nsamples, seed, seqlen, model, tokenizer)
    if "ptb" in name:
        loaders = get_ptb(nsamples, seed, seqlen, model, tokenizer)
    if "c4" in name:
        loaders = get_c4(nsamples, seed, seqlen, model, tokenizer)
    directory = "/".join(cache_file.split("/")[:-1])
    os.makedirs(directory, exist_ok=True)
    torch.save(loaders, cache_file)
    return loaders
