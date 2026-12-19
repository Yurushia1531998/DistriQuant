import os,sys
sys.path.insert(0,os.getcwd())
import transformers, torch, datautils
from datasets import load_dataset
model=['meta-llama/Meta-Llama-3-8B','Qwen/Qwen2-7B','facebook/opt-1.3b'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
print(model,transformers.__version__,torch.__version__)
config=transformers.AutoConfig.from_pretrained(model,cache_dir=os.environ['OOD_QUANT_MODEL_CACHE'])
tokenizer=datautils.get_tokenizer(model)
print(config.model_type,tokenizer('test').input_ids)
for ds,variant in [('wikitext','wikitext-2-raw-v1'),('ptb_text_only','penn_treebank')]:
 print(ds,[len(datautils._load_text_split(ds,variant,k)) for k in ['train','test']])
from datasets import load_from_disk
for split in ["train","val"]:
 print(split,len(load_from_disk(os.path.join(datautils.DATASETS_DIR,"allenai___c4","save_to_disk",split))))
