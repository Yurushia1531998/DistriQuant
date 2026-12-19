import os,sys,runpy
sys.path.insert(0,os.getcwd())
import torch, datautils, tokenizers, transformers
with torch.serialization.safe_globals([datautils.TokenizerWrapper,transformers.BatchEncoding,tokenizers.Encoding]):
    for dataset in ('c4','wikitext2','ptb'):
        name = datautils.LOADERS_CACHE_DIR / f'{dataset}_128_0_2048_meta-llama/Meta-Llama-3-8B.pt'
        train,test = torch.load(name,weights_only=True)
        print(dataset,len(train),train[0][0].shape,test.input_ids.shape)
        assert len(train)==128 and train[0][0].shape[-1]==2048
    if len(sys.argv)>1:
        runpy.run_path('run_arb.py',run_name='__main__')
