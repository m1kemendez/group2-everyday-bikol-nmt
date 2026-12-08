"""Load Group 2's new adapter and translate through the four trained directions."""
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
import nmt
from nmt import LANGS,DIRECTIONS

class Engine:
    def __init__(self,base_model=None):
        import torch
        from transformers import AutoModelForSeq2SeqLM
        from peft import PeftModel
        self.torch=torch;torch.set_num_threads(4)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.dtype=torch.bfloat16 if self.device=='cuda' and torch.cuda.is_bf16_supported() else torch.float16 if self.device=='cuda' else torch.float32
        self.tokenizer=nmt.load_tokenizer();location,options=nmt.base_location(base_model)
        base=AutoModelForSeq2SeqLM.from_pretrained(location,torch_dtype=self.dtype,low_cpu_mem_usage=True,attn_implementation='sdpa',**options)
        self.model=PeftModel.from_pretrained(base,str(nmt.ROOT/'adapter'),is_trainable=False).to(self.device).eval()
        self.model.config.use_cache=True
        self.language_ids={language:self.tokenizer.convert_tokens_to_ids(proxy) for language,proxy in nmt.PROXIES.items()}
        assert all(i!=self.tokenizer.unk_token_id for i in self.language_ids.values())
    def translate_batch(self,texts,source,target,baseline=False,score=False):
        if (source,target) not in DIRECTIONS:raise ValueError('Choose English and one Bikol dialect.')
        if not texts or any(not isinstance(t,str) or not t.strip() for t in texts):raise ValueError('Enter a sentence.')
        self.tokenizer.src_lang=nmt.PROXIES[source]
        prepared=[nmt.tagged(t,source,target) for t in texts]
        lengths=[len(self.tokenizer(t)['input_ids']) for t in prepared]
        if max(lengths)>128:raise ValueError('Please split this into shorter sentences (up to 128 model tokens).')
        if self.device=='cuda':self.torch.cuda.synchronize()
        started=perf_counter()
        encoded=self.tokenizer(prepared,padding=True,return_tensors='pt').to(self.device)
        context=self.model.disable_adapter() if baseline else nullcontext()
        with context,self.torch.inference_mode():
            result=self.model.generate(**encoded,forced_bos_token_id=self.language_ids[target],max_new_tokens=128,num_beams=1,
              do_sample=False,return_dict_in_generate=True,output_scores=score)
            confidence=[None]*len(texts)
            if score:
                transitions=self.model.compute_transition_scores(result.sequences,result.scores,normalize_logits=True)
                generated=result.sequences[:,-transitions.shape[1]:]
                for i in range(len(texts)):
                    selected=transitions[i][generated[i]!=self.tokenizer.pad_token_id]
                    confidence[i]=float(selected.mean().exp()) if selected.numel() else None
        output=self.tokenizer.batch_decode(result.sequences,skip_special_tokens=True)
        if self.device=='cuda':self.torch.cuda.synchronize()
        elapsed=(perf_counter()-started)*1000
        return [{'translated_text':text.strip(),'confidence_score':confidence[i],'source_tokens':lengths[i],
          'output_tokens':int((result.sequences[i]!=self.tokenizer.pad_token_id).sum()),'inference_latency_ms':elapsed,'batch_size':len(texts)} for i,text in enumerate(output)]
    def translate(self,text,source,target):return self.translate_batch([text],source,target,score=True)[0]
