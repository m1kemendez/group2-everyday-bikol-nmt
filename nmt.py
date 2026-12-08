"""Shared direction tags, NLLB tokenization and dynamic padding for Group 2."""
import csv,hashlib,json,os,random
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE_MODEL='facebook/nllb-200-distilled-600M'
BASE_REVISION='f8d333a098d19b4fd9a8b18f94170487ad3f821d'
LANGS={'eng_Latn':'English','bcl_South':'Southern Catanduanes Bikol','bcl_North':'Northern Catanduanes Bikol'}
COLUMNS={'eng_Latn':'english','bcl_South':'southern','bcl_North':'northern'}
DIRECTIONS=[('bcl_South','eng_Latn'),('bcl_North','eng_Latn'),('eng_Latn','bcl_South'),('eng_Latn','bcl_North')]
# Neither Catanduanes variant has a pretrained NLLB token. Tagalog is an explicit
# proxy; ordinary-text dialect tags distinguish the target/source variants.
PROXIES={'eng_Latn':'eng_Latn','bcl_South':'tgl_Latn','bcl_North':'tgl_Latn'}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_rows(split):
    with (ROOT/'data/splits'/f'{split}.csv').open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def tagged(text,source,target):
    dialect=target if target!='eng_Latn' else source
    return ('[south] ' if dialect=='bcl_South' else '[north] ')+text.strip()
def seed_everything(seed):
    import torch,numpy as np
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def load_tokenizer():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(ROOT/'tokenizer'),local_files_only=True)
    for token in ['eng_Latn','tgl_Latn']:
        if tok.convert_tokens_to_ids(token)==tok.unk_token_id:raise ValueError('Missing NLLB proxy token: '+token)
    return tok
def base_location(override=None):
    location=override or os.getenv('BIKOL_BASE_MODEL') or (str(ROOT/'runtime/base_model') if (ROOT/'runtime/base_model/config.json').exists() else BASE_MODEL)
    return location,({} if Path(location).is_dir() else {'revision':BASE_REVISION})
def encode(rows,tok,max_length=128):
    examples=[];maximum={'source':0,'target':0}
    for source,target in DIRECTIONS:
        tok.src_lang=PROXIES[source];tok.tgt_lang=PROXIES[target]
        for row in rows:
            inp=tok(tagged(row[COLUMNS[source]],source,target),add_special_tokens=True)
            labels=tok(text_target=row[COLUMNS[target]],add_special_tokens=True)['input_ids']
            maximum['source']=max(maximum['source'],len(inp['input_ids']));maximum['target']=max(maximum['target'],len(labels))
            if max(len(inp['input_ids']),len(labels))>max_length:raise ValueError(f"ID {row['id']} exceeds max_length={max_length}; increase it, rather than silently truncate.")
            examples.append({'input_ids':inp['input_ids'],'attention_mask':inp['attention_mask'],'labels':labels})
    return examples,maximum
def collator(tok):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    def collate(batch):
        return {name:pad_sequence([torch.tensor(r[name],dtype=torch.long) for r in batch],batch_first=True,
          padding_value=-100 if name=='labels' else tok.pad_token_id if name=='input_ids' else 0)
          for name in ['input_ids','attention_mask','labels']}
    return collate
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
