"""Create the frozen 1,500-row corpus, exact 70/15/15 splits and vocabulary evidence."""
from pathlib import Path
from collections import Counter
import argparse,csv,hashlib,html,json,random,re,statistics,unicodedata
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parent
COLUMNS=['english','southern','northern']
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_csv(path,rows,fields):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def normalize(value):
    text=unicodedata.normalize('NFC',html.unescape(str(value or '')))
    text=re.sub(r'<[^>]+>',' ',text)
    text=''.join(c for c in text if not unicodedata.category(c).startswith('C') or c in '\n\r\t')
    return ' '.join(text.split())
def sentence_key(value):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',value).casefold()))
def words(value):return re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*",value.lower(),re.UNICODE)
def stats(sentences):
    lengths=[len(words(s)) for s in sentences];tokens=[w for s in sentences for w in words(s)];counts=Counter(tokens)
    return {'sentences':len(sentences),'tokens':len(tokens),'types':len(counts),'ttr':len(counts)/len(tokens) if tokens else 0,
      'mean_tokens':statistics.mean(lengths),'median_tokens':statistics.median(lengths),'min_tokens':min(lengths),'max_tokens':max(lengths),'vocabulary':set(counts)}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',default=str(ROOT/'data/sources/Everyday_Northern_Southern_1500.xlsx'))
    parser.add_argument('--seed',type=int,default=42);args=parser.parse_args()
    source=Path(args.input);data=ROOT/'data';results=ROOT/'results'
    if (ROOT/'adapter/adapter_model.safetensors').exists():raise SystemExit('An adapter already exists. Use a fresh project for a changed corpus.')
    ws=load_workbook(source,data_only=True)['Merged dataset']
    raw=[];clean=[];modified=Counter()
    for row in ws.iter_rows(min_row=2,max_col=4,values_only=True):
        if not any(v is not None for v in row):continue
        identifier=int(row[0]);original={'id':identifier,**dict(zip(COLUMNS,row[1:]))};raw.append(original)
        record={'id':identifier}
        for c in COLUMNS:
            record[c]=normalize(original[c]);modified[c]+=record[c]!=original[c]
            if not record[c]:raise ValueError(f'Missing {c} translation for ID {identifier}')
        clean.append(record)
    assert len(clean)==1500 and len({r['id'] for r in clean})==1500
    for c in COLUMNS:assert len({sentence_key(r[c]) for r in clean})==1500,f'Duplicate {c} sentence'
    order=list(range(len(clean)));random.Random(args.seed).shuffle(order)
    split_for={index:('train' if position<1050 else 'val' if position<1275 else 'test') for position,index in enumerate(order)}
    for index,r in enumerate(clean):r['split']=split_for[index]
    write_csv(data/'raw_corpus.csv',raw,['id',*COLUMNS])
    write_csv(data/'cleaned_parallel_corpus.csv',clean,['id',*COLUMNS,'split'])
    write_json(data/'cleaned_parallel_corpus.json',clean)
    overlap=[]
    for split,count in [('train',1050),('val',225),('test',225)]:
        selected=[r for r in clean if r['split']==split];assert len(selected)==count
        write_csv(data/'splits'/f'{split}.csv',selected,['id',*COLUMNS,'split'])
    for c in COLUMNS:
        keys={s:{sentence_key(r[c]) for r in clean if r['split']==s} for s in ['train','val','test']}
        for a,b in [('train','val'),('train','test'),('val','test')]:
            n=len(keys[a]&keys[b]);assert n==0;overlap.append({'language':c,'first_split':a,'second_split':b,'shared_sentences':n})
    write_csv(results/'leakage_check.csv',overlap,['language','first_split','second_split','shared_sentences'])
    flags=[]
    for r in clean:
        issues=[];n=max(1,len(words(r['english'])))
        for c in ['southern','northern']:
            ratio=len(words(r[c]))/n
            if ratio<.3 or ratio>3:issues.append(f'{c}: token-length ratio {ratio:.2f}; review alignment')
            if sentence_key(r[c])==sentence_key(r['english']):issues.append(f'{c}: same text as English; review')
        if issues:flags.append({'id':r['id'],**{c:r[c] for c in COLUMNS},'issues':'; '.join(issues)})
    write_csv(data/'rows_for_language_review.csv',flags,['id',*COLUMNS,'issues'])
    reference=list(csv.DictReader((data/'reference/tagalog_reference.csv').open(encoding='utf-8-sig',newline='')))
    reference_stats=stats([r['source_text'] for r in reference]);ref_vocab=reference_stats.pop('vocabulary')
    analysis=[];distribution=[]
    for c in COLUMNS:
        values=[r[c] for r in clean];s=stats(values);vocab=s.pop('vocabulary')
        analysis.append({'language':c,**s,'reference':'UD Tagalog-Ugnayan, 94 sentences','reference_types':len(ref_vocab),
          'shared_types_with_tagalog':len(vocab&ref_vocab),'vocabulary_overlap_percent':100*len(vocab&ref_vocab)/len(vocab)})
        for low,high in [(1,3),(4,6),(7,9),(10,12),(13,15),(16,20),(21,30),(31,10000)]:
            distribution.append({'language':c,'length_bin':f'{low}+' if high==10000 else f'{low}-{high}','sentences':sum(low<=len(words(v))<=high for v in values)})
    write_csv(results/'vocabulary_stats.csv',analysis,list(analysis[0]))
    write_csv(results/'sentence_length_distribution.csv',distribution,['language','length_bin','sentences'])
    write_json(results/'tagalog_reference_stats.json',reference_stats)
    manifest={'corpus_rows':1500,'complete_triples':1500,'pairs_per_dialect':1500,'seed':args.seed,
      'split_counts':{'train':1050,'val':225,'test':225},'split_shares':{'train':.7,'val':.15,'test':.15},
      'input_file':source.name,'input_sha256':sha(source),'cleaned_csv_sha256':sha(data/'cleaned_parallel_corpus.csv'),
      'split_sha256':{s:sha(data/'splits'/f'{s}.csv') for s in ['train','val','test']},'normalization_changed_cells':dict(modified),
      'diacritics':'Unicode NFC retained; accents not removed','spelling':'No unverified spelling substitutions applied',
      'duplicate_sentences_per_language':{c:0 for c in COLUMNS},'all_split_intersections_zero':True,'alignment_review_flags':len(flags),
      'reference_only':'Tagalog reference is used for vocabulary overlap, never for model training',
      'source_permissions':'Files supplied/shared in this chat. Independent community permissions were not supplied.'}
    write_json(results/'data_manifest.json',manifest)
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
