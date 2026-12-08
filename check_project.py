"""Independently verify frozen data, adapter identity and all recorded metric rows."""
import argparse,csv,json,re,hashlib,math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(path):return list(csv.DictReader(Path(path).open(encoding='utf-8',newline='')))
def key(s):return ' '.join(re.findall(r'\w+',s.casefold()))
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data-only',action='store_true');args=parser.parse_args()
    data=json.loads((ROOT/'results/data_manifest.json').read_text())
    corpus=rows(ROOT/'data/cleaned_parallel_corpus.csv');assert len(corpus)==1500
    assert sha(ROOT/'data/cleaned_parallel_corpus.csv')==data['cleaned_csv_sha256']
    splits={s:rows(ROOT/'data/splits'/f'{s}.csv') for s in ['train','val','test']}
    assert [len(splits[s]) for s in splits]==[1050,225,225]
    assert Counter(tuple(r.items()) for r in corpus)==Counter(tuple(r.items()) for s in splits.values() for r in s)
    for language in ['english','southern','northern']:
        assert all(r[language].strip() for r in corpus)
        assert len({key(r[language]) for r in corpus})==1500
        sets={s:{key(r[language]) for r in splits[s]} for s in splits}
        assert all(not sets[a]&sets[b] for a,b in [('train','val'),('train','test'),('val','test')])
    for split,digest in data['split_sha256'].items():assert sha(ROOT/'data/splits'/f'{split}.csv')==digest
    result={'corpus_rows':1500,'split_rows':[1050,225,225],'all_three_languages_complete_and_unique':True,'leakage_intersections_zero':True}
    if not args.data_only:
        from sacrebleu.metrics import BLEU,CHRF,TER
        state=json.loads((ROOT/'results/training_status.json').read_text());log=rows(ROOT/'results/training_log.csv')
        assert state['complete'] and [int(r['epoch']) for r in log]==list(range(1,16))
        best=min(log,key=lambda r:float(r['val_loss']));assert state['best_epoch']==int(best['epoch'])
        assert math.isclose(state['best_val_loss'],float(best['val_loss']),abs_tol=1e-12)
        adapter=json.loads((ROOT/'adapter/run_manifest.json').read_text())
        assert sha(ROOT/'adapter/adapter_model.safetensors')==adapter['adapter_sha256']
        assert adapter['protocol']['data_hashes']==data['split_sha256']
        evaluation=json.loads((ROOT/'results/evaluation_manifest.json').read_text())
        assert evaluation['protocol']['adapter_sha256']==adapter['adapter_sha256']
        for name,digest in evaluation['code_sha256'].items():assert sha(ROOT/name)==digest,name
        predictions=rows(ROOT/'results/test_predictions.csv');assert len(predictions)==1800
        assert len({(r['model'],r['source_lang'],r['target_lang'],r['id']) for r in predictions})==1800
        metrics=rows(ROOT/'results/evaluation_metrics.csv');assert len(metrics)==8
        for row in metrics:
            chosen=[r for r in predictions if all(r[k]==row[k] for k in ['model','source_lang','target_lang'])];assert len(chosen)==225
            assert {r['id'] for r in chosen}=={r['id'] for r in splits['test']}
            for metric,column in [(BLEU(),'BLEU'),(CHRF(word_order=2),'chrF++'),(TER(),'TER')]:
                score=metric.corpus_score([r['system_output'] for r in chosen],[[r['reference'] for r in chosen]]).score
                assert math.isclose(score,float(row[column]),abs_tol=1e-9)
        result.update({'training_epochs':15,'best_epoch':state['best_epoch'],'adapter_sha256_match':True,
          'predictions':1800,'metric_rows':8,'all_metrics_independently_recomputed':True})
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
