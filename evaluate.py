"""Evaluate baseline and new LoRA on all four directions of the frozen test set."""
import argparse,csv,importlib.metadata,json,statistics,time
from pathlib import Path
from datetime import datetime,timezone
from ml_runtime import Engine
import nmt
from prepare_data import write_csv,write_json

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base-model');p.add_argument('--batch-size',type=int,default=8);args=p.parse_args()
    results=nmt.ROOT/'results';done=results/'evaluation_manifest.json'
    if done.exists():raise SystemExit('Completed evaluation exists. Preserve it; use a fresh folder to rerun.')
    status=json.loads((results/'training_status.json').read_text())
    if not status['complete'] or status['completed_epochs']<15:raise ValueError('Complete the required training before final test evaluation.')
    training_protocol=json.loads((results/'training_protocol.json').read_text())
    for split,expected in training_protocol['data_hashes'].items():
        if nmt.sha(nmt.ROOT/'data/splits'/f'{split}.csv')!=expected:raise ValueError('The frozen '+split+' split changed after training.')
    from sacrebleu.metrics import BLEU,CHRF,TER
    metrics=[BLEU(),CHRF(word_order=2),TER()];test=nmt.read_rows('test');assert len(test)==225
    engine=Engine(args.base_model);protocol={'test_sha256':nmt.sha(nmt.ROOT/'data/splits/test.csv'),
      'adapter_sha256':nmt.sha(nmt.ROOT/'adapter/adapter_model.safetensors'),'num_beams':1,'max_new_tokens':128,
      'batch_size':args.batch_size,'proxies':nmt.PROXIES,'directions':nmt.DIRECTIONS}
    protocol=json.loads(json.dumps(protocol))
    protocol_file=results/'evaluation_protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text())!=protocol:raise ValueError('An interrupted evaluation has a different protocol.')
    write_json(protocol_file,protocol)
    predictions_file=results/'test_predictions.csv';records=[]
    if predictions_file.exists():records=list(csv.DictReader(predictions_file.open(encoding='utf-8',newline='')))
    fields=['model','source_lang','target_lang','id','source_sentence','reference','system_output']
    seen={(r['model'],r['source_lang'],r['target_lang'],str(r['id'])) for r in records}
    scores=[]
    for label in ['baseline','lora']:
        for source,target in nmt.DIRECTIONS:
            todo=[r for r in test if (label,source,target,str(r['id'])) not in seen]
            for first in range(0,len(todo),args.batch_size):
                batch=todo[first:first+args.batch_size]
                outputs=engine.translate_batch([r[nmt.COLUMNS[source]] for r in batch],source,target,baseline=label=='baseline')
                for r,out in zip(batch,outputs):records.append({'model':label,'source_lang':source,'target_lang':target,'id':r['id'],
                  'source_sentence':r[nmt.COLUMNS[source]],'reference':r[nmt.COLUMNS[target]],'system_output':out['translated_text']})
                write_csv(predictions_file,records,fields)
                if first%80==0:print(f'{label} {source}->{target}: {min(first+args.batch_size,len(todo))}/{len(todo)} remaining rows',flush=True)
            selected=[r for r in records if r['model']==label and r['source_lang']==source and r['target_lang']==target];assert len(selected)==225
            row={'model':label,'source_lang':source,'target_lang':target,'test_sentences':225}
            for metric,key in zip(metrics,['BLEU','chrF++','TER']):
                row[key]=metric.corpus_score([r['system_output'] for r in selected],[[r['reference'] for r in selected]]).score
                row[key+'_signature']=str(metric.get_signature())
            scores.append(row);print(json.dumps(row),flush=True)
    write_csv(results/'evaluation_metrics.csv',scores,list(scores[0]))
    latency=[]
    # Validation sentences select the timing examples; the test set is not reused for tuning.
    source,target='bcl_South','eng_Latn';val=nmt.read_rows('val');engine.tokenizer.src_lang=nmt.PROXIES[source]
    lengths={r['id']:len(engine.tokenizer(nmt.tagged(r['southern'],source,target))['input_ids']) for r in val}
    for label in ['baseline','lora']:
        for desired in [10,25,50]:
            sentence=min(val,key=lambda r:abs(lengths[r['id']]-desired));text=sentence['southern']
            engine.translate_batch([text],source,target,baseline=label=='baseline')
            measured=[engine.translate_batch([text],source,target,baseline=label=='baseline')[0] for _ in range(5)]
            times=[r['inference_latency_ms'] for r in measured]
            latency.append({'model':label,'target_input_tokens':desired,'actual_input_tokens':lengths[sentence['id']],
              'validation_id':sentence['id'],'source_text':text,'runs':5,'mean_latency_ms':statistics.mean(times),'median_latency_ms':statistics.median(times),
              'min_latency_ms':min(times),'max_latency_ms':max(times),'within_300ms':statistics.mean(times)<300})
    write_csv(results/'latency.csv',latency,list(latency[0]))
    write_json(done,{'protocol':protocol,'hardware':{'device':engine.device,'dtype':str(engine.dtype),
      'gpu':engine.torch.cuda.get_device_name(0) if engine.device=='cuda' else None},
      'versions':{name:importlib.metadata.version(name) for name in ['torch','transformers','peft','sacrebleu']},
      'conditions':8,'predictions':len(records),'metric_rows':len(scores),'completed_utc':datetime.now(timezone.utc).isoformat(),
      'latency_scope':'Batch one, one warm-up, five measured repetitions; includes tokenization/generation/decoding and CUDA synchronization, excludes loading.',
      'code_sha256':{name:nmt.sha(nmt.ROOT/name) for name in ['nmt.py','train.py','ml_runtime.py','evaluate.py']}})
    print('All held-out metrics and latency evidence recorded.',flush=True)
if __name__=='__main__':main()
