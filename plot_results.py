"""Plot actual per-epoch losses and the recorded sentence-length distribution."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nmt import ROOT

def main():
    results=ROOT/'results';out=results/'figures';out.mkdir(exist_ok=True)
    hist=list(csv.DictReader((results/'training_log.csv').open(encoding='utf-8',newline='')))
    status=json.loads((results/'training_status.json').read_text())
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
    epochs=[int(r['epoch']) for r in hist]
    ax.plot(epochs,[float(r['train_loss']) for r in hist],marker='o',label='Training loss',color='#1556a4')
    ax.plot(epochs,[float(r['val_loss']) for r in hist],marker='s',label='Validation loss',color='#c66a25')
    ax.axvline(status['best_epoch'],color='#64748b',linestyle='--',label=f"Selected epoch {status['best_epoch']}")
    ax.set(xlabel='Completed epoch',ylabel='Token cross-entropy loss',title='Group 2 training and validation loss')
    ax.set_xticks(epochs);ax.grid(axis='y',alpha=.25);ax.legend();fig.savefig(out/'training_loss.png',dpi=180);plt.close(fig)
    rows=list(csv.DictReader((results/'sentence_length_distribution.csv').open(encoding='utf-8',newline='')))
    bins=list(dict.fromkeys(r['length_bin'] for r in rows));x=list(range(len(bins)))
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
    for j,(language,color) in enumerate([('english','#1556a4'),('southern','#c66a25'),('northern','#34846c')]):
        counts=[int(r['sentences']) for r in rows if r['language']==language]
        ax.bar([i+(j-1)*.25 for i in x],counts,width=.25,label=language.capitalize(),color=color)
    ax.set_xticks(x,bins);ax.set(xlabel='Sentence length (regex words)',ylabel='Sentences',title='Everyday corpus sentence lengths')
    ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(out/'sentence_lengths.png',dpi=180);plt.close(fig)
    print('Recorded loss and corpus plots saved.')
if __name__=='__main__':main()
