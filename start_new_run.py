"""Create a separate reproduction folder without overwriting the submitted evidence."""
from pathlib import Path
import argparse,shutil
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default=str(ROOT/'runtime/reproduction'))
    args=parser.parse_args();target=Path(args.out).resolve()
    if target==ROOT or (target.exists() and any(target.iterdir())):raise SystemExit('Choose a new, empty output directory.')
    target.mkdir(parents=True,exist_ok=True)
    for name in ['data','tokenizer','static','tests']:shutil.copytree(ROOT/name,target/name,dirs_exist_ok=True)
    for p in [*ROOT.glob('*.py'),ROOT/'requirements.txt',ROOT/'README.md']:
        shutil.copy2(p,target/p.name)
    print('Created fresh experiment at '+str(target))
    print('Run prepare_data.py, train.py and evaluate.py from that folder. The submitted adapter and results were not copied.')
