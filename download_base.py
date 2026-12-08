"""Fetch the pinned official NLLB model without bundling its full weights in Git."""
from pathlib import Path
from huggingface_hub import snapshot_download
from nmt import ROOT,BASE_MODEL,BASE_REVISION,sha
EXPECTED='c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42'
if __name__=='__main__':
    folder=ROOT/'runtime/base_model'
    snapshot_download(BASE_MODEL,revision=BASE_REVISION,local_dir=folder,allow_patterns=['config.json','generation_config.json','pytorch_model.bin'])
    assert sha(folder/'pytorch_model.bin')==EXPECTED,'Base model checksum mismatch'
    print('Pinned official base weights downloaded and verified.')
