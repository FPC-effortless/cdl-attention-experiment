"""Reconstruct the exact original tape; no model fit or held-out optimization."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time

ROOT=Path(__file__).resolve().parent
URL='https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-train.txt?download=true'
EXPECTED_TAPE='6f77f51e4a9f1bbfe1a9ee43c57af97ad5e7f3a819a2ed324510f5ce63894915'
EXPECTED_MANIFEST='cc686a89e123bd8c6e0f6ddb0b6efab64655a1e2f35909d14f328c4dc10106e0'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    start=time.time()
    status={'phase':'packing','training_started':False,'source_url':URL,'start_unix':start,
            'tokenizers':'0.21.4','tokenizer_threads':4,'expected_tape_sha256':EXPECTED_TAPE}
    def record():
        (ROOT/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    record()
    env=os.environ.copy();env.update(TOKENIZERS_PARALLELISM='true',RAYON_NUM_THREADS='4')
    try:
        with (ROOT/'download.log').open('w') as err, (ROOT/'pack.log').open('w') as log:
            downloader=subprocess.Popen(['curl','-fLsS','--retry','2','--max-time','1200',URL],stdout=subprocess.PIPE,stderr=err)
            try:
                result=subprocess.run([sys.executable,'-u',str(ROOT/'source/packer/pack.py'),
                    '--valid',str(ROOT/'valid.txt'),'--dest',str(ROOT/'packed')],
                    stdin=downloader.stdout,stdout=log,stderr=subprocess.STDOUT,env=env)
            finally:
                downloader.stdout.close()
                download_code=downloader.wait(timeout=30)
            if result.returncode!=0 or download_code!=0:
                raise RuntimeError(f'Packing or transport failure: pack={result.returncode}, download={download_code}')
        tape=ROOT/'packed/stream.u16';manifest=ROOT/'packed/manifest.json'
        assert tape.stat().st_size==924588878
        assert sha(tape)==EXPECTED_TAPE
        assert sha(manifest)==EXPECTED_MANIFEST
        m=json.loads(manifest.read_text())
        assert sha(ROOT/'packed/dev.npy')==m['dev_sha256']
        assert sha(ROOT/'packed/final.npy')==m['final_sha256']
        status.update(phase='complete',training_started=False,seconds=time.time()-start,
            tape_path=str(tape),tape_bytes=tape.stat().st_size,tape_sha256=EXPECTED_TAPE,
            manifest_sha256=EXPECTED_MANIFEST,supervised_targets=m['supervised_targets'],
            dev_sha256=m['dev_sha256'],final_sha256=m['final_sha256'])
    except BaseException as error:
        status.update(phase='failed',error=repr(error),seconds=time.time()-start)
        record();raise
    record();print(json.dumps(status,indent=2),flush=True)

if __name__=='__main__':main()
