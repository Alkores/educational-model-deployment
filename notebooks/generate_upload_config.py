"""Educational helper: create PRIVATE, one-hour PUT capabilities via the official yc CLI.
No credentials or signed URLs are printed. Never publish the generated runtime JSON.
"""
import argparse
import json
from pathlib import Path
import subprocess

NAMES=['pr14/model.joblib','pr14/summary.json','pr15/comparison.csv','pr15/quality.png','pr15/fit_time.png','pr15/best_model.joblib','pr15/summary.json','pr14/executed.ipynb','pr15/executed.ipynb']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bucket',required=True)
    p.add_argument('--prefix',default='educational-model-deployment/course')
    p.add_argument('--out',type=Path,default=Path('educational_model_deployment_runtime.json'))
    a=p.parse_args()
    if a.out.name!='educational_model_deployment_runtime.json': p.error('Use the gitignored runtime filename educational_model_deployment_runtime.json.')
    prefix=a.prefix.strip('/')
    if not prefix: p.error('A nonempty project-specific prefix is required.')
    result={'bucket':a.bucket,'prefix':prefix,'put_urls':{}}
    for name in NAMES:
        r=subprocess.run(['yc','storage','s3','presign','s3://'+a.bucket+'/'+prefix+'/'+name,'--http-method','PUT','--expires-in','3600'],capture_output=True,text=True)
        if r.returncode: raise RuntimeError('yc signing failed; check CLI authentication and bucket permissions. No signed values printed.')
        url=r.stdout.strip()
        if not url.startswith('https://'): raise RuntimeError('yc returned an unexpected result; no runtime file written.')
        result['put_urls'][name]=url
    a.out.write_text(json.dumps(result),encoding='utf-8')
    print('Private runtime JSON created. Upload it only to your own DataSphere project, run both notebooks, then delete it. URLs expire in one hour. Do not commit or publish the file.')

if __name__=='__main__': main()
