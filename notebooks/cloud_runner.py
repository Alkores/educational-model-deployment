"""Educational runner: execute and export real notebooks INSIDE DataSphere, sequentially.
Requires nbclient/nbformat and the preinstalled python3 kernel; installs nothing.
No credentials or signed URLs are printed or included in exported notebooks.
"""
from pathlib import Path
from datetime import datetime, timezone
import os
import json
import hashlib
import re
import uuid
import platform
import requests
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

PROJECT = Path(os.environ.get('EDUCATIONAL_WORKDIR', '/project')).resolve()
CONFIG = Path(os.environ.get('EDUCATIONAL_RUNTIME_PATH', str(PROJECT/'educational_model_deployment_runtime.json')))
EXECUTOR = os.environ.get('EDUCATIONAL_EXECUTOR', 'nbclient inside Yandex DataSphere Dedicated CPU')
assert PROJECT.is_dir() and CONFIG.is_file(), 'Run inside the prepared DataSphere environment, not on the local PC.'
KernelSpecManager().get_kernel_spec('python3')  # Fail rather than install or silently change the toolchain.
runtime = json.loads(CONFIG.read_text())
SOURCE_BASE = 'https://storage.yandexcloud.net/'+runtime['bucket']+'/'+runtime['prefix'].strip('/')+'/'
RUN_ID = str(uuid.uuid4())
os.environ['EDUCATIONAL_EXECUTION_ID'] = RUN_ID
print('DataSphere educational rerun:', RUN_ID, 'Python', platform.python_version(), flush=True)

def upload_verified(path, key):
    body = path.read_bytes()
    try:
        result = requests.put(runtime['put_urls'][key], data=body, timeout=60)
    except requests.RequestException:
        raise RuntimeError('Upload transport failed for '+key+'; URL omitted.') from None
    if result.status_code != 200:
        raise RuntimeError('Upload failed for '+key+': HTTP '+str(result.status_code))
    check = requests.get(SOURCE_BASE+key, timeout=30)
    if check.status_code != 200 or check.content != body:
        raise RuntimeError('Export verification failed for '+key)
    print('VERIFIED executed notebook:', key, len(body), 'bytes', flush=True)

for n in (14, 15):
    source_key = f'pr{n}/source.ipynb'
    response = requests.get(SOURCE_BASE+source_key, timeout=30)
    response.raise_for_status()
    source_sha = hashlib.sha256(response.content).hexdigest()
    notebook = nbformat.reads(response.text, as_version=4)
    # All outputs and execution counts below are produced by nbclient's live kernel,
    # never reconstructed from summary.json or copied from an earlier experiment.
    client = NotebookClient(notebook, timeout=180, kernel_name='python3',
                            allow_errors=False, resources={'metadata': {'path': str(PROJECT)}})
    print('Executing practice', n, 'on this CPU VM...', flush=True)
    client.execute()
    summary_path = PROJECT/'educational_model_deployment'/f'pr{n}_summary.json'
    summary = json.loads(summary_path.read_text())
    assert summary['execution_id'] == RUN_ID, 'Stale result detected.'
    if n == 15:
        best = summary['best_model']
        top = max(row['f1_macro'] for row in summary['comparison'])
        tied = sorted(row['model'] for row in summary['comparison'] if abs(row['f1_macro']-top)<1e-12)
        conclusion = ('## Вывод по выполненному эксперименту\n\n'
                      f'Выбрана **{best}** по основной метрике macro-F1 = **{top:.6f}** '
                      'на общем стратифицированном holdout.\n\n'
                      f'Максимальный результат получили: **{", ".join(tied)}**. '
                      'При равенстве применяется заранее заданное алфавитное правило; '
                      'это не доказательство превосходства одной модели над другой.\n\n'
                      'Стандартизация обучалась только на train внутри Pipeline. '
                      'Выбор модели по этому holdout означает, что он не является '
                      'независимым финальным тестом после выбора. Малый набор и одно '
                      'разбиение ограничивают надёжность; для устойчивых выводов нужна '
                      'дополнительная валидация без подбора по уже просмотренной выборке.')
        for cell in notebook.cells:
            if 'results-conclusion' in cell.get('metadata',{}).get('tags',[]):
                cell.source = conclusion
                break
        else:
            notebook.cells.append(nbformat.v4.new_markdown_cell(conclusion))
    code_cells = [c for c in notebook.cells if c.cell_type=='code' and c.source.strip()]
    assert code_cells and all(isinstance(c.execution_count,int) and c.execution_count>0 and c.outputs for c in code_cells)
    assert all(o.output_type!='error' for c in code_cells for o in c.outputs)
    notebook.metadata['cloud_execution'] = {
        'execution_id': RUN_ID, 'executed_at_utc': datetime.now(timezone.utc).isoformat(),
        'project': 'lecture10', 'executor': EXECUTOR,
        'source_sha256': source_sha,
    }
    serialized = nbformat.writes(notebook)
    assert all(url not in serialized for url in runtime['put_urls'].values()), 'Secret URL found in export.'
    assert not re.search(r'X-Amz-Signature=[0-9a-f]{32}|X-Amz-Credential=|gh[pousr]_[A-Za-z0-9]{20,}', serialized, re.I), 'Credential pattern found in export.'
    export = PROJECT/f'educational_pr{n}_datasphere.executed.ipynb'
    export.write_text(serialized, encoding='utf-8')
    upload_verified(export, f'pr{n}/executed.ipynb')
CONFIG.unlink(missing_ok=True)
receipt = {'execution_id': RUN_ID, 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
           'executor': EXECUTOR, 'project': 'lecture10', 'python': platform.python_version(),
           'practices': [14,15], 'status': 'SUCCESS', 'real_kernel_outputs': True}
(PROJECT/'execution_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print('SUCCESS: both practices executed and exported with real outputs. Execution ID:', RUN_ID, flush=True)
print('Runtime working copy removed. Jobs releases its compute resources after this process exits.', flush=True)
