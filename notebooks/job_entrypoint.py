"""Educational DataSphere Jobs entrypoint. One CPU job, two sequential real notebooks.
Runtime working copy stays private. A 9-minute process deadline prevents runaway execution.
"""
from pathlib import Path
import os
import runpy
import shutil
import signal


def timeout(signum, frame):
    raise TimeoutError('Educational job exceeded its 540-second execution deadline.')


def main():
    here = Path(__file__).resolve().parent
    work = here/'work'
    work.mkdir(exist_ok=True)
    private = work/'educational_model_deployment_runtime.json'
    shutil.copyfile(here/'educational_model_deployment_runtime.json', private)
    os.environ['EDUCATIONAL_WORKDIR'] = str(work)
    os.environ['EDUCATIONAL_RUNTIME_PATH'] = str(private)
    os.environ['EDUCATIONAL_EXECUTOR'] = 'nbclient inside Yandex DataSphere Jobs CPU c1.4'
    os.environ['EDUCATIONAL_EXECUTION_ENVIRONMENT'] = 'Yandex DataSphere Jobs project lecture10 (c1.4 CPU)'
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(540)
    try:
        runpy.run_path(str(here/'cloud_runner.py'), run_name='__main__')
    finally:
        private.unlink(missing_ok=True)
        signal.alarm(0)


if __name__ == '__main__':
    main()
