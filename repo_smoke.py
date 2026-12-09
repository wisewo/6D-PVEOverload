"""Minimal test: run a checked-out GitHub file through ClearML Agent."""
import os
import socket
import subprocess
from pathlib import Path


def checkout_sha():
    script = Path(__file__).resolve()
    def git(*args):
        return subprocess.check_output(
            ['git', '-C', str(script.parent), *args], text=True, timeout=30
        ).strip()
    root = Path(git('rev-parse', '--show-toplevel')).resolve()
    git('ls-files', '--error-unmatch', '--', script.relative_to(root).as_posix())
    return git('rev-parse', 'HEAD')


if __name__ == '__main__':
    from clearml import Task
    task = Task.init(project_name='6D-PVEOverload/Experiments',
                     task_name='repo-smoke', task_type=Task.TaskTypes.testing,
                     reuse_last_task_id=False)
    sha = checkout_sha()
    print(f'REPO_SMOKE_PASS commit={sha} worker={os.getenv("CLEARML_WORKER_ID", socket.gethostname())}', flush=True)
    task.close()
