"""Faults at the file boundary: read the file another process would see."""
import json
import os
import subprocess
import sys

import pytest
from inference_labs import cli


def read(path):
    def invalid(token):
        raise ValueError(token)
    return json.loads(path.read_text(), parse_constant=invalid)


def test_interrupt_keeps_successful_repeat(tmp_path, monkeypatch):
    from inference_labs.trials import run_trials
    path = tmp_path / 'interrupt.json'
    calls = iter([0, 1, 2])

    def generate():
        i = next(calls)
        if i == 2:
            assert read(path)['cases'][0]['samples'] == [1]
            raise KeyboardInterrupt
        return i

    monkeypatch.setattr(cli, 'run', lambda _, out: run_trials(out, 'R', 'batch', 3, generate))
    assert cli.main(['04', '--inputs', 'unused', '--output', str(path)]) == 130
    saved = read(path)
    assert (saved['schema_version'], saved['status']) == (2, 'interrupted')
    assert saved['cases'][0]['samples'] == [1]
    assert saved['error']['condition'] == {'id': 'R', 'variant': 'batch'}
    assert (saved['error']['phase'], saved['error']['repeat']) == ('measurement', 2)


def test_killed_writer_and_competing_start(tmp_path):
    path = tmp_path / 'occupied.json'
    code = '''
import sys
from inference_labs import cli
from inference_labs.trials import run_trials
def one():
    i = next(calls)
    if i == 2:
        print('ready', flush=True)
        sys.stdin.read()
    return i
calls = iter(range(4))
cli.run = lambda _, out: run_trials(out, 'R', 'V', 3, one)
cli.main(['01', '--output', sys.argv[1]])
'''
    # A second process (this pytest runner) races for the occupied name.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    with subprocess.Popen([sys.executable, '-c', code, str(path)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, env=env) as child:
        try:
            assert child.stdout.readline().strip() == 'ready'
            with pytest.raises(SystemExit):
                cli.main(['01', '--output', str(path)])
        finally:
            child.kill()
            child.wait(timeout=10)
    saved = read(path)
    assert saved['status'] == 'running' and saved['cases'][0]['samples'] == [1]
    assert saved['progress']['repeat'] == 2


@pytest.mark.parametrize('invalid', [object(), float('nan')])
def test_unserializable_last_sample_does_not_destroy_prior_work(tmp_path, monkeypatch, invalid):
    from inference_labs.trials import run_trials
    path = tmp_path / 'invalid.json'
    values = iter([0, 1, invalid])
    monkeypatch.setattr(cli, 'run', lambda _, out: run_trials(out, 'R', 'V', 2, lambda: next(values)))
    with pytest.raises((ValueError, TypeError)):
        cli.main(['01', '--output', str(path)])
    saved = read(path)
    assert saved['status'] == 'failed'
    assert saved['cases'][0]['samples'] == [1]
    assert saved['error']['repeat'] == 2


def test_scalar_integer_contract():
    import torch
    from inference_labs.results import strict_int
    assert type(strict_int(torch.tensor(9), '04.accepted')) is int
    for bad in [False, torch.tensor([1]), torch.tensor(1.0), '1']:
        with pytest.raises((TypeError, ValueError), match='04.accepted'):
            strict_int(bad, '04.accepted')


def test_result_file_falls_back_when_hardlink_is_unsupported(tmp_path, monkeypatch):
    import errno
    from inference_labs.results import ResultFile

    def no_link(src, dst):
        raise OSError(errno.EPERM, 'hard links not permitted')

    monkeypatch.setattr(os, 'link', no_link)
    path = tmp_path / 'fallback.json'
    with ResultFile(path, {'cases': []}) as res:
        res.finish('completed')
    assert read(path)['status'] == 'completed'
    with pytest.raises(FileExistsError):
        ResultFile(path, {'cases': []})


def test_decode_inputs_are_validated_before_gpu_or_model_load(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'environment', lambda: pytest.fail('不应在无效输入前检查 GPU'))
    monkeypatch.setattr(cli, 'load_qwen', lambda *a, **kw: pytest.fail('不应在无效输入前加载模型'))
    bad_neg = tmp_path / 'neg.json'
    bad_neg.write_text(json.dumps([{'id': 'a', 'kind': 'qa', 'prompt': [-1, 2]}]))
    with pytest.raises(ValueError, match='非负整数'):
        cli.main(['04', '--inputs', str(bad_neg), '--output', str(tmp_path / 'out1.json')])
    bad_kinds = tmp_path / 'kinds.json'
    bad_kinds.write_text(json.dumps([{'id': 'a', 'kind': 'qa', 'prompt': 'hello world'}]))
    with pytest.raises(ValueError, match='三类输入'):
        cli.main(['05', '--inputs', str(bad_kinds), '--output', str(tmp_path / 'out2.json')])


def test_multi_gpu_driver_reports_single_line(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'Fake GPU')
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: '570.86.16\n570.86.16\n')
    assert cli.environment()['driver'] == '570.86.16'
