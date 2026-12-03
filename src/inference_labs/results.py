"""Single-file snapshots for one CLI invocation. Never measure disk I/O as model work."""

import json
import os
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

_current = ContextVar('inference_result', default=None)


def strict_int(value, field):
    """Only Python integers or zero-dimensional non-boolean integer tensors are IDs/counts."""
    if type(value) is int:
        return value
    import torch

    if isinstance(value, torch.Tensor) and value.ndim == 0 and not value.is_quantized:
        try:
            torch.iinfo(value.dtype)
        except TypeError:
            pass
        else:
            return int(value.item())
    raise ValueError(f'{field}: expected an integer or a scalar integer tensor, got {type(value).__name__}')


class ResultFile:
    def __init__(self, path, out):
        self.path = Path(path)
        self.out = out
        self.out.update(schema_version=2, status='running')
        self._write(first=True)

    def _write(self, *, first=False):
        # link publishes an already complete initial file and fails if another writer won.
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                prefix=f'.{self.path.name}.', delete=False) as temp:
            tmp_path = Path(temp.name)
            try:
                json.dump(self.out, temp, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                temp.flush()
                os.fsync(temp.fileno())
                if first:
                    try:
                        os.link(tmp_path, self.path)
                    except OSError as exc:
                        import errno
                        if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV):
                            raise
                        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
                        try:
                            os.write(fd, tmp_path.read_bytes())
                            os.fsync(fd)
                        finally:
                            os.close(fd)
                else:
                    os.replace(tmp_path, self.path)
            finally:
                tmp_path.unlink(missing_ok=True)

    def __enter__(self):
        self.token = _current.set(self)
        return self

    def __exit__(self, *exc_info):
        _current.reset(self.token)

    def finish(self, status, exc=None):
        terminal = {'status': status, 'finished_at': datetime.now(UTC).isoformat()}
        if exc is not None:
            terminal['error'] = {**self.out.get('progress', {}), 'type': type(exc).__name__, 'message': str(exc)}
        self.out.update(terminal)
        try:
            self._write()
        except (TypeError, ValueError, OverflowError):
            if exc is None:
                raise
            # Even a malformed return in the current trial must not erase usable samples.
            self.out = json.loads(self.path.read_text(encoding='utf-8'))
            self.out.update(terminal)
            self._write()


def checkpoint():
    current = _current.get()
    if current is not None:
        current._write()


def progress(**fields):
    current = _current.get()
    if current is not None:
        current.out['progress'] = fields
        current._write()


def service_samples(result, *, schema_version=2):
    """Yield (request id, sample) for one HTTP TPOT convention; never pool v1 with v2."""
    version = result.get('schema_version', 1)
    if version != schema_version or version not in (1, 2):
        raise ValueError(f'TPOT schema {version} cannot be pooled with schema {schema_version}')
    if (result['config']['topic'] != 'serve' or 'error' in result
            or (version == 2 and result.get('status') != 'completed')):
        raise ValueError('only completed service measurements can be summarized')
    if version == 1:
        repeats = result['config'].get('repeats')
        requests = result.get('requests', [])
        cases = result.get('cases', [])
        if (type(repeats) is not int or repeats < 1 or not requests
                or [row['id'] for row in requests] != [case['id'] for case in cases]
                or any(len(case.get('samples', [])) != repeats or 'error' in case for case in cases)):
            raise ValueError('incomplete legacy service run: check request IDs and repeat counts')
    for case in result['cases']:
        for sample in case['samples']:
            yield case['id'], sample
