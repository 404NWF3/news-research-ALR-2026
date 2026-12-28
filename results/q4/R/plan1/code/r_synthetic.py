"""Run Q4 §7.1 against a pinned CROWN copy, without any real inputs.

python -m pip install torch-geometric scikit-learn   # alongside PyTorch
python analysis/q4/r_synthetic.py --device cuda --out results/q4/R_audit
"""
import argparse
import ast
import contextlib
import importlib.metadata
import io
import json
import math
import pickle
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from r_runner import (COMMIT, METRICS, Trace, adapt, adapt_file, config_for,
                      pinned_workdir, save, sha, stage)


def environment(device):
    versions = dict(python=platform.python_version(), torch=torch.__version__,
                    cuda=torch.version.cuda, device=device,
                    gpu=torch.cuda.get_device_name() if device == 'cuda' else None)
    for package in ('torch_geometric', 'numpy', 'sklearn', 'torch_scatter',
                    'nltk', 'transformers', 'fastformer', 'torchtext'):
        status = subprocess.run([sys.executable, '-c', f'import {package}'],
                                capture_output=True, text=True, timeout=90)
        try:
            version = importlib.metadata.version('scikit-learn' if package == 'sklearn' else package)
        except importlib.metadata.PackageNotFoundError:
            version = None
        versions[package] = dict(version=version, imported=status.returncode == 0,
                                 error=status.stderr.strip().splitlines()[-1:] if status.returncode else [])
        if package in ('torch_geometric', 'numpy', 'sklearn'):
            status.check_returncode()
    return versions


def adapter_test():
    source = [b'1\tU1\ttime\t\tN1-1 N2-0\r\n', b'2\tU2\ttime\tA B\tD-0 A-1  \n',
              b'3\tU1\ttime\tA\tA-1 B-0\tkept\n', b'4\tU3\ttime\t\tB-0 A-1\t']
    path = Path('fixture.tsv')
    path.write_bytes(b''.join(source))
    adapt_file(path)
    out = path.read_bytes().splitlines()
    assert len(out) == len(source)
    for old, new in zip(source, out):
        assert len(new.split(b'\t')) == 6
        assert old.rstrip(b'\r\n').split(b'\t')[:5] == new.split(b'\t')[:5]
        assert new.split(b'\t')[-1] == (b'kept' if old.startswith(b'3') else b'')
        assert adapt(new) == new + b'\n'
    for bad in (b'a\tb\tc\td', b'a\tb\tc\td\te\tf\tg'):
        try:
            adapt(bad)
        except ValueError:
            continue
        raise AssertionError('Malformed record accepted')
    return dict(records=len(out), byte_exact_first_five=True, rejected_widths=[4, 7])


def inspect_code():
    """The shared CROWN encoder accepts but never reads either entity tensor."""
    def cls(path, name):
        tree = ast.parse(Path(path).read_text())
        return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    crown = cls('newsEncoders.py', 'CROWN')
    forward = next(n for n in crown.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    assert {'content_entity', 'title_entity'} <= {a.arg for a in forward.args.args}
    assert not any(isinstance(n, ast.Name) and n.id.endswith('_entity') for n in ast.walk(forward))
    for node in (crown, cls('newsEncoders.py', 'NewsEncoder'), cls('userEncoders.py', 'UserEncoder'),
                 cls('userEncoders.py', 'ATT'), cls('userEncoders.py', 'CROWN'), cls('model.py', 'Model')):
        assert not any(isinstance(n, ast.Constant) and isinstance(n.value, str)
                       and ('entity_embedding' in n.value or 'context_embedding' in n.value)
                       for n in ast.walk(node))
    return dict(
        entity='Both paths pass entity IDs to newsEncoders.CROWN.forward but never read them or load vector caches.',
        graph='GraphSAGE uses all B x 50 edges including padding. Source slots 0..B-1 have no +50 offset.',
        hybrid='Candidates query the first 50 propagated slots. All slots enter the softmax.',
        ATT='History attention is independent of the query. The pooled vector is broadcast.',
        supervision='Shared news encoder is called on candidates then history. The second weighted loss survives.',
        split='prepare_dataset.py:86-150 shuffles lines and indices, then samples 95% with a fixed split seed.',
        sampling='dataset.py:23-46 cycles 1-4 negatives and samples four distinct indices above that.',
        vocabulary='corpus.py:67-100 counts non-training words already in the dictionary; numbers map to <NUM>.',
        selection='trainer.py uses >= for validation AUC. The last tied best checkpoint wins.',
        automatic_test='main.py:73-83 calls test immediately after training. Synthetic tests never invoke main.py.')


def fixture():
    rng = np.random.default_rng(70)
    n, b, k = 80, 19, 7
    mask = np.arange(50) < np.array([0, 1, 5, 50, 6, 49, 4, 2, 12, 9, 10, 3, 20, 39, 4, 8, 0, 50, 2])[:, None]
    history = (rng.integers(1, n, (b, 50)) * mask).tolist()
    data = SimpleNamespace(negative_sample_num=4, news_category=rng.integers(0, k, n),
                           news_subCategory=rng.integers(0, 11, n), test_indices=[0]*7+[1]*12)
    data.news_category[0] = data.news_subCategory[0] = 0
    for name, width in (('title', 32), ('abstract', 128)):
        tokens = rng.integers(1, 100, (n, width))
        tokens[0] = 0
        tokens[:, -3:] = 0
        setattr(data, 'news_' + name + '_text', tokens)
        setattr(data, 'news_' + name + '_mask', tokens != 0)
        setattr(data, 'news_' + name + '_entity', np.zeros_like(tokens))
    for split in ('train', 'test'):
        setattr(data, split + '_user_history_graph', np.zeros((b, 50+k, 50+k), np.float32))
        setattr(data, split + '_user_history_category_mask', np.zeros((b, k+1), bool))
        setattr(data, split + '_user_history_category_indices', np.zeros((b, 50), np.int64))
    data.train_behaviors = [[i, history[i], mask[i], 1, list(range(2, 3+i%7)), i] for i in range(b)]
    data.test_behaviors = [[i, history[i], mask[i], i+1, i] for i in range(b)]
    return data


def no_workers(dataset, **kwargs):
    return DataLoader(dataset, **dict(kwargs, num_workers=0, pin_memory=False))


def check_train(model, data):
    """Interrupt the actual author training loop at loss observation, before backward."""
    import trainer
    from dataset import Train_Dataset
    class Observed(Exception):
        pass
    hook = model._record_loss
    def observe(*args):
        hook(*args)
        raise Observed
    model._record_loss = observe
    trainer_obj = trainer.Trainer.__new__(trainer.Trainer)
    trainer_obj.model, trainer_obj.batch_size, trainer_obj.epoch = model, 16, 1
    trainer_obj.loss = trainer_obj.negative_log_softmax
    with patch.object(trainer, 'DataLoader', no_workers), patch.object(trainer, 'tqdm', lambda x: x):
        for part in (data.train_behaviors[:16], data.train_behaviors[16:]):
            ds = Train_Dataset(SimpleNamespace(**dict(vars(data), train_behaviors=part)))
            ds.negative_sampling()
            for sample, row in zip(ds.train_samples, part):
                neg = row[4]
                assert sample[0] == row[3] and len(sample) == 5
                if len(neg) <= 4:
                    assert sample[1:] == [neg[i % len(neg)] for i in range(4)]
                else:
                    assert len(set(sample[1:])) == 4 and set(sample[1:]) <= set(neg)
            trainer_obj.train_dataset = ds
            try:
                trainer_obj.train()
            except Observed:
                continue
            raise AssertionError('Trainer did not invoke the loss probe')
    model._record_loss = hook


LABELS = [[0, 1, 1, 0, 0, 0, 1], [0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0]]


def independent(y, scores):
    ranks = [1 + sum(v > s or (v == s and j < i) for j, v in enumerate(scores))
             for i, s in enumerate(scores)]
    clicked = [r for r, value in zip(ranks, y) if value]
    other = [r for r, value in zip(ranks, y) if not value]
    auc = sum(a < b for a in clicked for b in other) / (len(clicked) * len(other))
    mrr = np.mean([1 / r for r in clicked])
    def ndcg(k):
        return sum(1 / math.log2(r+1) for r in clicked if r <= k) / sum(
            1 / math.log2(r+1) for r in range(1, min(k, len(clicked))+1))
    return ranks, [auc, mrr, ndcg(5), ndcg(10)]


def check_eval(model, data):
    import util
    raw = []
    def capture(module, args, result):
        raw.extend(result.flatten().tolist())
    handle = model.register_forward_hook(capture)
    with patch.object(util, 'DataLoader', no_workers):
        metrics = util.compute_scores(model, data, 16, 'test', 'pred.txt', 'mind')
    handle.remove()
    expected = []
    ranks = []
    for i, (y, line) in enumerate(zip(LABELS, Path('pred.txt').read_text().splitlines(), strict=True)):
        result, values = independent(y, raw[:7] if i == 0 else raw[7:])
        assert line.split()[0] == str(i + 1) and json.loads(line.split()[1]) == result
        expected.append(values)
        ranks.append(result)
    assert len(raw) == 19
    np.testing.assert_allclose(metrics, np.mean(expected, axis=0), atol=1e-10, rtol=1e-10)
    return raw, dict(rank=ranks, metrics=dict(zip(METRICS, map(float, metrics))))


class Tied(torch.nn.Module):
    def forward(self, *args):
        return (args[0] % 3).float().unsqueeze(1)


@torch.no_grad()
def run_tests(work, out, device):
    from model import Model
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)
    report = dict(adapter=adapter_test(), source_review=inspect_code(), encoders={})
    print('PASS | 5/6 columns, empty history, trailing spaces, malformed widths and static source checks')
    Path('test/ref').mkdir(parents=True)
    Path('test/ref/truth-mind.txt').write_text('\n'.join(
        f'{i} ' + json.dumps(labels, separators=(',', ':')) for i, labels in enumerate(LABELS, 1)))
    report['author_stable_ties'] = check_eval(Tied(), fixture())[1]
    print('PASS | author stable ties, ranks, AUC, mean reciprocal clicked ranks and both nDCGs')
    with open('word_embedding-3-300-MIND-32-128-mind.pkl', 'wb') as fh:
        pickle.dump(torch.randn(100, 300), fh)
    log = out / 'runtime.jsonl'
    log.write_text('')
    for encoder in ('ATT', 'CROWN'):
        config = config_for(encoder, 0, synthetic=True)
        config.category_num, config.subCategory_num, config.vocabulary_size = 7, 11, 100
        data = fixture()
        for value in (0, 1):
            for name in ('entity', 'context'):
                with open(name + '_embedding-mind.pkl', 'wb') as fh:
                    pickle.dump(torch.full((2, 100), float(value)), fh)
            model = Model(config).to(device)
            if not value:
                model.initialize()
                trace = Trace(model, log)
                check_train(model, data)
                scores, ranking = check_eval(model, data)
                weights = model.state_dict()
                assert [r['scores'] for r in trace.rows] == [[16, 5], [3, 5], [16, 1], [3, 1]]
                assert all(('graph' in r) == (encoder == 'CROWN') for r in trace.rows)
            else:
                model.load_state_dict(weights)
                data.news_title_entity.fill(1)
                data.news_abstract_entity.fill(1)
                changed = check_eval(model, data)[0]
        max_delta = float(np.max(np.abs(np.subtract(changed, scores))))
        assert max_delta <= 1e-5, max_delta
        report['encoders'][encoder] = dict(config=config.attribute_dict, traces=trace.rows,
            entity_context_max_abs_delta=max_delta, synthetic_rank_check=ranking)
        print(f'PASS | {encoder}: B=16 and tail B=3, train C=5, eval C=1, history CE added once, entity change {max_delta:g}')
    print('PASS | GraphSAGE edge ranges, all 50 target slots, no source offset, complete Cartesian products')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Git clone containing the pinned object')
    parser.add_argument('--out', type=Path, default=Path('results/q4/R_audit'))
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not __debug__:
        raise RuntimeError('Please run with assertions enabled')
    if args.device == 'cuda':
        assert torch.cuda.is_available()
    log = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(log):
        work = Path(tmp)
        provenance = stage(work, args.source, bypass=True)
        for name in ('source.json', 'crown.patch'):
            shutil.copyfile(work / name, out / name)
        versions = environment(args.device)
        print('Synthetic only | commit', COMMIT, '| torch', versions['torch'], '| device', args.device)
        # Optional CPU development mode redirects only the assembler's explicit .cuda() transfers.
        context = contextlib.nullcontext() if args.device == 'cuda' else patch.object(
            torch.Tensor, 'cuda', lambda x, *a, **kw: x)
        with pinned_workdir(work), context:
            report = run_tests(work, out, args.device)
    report.update(status='passed', synthetic_only=True, real_data_accessed=False, optimizer_steps=0,
                  commit=COMMIT, provenance=provenance, environment=versions,
                  upstream_readme=dict(python='3.10.16', torch='2.0.1', torchtext='0.15.2'),
                  synthetic_inputs='Seeded random word embeddings, 7 categories, 11 subcategories. No user records.',
                  adapter_files={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name('r_runner.py'))},
                  trace_sha256=sha(out / 'runtime.jsonl'))
    save(out / 'audit_report.json', report)
    (out / 'r_synthetic_test_report.txt').write_text(log.getvalue())
    print(log.getvalue(), end='')


if __name__ == '__main__':
    main()
