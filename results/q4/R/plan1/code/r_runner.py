"""Isolated CROWN adapter. Phase 1 uses only the helpers via r_synthetic.py.

Future real runs (ONLY after the course evaluation and separate approval):
    python r_runner.py prepare --after-course-lock --data DATA --work NEW_DIR
    python r_runner.py fit --after-course-lock --work NEW_DIR --seed 0 --encoder ATT
Repeat fit for ATT and CROWN with seeds 0..4. Requires CUDA and a working
torchtext GloVe installation for prepare. --wikidata may specify wikidata-graph.tsv.
Each fit invokes the author's train and automatic test calls. Never share a
working directory with Route X or run prepare twice in the same directory.
"""
import argparse
import contextlib
import csv
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

import torch

REMOTE = 'https://github.com/seongeunryu/crown-www25.git'
COMMIT = 'd50aa15c4df65012d9ae9a265d5b13a75cc2b5d7'
PAPER = Path(__file__).resolve().with_name('paper.json')
EXPECTED = dict(batch_size=16, lr=0.00005, early_stopping_epoch=5)
METRICS = ('auc', 'mrr', 'ndcg5', 'ndcg10')


def sha(path):
    with Path(path).open('rb') as fh:
        digest = hashlib.sha256()
        for block in iter(lambda: fh.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def adapt(line):
    """Preserve every field byte other than line endings, including trailing spaces."""
    row = line.rstrip(b'\r\n')
    n = row.count(b'\t') + 1
    if n not in (5, 6):
        raise ValueError(f'expected 5 or 6 fields, received {n}')
    return row + (b'\t' if n == 5 else b'') + b'\n'


def adapt_file(path):
    tmp = path.with_suffix('.adapted')
    with path.open('rb') as src, tmp.open('xb') as dst:
        for row in src:
            result = adapt(row)
            assert result.split(b'\t')[:5] == row.rstrip(b'\r\n').split(b'\t')[:5]
            dst.write(result)
    tmp.replace(path)


def patch(name, text, bypass):
    """Never edit the original checkout. Keep a complete unified diff in the run."""
    if name in ('newsEncoders.py', 'userEncoders.py'):
        # No call on the CROWN news / ATT or CROWN user paths.
        text = ''.join(line for line in text.splitlines(True) if not line.startswith((
            'from fastformer ', 'from transformers ', 'from torch_scatter ',
            'from sklearn.manifold ', 'import matplotlib.pyplot ')))
    if name == 'corpus.py':
        text = text.replace('from torchtext.vocab import GloVe\n', '').replace(
            '# 4. Glove word embedding', '# 4. Glove word embedding\n            from torchtext.vocab import GloVe')
        text = text.replace('from nltk.tokenize import word_tokenize\n', '').replace(
            'pat = re.compile', 'def word_tokenize(s):\n    from nltk.tokenize import word_tokenize as tokenize\n    return tokenize(s)\n\npat = re.compile')
        if bypass:
            # Preserve entity IDs, offsets, padded tensor shapes and cache filenames.
            start = text.index('                for prefix in [', text.index('context_embedding_vectors = torch.zeros'))
            end = text.index('                with open(entity_file,', start)
            assert text[start:end].count('_embedding.vec') == 2
            text = text[:start] + '                # Unused entity and context vectors remain zero.\n' + text[end:]
    if name == 'config.py' and bypass:
        for split in ('train', 'dev', 'test'):
            text = text.replace(
                f", self.{split}_root + '/entity_embedding.vec', self.{split}_root + '/context_embedding.vec'", '')
    if name == 'trainer.py':
        # The scheduler is never stepped in this branch. Modern Torch removed verbose.
        text = text.replace('patience=3, verbose=True)', 'patience=3)')
        hook = '                epoch_loss += float(loss) * user_ID.size(0)'
        assert text.count(hook) == 1
        text = text.replace(hook, "                if hasattr(model, '_record_loss'):\n"
                            "                    model._record_loss(logits, news_auxiliary_loss, loss)\n" + hook)
    return text


def stage(work, source, bypass):
    """Read files from the pinned Git object, ignoring any uncommitted worktree."""
    code = work / 'crown'
    code.mkdir(parents=True, exist_ok=False)
    diff, hashes = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        if source is None:
            source = Path(tmp) / 'upstream'
            subprocess.run(['git', 'clone', '-q', '--no-checkout', REMOTE, str(source)], check=True)
        def git(*argv):
            return subprocess.check_output(['git', '-C', str(source), *argv])
        assert git('rev-parse', COMMIT + '^{commit}').decode().strip() == COMMIT
        for name in git('ls-tree', '--name-only', COMMIT).decode().splitlines():
            if name.endswith('.py') or name in ('README.md', 'LICENSE'):
                blob = git('show', COMMIT + ':' + name)
                hashes[name] = hashlib.sha256(blob).hexdigest()
                before = blob.decode()
                after = patch(name, before, bypass)
                (code / name).write_text(after)
                diff.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                                 'a/' + name, 'b/' + name))
    assert json.loads(PAPER.read_text()) == EXPECTED
    shutil.copyfile(PAPER, code / 'paper.json')
    (work / 'crown.patch').write_text(''.join(diff))
    info = dict(remote=REMOTE, commit=COMMIT, entity_context_bypass=bypass,
                upstream_sha256=hashes, patch_sha256=sha(work / 'crown.patch'),
                staged_sha256={f.name: sha(f) for f in sorted(code.iterdir())})
    save(work / 'source.json', info)
    return info


@contextlib.contextmanager
def pinned_workdir(work):
    """Run in a fresh interpreter. Avoid data access when importing Config."""
    here = Path.cwd()
    code = work / 'crown'
    meta = json.loads((work / 'source.json').read_text())
    assert meta['commit'] == COMMIT
    assert all(sha(code / name) == h for name, h in meta['staged_sha256'].items())
    sys.path.insert(0, str(code))
    os.chdir(code)
    try:
        yield
    finally:
        os.chdir(here)
        sys.path.pop(0)


def config_for(encoder, seed, synthetic=False):
    from config import Config
    old = sys.argv
    sys.argv = ['main.py', '--mode', 'train', '--dataset', 'mind', '--world_size', '1',
                '--news_encoder', 'CROWN', '--user_encoder', encoder,
                '--config_file', 'paper.json', '--dev_criterion', 'auc', '--seed', str(seed)]
    try:
        if synthetic:
            config = Config.__new__(Config)
            with contextlib.redirect_stdout(io.StringIO()):
                config.parse_argument()  # No preliminary_setup, truth generation or CUDA setup.
        else:
            config = Config()
    finally:
        sys.argv = old
    expected = dict(EXPECTED, seed=seed, user_encoder=encoder, news_encoder='CROWN',
                    epoch=16, dev_criterion='auc', world_size=1, dropout_rate=0.2, alpha=0.3,
                    max_history_num=50, negative_sample_num=4, gradient_clip_norm=4, weight_decay=0)
    assert all(getattr(config, key) == value for key, value in expected.items())
    return config


class Trace:
    """Observe the first full and tail forward of each shape without retaining a graph."""
    def __init__(self, model, path):
        self.path, self.rows, self.seen = path, [], set()
        self.row = None
        model.register_forward_pre_hook(self.start)
        model.news_encoder.category_predictor.fc.register_forward_hook(self.category_head)
        model.news_encoder.register_forward_hook(self.news)
        model.user_encoder.register_forward_hook(self.user)
        if hasattr(model.user_encoder, 'graph_sage'):
            model.user_encoder.graph_sage.register_forward_hook(self.graph)
        model.register_forward_hook(self.finish)
        model._record_loss = self.trainer

    def start(self, module, args):
        self.row = None
        b, c = args[13].shape
        key = (module.training, b, c)
        if key in self.seen:
            return
        self.seen.add(key)
        self.row = dict(model=module.model_name, training=module.training, B=b, C=c,
                        valid_history_lengths=args[9].sum(1).tolist(), news_calls=[])
        assert args[9].shape == (b, 50) and c == (5 if module.training else 1)

    def category_head(self, module, args, logits):
        if self.row is not None:
            self.category_logits = logits.detach()

    def news(self, module, args, output):
        if self.row is None:
            return
        site = 'history' if self.row['news_calls'] else 'candidate'
        b, l = self.row['B'], 50 if site == 'history' else self.row['C']
        assert output.shape == (b, l, 900) and self.category_logits.shape == (b*l, module.category_num)
        raw = torch.nn.functional.cross_entropy(self.category_logits, args[6].reshape(-1).long())
        weighted = module.auxiliary_loss.detach()
        torch.testing.assert_close(weighted, 0.3 * raw, atol=2e-6, rtol=1e-6)
        self.row['news_calls'].append(dict(site=site, output=list(output.shape),
                                      category_logits=list(self.category_logits.shape),
                                      L_cat=float(raw), weighted=float(weighted)))
        self.category_logits = None

    def graph(self, module, args, output):
        if self.row is None:
            return
        x, edges = args
        b = self.row['B']
        assert x.shape == output.shape == (b, 66, 900)
        assert edges.shape == (2, b*50)
        expected = torch.cartesian_prod(torch.arange(b), torch.arange(50)).T
        assert torch.equal(edges.cpu(), expected) and int(edges.max()) < x.size(1)
        self.row['graph'] = dict(input=list(x.shape), output=list(output.shape),
                                 edge_index=list(edges.shape), source_range=[int(edges[0].min()), int(edges[0].max())],
                                 target_range=[int(edges[1].min()), int(edges[1].max())])

    def user(self, module, args, output):
        if self.row is not None:
            assert output.shape == (self.row['B'], self.row['C'], 900)
            self.row['user_output'] = list(output.shape)

    def finish(self, model, args, output):
        if self.row is None:
            return
        assert len(self.row['news_calls']) == 2 and model.user_encoder.auxiliary_loss is None
        assert output.shape == (self.row['B'], self.row['C']) and torch.isfinite(output).all()
        self.row.update(scores=list(output.shape))
        if not model.training:
            self.flush()

    def trainer(self, logits, auxiliary, total):
        if self.row is None:
            return
        primary = torch.nn.functional.cross_entropy(logits.detach(),
                    torch.zeros(logits.size(0), dtype=torch.long, device=logits.device))
        assert float(auxiliary.detach()) == self.row['news_calls'][1]['weighted']
        torch.testing.assert_close(total.detach(), primary + auxiliary.detach(), atol=1e-5, rtol=1e-6)
        self.row['trainer'] = dict(primary=float(primary), auxiliary=float(auxiliary.detach()),
                                   shape=list(auxiliary.shape), total=float(total.detach()),
                                   source='history', additions=1)
        self.flush()

    def flush(self):
        with self.path.open('a') as log:
            log.write(json.dumps(self.row, allow_nan=False) + '\n')
        self.rows.append(self.row)
        self.row = None


def verify_splits(root, work):
    """Map each author line number to its original package and impression."""
    def rows(path):
        with path.open('rb') as source:
            for row in source:
                if row.strip():
                    yield row.rstrip(b'\r\n')

    remaining = {}
    for source in ('train', 'dev'):
        for n, row in enumerate(rows(root / 'download' / source / 'behaviors.tsv'), 1):
            key = source, row.partition(b'\t')[0].decode()
            assert key not in remaining
            remaining[key] = (n, hashlib.sha256(row).digest())
    counts = {}
    with (work / 'split_keys.csv').open('x', newline='') as mapping:
        writer = csv.writer(mapping)
        writer.writerow(['split', 'author_row', 'source', 'impression_id', 'source_row'])
        for mode in ('train', 'dev', 'test'):
            source = 'dev' if mode == 'test' else 'train'
            path = root / mode / 'behaviors.tsv'
            counts[mode] = 0
            for i, row in enumerate(rows(path), 1):
                key = source, row.partition(b'\t')[0].decode()
                n, digest = remaining.pop(key)
                assert hashlib.sha256(row).digest() == digest
                if mode == 'test':
                    assert n == i
                writer.writerow([mode, i, *key, n])
                counts[mode] = i
            adapt_file(path)
    assert not remaining and counts['train'] == 149116 and counts['dev'] == 7849
    return counts


def prepare(args):
    work, data = args.work, args.data.resolve()
    wiki = args.wikidata or data / 'wikidata-graph.tsv'
    if args.wikidata and not wiki.is_file():
        raise FileNotFoundError(wiki)
    work.mkdir(exist_ok=False, parents=True)
    stage(work, args.source, bypass=not wiki.is_file())
    root = work / 'MIND-small'
    for source in ('train', 'dev'):
        target = root / 'download' / source
        target.mkdir(parents=True)
        names = ['news.tsv', 'behaviors.tsv']
        if wiki.is_file():
            names.append('entity_embedding.vec')
        for name in names:
            shutil.copyfile(data / ('MINDsmall_' + source) / name, target / name)
            (target / name).chmod(0o444)
    if wiki.is_file():
        target = root / 'download' / 'wikidata-graph'
        target.mkdir()
        shutil.copyfile(wiki, target / 'wikidata-graph.tsv')
    with pinned_workdir(work):
        import prepare_dataset
        from corpus import Corpus
        random.seed(0)
        prepare_dataset.preprocess_MIND_small()
        counts = verify_splits(root, work)
        if wiki.is_file():
            prepare_dataset.generate_knowledge_entity_embedding('small')
        config = config_for('ATT', 0)
        Corpus.preprocess(config)
        files = [p for p in root.rglob('*') if p.is_file()] + [work / 'split_keys.csv']
        for pattern in ('*.json', '*.pkl', '*.pkl.gz', '*/ref/truth-mind.txt'):
            files.extend((work / 'crown').glob(pattern))
        save(work / 'prepared.json', dict(counts=counts, split_seed=0, cache_seed=0,
            sha256={str(p.relative_to(work)): sha(p) for p in sorted(files)}))


def fit(args):
    work = args.work
    prepared = json.loads((work / 'prepared.json').read_text())
    assert all(sha(work / key) == h for key, h in prepared['sha256'].items())
    run = work / args.encoder / str(args.seed)
    run.mkdir(parents=True, exist_ok=False)
    with pinned_workdir(work):
        import main
        from corpus import Corpus
        from model import Model
        from trainer import Trainer
        from util import get_run_index
        start = time.monotonic()
        config = config_for(args.encoder, args.seed)
        data = Corpus(config)
        count = len(data.train_behaviors)
        data.train_behaviors = [row for row in data.train_behaviors if row[4]]
        save(run / 'config.json', dict(effective=config.attribute_dict,
             skipped_positive_rows_without_negatives=count-len(data.train_behaviors),
             prepared_sha256=sha(work / 'prepared.json')))
        model = Model(config)
        model.initialize()
        Trace(model, run / 'train_dev.jsonl')
        config.run_index = get_run_index(config.result_dir)
        trainer = Trainer(model, config, data, config.run_index)
        trainer.train()
        trajectory = {k: getattr(trainer, k + '_results') for k in METRICS}
        epoch = trainer.best_dev_epoch
        name = model.model_name
        config.test_model_path = str(Path(trainer.best_model_dir) / name)
        del trainer, model
        torch.cuda.empty_cache()
        save(run / 'trajectory.json', dict(validation=trajectory, best_epoch=epoch,
             checkpoint=config.test_model_path, checkpoint_sha256=sha(config.test_model_path)))
        def traced_model(cfg):
            m = Model(cfg)
            Trace(m, run / 'test.jsonl')
            return m
        main.Model = traced_model
        main.test(config, data)
        line = (Path(config.result_dir) / f'#{config.run_index}-test').read_text()
        save(run / 'test.json', dict(metrics=dict(zip(METRICS, map(float, line.split()[1:]), strict=True)),
             seconds=time.monotonic()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for action in (prepare, fit):
        cli = sub.add_parser(action.__name__)
        cli.set_defaults(run=action)
        cli.add_argument('--work', type=Path, required=True)
        cli.add_argument('--after-course-lock', action='store_true', required=True)
        if action == prepare:
            cli.add_argument('--source', type=Path)
            cli.add_argument('--data', type=Path, required=True)
            cli.add_argument('--wikidata', type=Path)
        else:
            cli.add_argument('--seed', type=int, choices=range(5), required=True)
            cli.add_argument('--encoder', choices=['ATT', 'CROWN'], required=True)
    opts = parser.parse_args()
    opts.work = opts.work.resolve()
    if not torch.cuda.is_available():
        raise RuntimeError('A Colab GPU session is required')
    opts.run(opts)
