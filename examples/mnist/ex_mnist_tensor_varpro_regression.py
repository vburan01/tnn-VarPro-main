"""Train the MNIST tensor autoencoder using full-batch VarPro or joint Adam.

Run from the repository root with the existing tnn package. For example,

    python -m examples.mnist.ex_mnist_tensor_varpro_regression --data data \
        --out runs/comparison --methods joint full --sizes 1000 5000 10000 20000 50000

Each file prefix is exclusive to a single run. The baseline and the warm-up
use batches of 32. Each subsequent VarPro epoch makes one full-gradient step.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn.functional import mse_loss

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tnn.layers import Permute, View
from tnn.networks import tFullyConnected
from tnn.tensor_utils import dct_matrix, modek_product
from tnn.training.autoencoder_trainers import AutoencoderWrapper, tensor_least_squares_tproduct
from tnn.utils import seed_everything


SIZES = [1000, 5000, 10000, 20000, 50000]
BATCH = 32


def images(root: Path, train: bool) -> torch.Tensor:
    """Read canonical MNIST image files, with or without gzip compression."""
    prefix = 'train' if train else 't10k'
    names = [prefix + '-images-idx3-ubyte.gz', prefix + '-images-idx3-ubyte',
             'train-mnist.gz' if train else 'test-mnist.gz']
    paths = [folder / name for folder in (root, root / 'MNIST' / 'raw') for name in names]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f'Expected MNIST images under {root} or {root}/MNIST/raw')
    data = path.read_bytes()
    if path.suffix == '.gz':
        expected = ('f68b3c2dcbeaaa9fbdd348bbdeb94873' if train
                    else '9fb629c4189551a2d022fa330f9573f3')
        if hashlib.md5(data).hexdigest() != expected:
            raise ValueError('MNIST image checksum failed')
        data = gzip.decompress(data)
    raw_md5 = '6bbc9ace898e44ae57da46a324031adb' if train else '2646ac647ad5339dbf082846283269ea'
    if hashlib.md5(data).hexdigest() != raw_md5:
        raise ValueError(f'Unexpected MNIST IDX contents for {path}')
    return torch.frombuffer(bytearray(data), dtype=torch.uint8, offset=16).reshape(-1, 1, 28, 28)


def normalize(x):
    return x.float().div_(255).sub_(0.1307).div_(0.3081)


def build(M):
    encoder = nn.Sequential(
        View((-1, 28, 28)), Permute((1, 0, 2)),
        tFullyConnected((28, 20, 10), 28, M, activation=nn.Tanh(), bias=True),
    )
    decoder = nn.Sequential(
        tFullyConnected((10, 20, 28), 28, M, activation=nn.Tanh(),
                        last_activation=None, bias=True),
        Permute((1, 0, 2)), View((-1, 1, 28, 28)),
    )
    net = AutoencoderWrapper(encoder, decoder)
    assert sum(p.numel() for p in net.parameters()) == 44744
    return net


def prepare(data, seed, n):
    """A seed determines both the non-overlapping split and initialization."""
    if not 1 <= n <= 50000:
        raise ValueError('Training and validation must be disjoint and nonempty')
    seed_everything(seed)
    raw = images(data, True)
    idx = torch.randperm(len(raw))
    x = normalize(raw[idx[:n]])
    val = normalize(raw[idx[-10000:]])
    test = normalize(images(data, False))
    M = dct_matrix(28, dtype=torch.float32, device='cpu')
    return build(M), M, x, val, test


@torch.inference_mode()
def mse(net, data):
    """Average all squared residuals, counting each normalized pixel once."""
    return sum((net(b) - b).square().sum().item() for b in data.split(500)) / data.numel()


def make_optimizer(net, projected=False):
    """The warm-up Adam state must not carry over to the reduced problem."""
    net.zero_grad(set_to_none=True)
    final = net.decoder[0].layers[-1]
    final.requires_grad_(not projected)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), weight_decay=0.)
    return opt, torch.optim.lr_scheduler.StepLR(opt, step_size=100, gamma=0.9)


@torch.no_grad()
def fit_last(net, x, M, target, chunk):
    """Solve the 28 affine problems on ALL training features, never by chunk."""
    hidden, last = net.decoder[0].layers
    if last.activation is not None or last.bias is None:
        raise ValueError("Expected a final affine tLinearLayer with bias")
    features = torch.cat([hidden(net.encoder(b), M) for b in x.split(chunk)], dim=1)
    A = modek_product(features, M)
    W, bias = tensor_least_squares_tproduct(A, target, with_bias=True, alpha2=0.)
    last.weight.copy_(modek_product(W, M.T))
    last.bias.copy_(modek_product(bias, M.T))


def gradient_norms(net):
    """Pre-clip L2 norms of encoder, all nonlinear parameters, and all Adam parameters."""
    def norm(module):
        return math.hypot(*(p.grad.norm().item() for p in module.parameters()
                            if p.grad is not None))
    hidden, last = net.decoder[0].layers
    enc = norm(net.encoder)
    nonlinear = math.hypot(enc, norm(hidden))
    total = math.hypot(nonlinear, norm(last))
    if not math.isfinite(total):
        raise FloatingPointError("Non-finite gradient")
    return enc, nonlinear, total


def joint_epoch(net, optimizer, x):
    norms = []
    for b in x.split(BATCH):
        optimizer.zero_grad(set_to_none=True)
        mse_loss(net(b), b).backward()
        norms.append(gradient_norms(net))
        optimizer.step()
    return norms


def full_step(net, optimizer, x, chunk):
    """One reduced Adam step at a fixed, freshly fitted decoder."""
    optimizer.zero_grad(set_to_none=True)
    for b in x.split(chunk):
        # Crucially a short final chunk receives its actual weight.
        (mse_loss(net(b), b, reduction='sum') / x.numel()).backward()
    norms = gradient_norms(net)
    torch.nn.utils.clip_grad_norm_(net.encoder.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return [norms]


def train(args, n, method):
    prefix = args.out / f'{method}_{n}_{args.seed}'
    if any(args.out.glob(prefix.name + '.*')):
        raise FileExistsError(f'Run already present: {prefix}. Choose a new --out.')
    net, M, x, val, test = prepare(args.data, args.seed, n)
    initial_sha256 = hashlib.sha256(
        torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy().tobytes()
    ).hexdigest()
    opt, schedule = make_optimizer(net)
    full = method == 'full'
    chunk = min(n, args.chunk)
    best, best_epoch = math.inf, None
    train_seconds = 0.
    updates = fits = full_updates = 0
    wall_start = perf_counter()
    with prefix.with_suffix('.csv').open('x', newline='') as f, \
            prefix.with_suffix('.gradients.csv').open('x', newline='') as g:
        epochs = csv.writer(f)
        steps = csv.writer(g)
        epochs.writerow(['epoch', 'phase', 'lr', 'updates', 'train_mse', 'val_mse',
                         'epoch_training_seconds', 'training_seconds', 'encoder_grad_norm',
                         'nonlinear_grad_norm', 'grad_norm', 'max_grad_norm', 'clipped'])
        steps.writerow(['epoch', 'step', 'encoder_grad_norm', 'nonlinear_grad_norm',
                        'grad_norm', 'clipped'])
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            net.train()
            projected = full and epoch > args.warmup
            phase = 'varpro' if projected else ('warmup' if full else 'joint')
            if projected and epoch == args.warmup + 1:
                opt, schedule = make_optimizer(net, projected=True)
                target = modek_product(x.squeeze(1).permute(1, 0, 2), M)
                fit_last(net, x, M, target, chunk)
                fits += 1
            lr = opt.param_groups[0]['lr']
            if projected:
                # The fit at theta_k serves both validation at k and the next
                # gradient at k. Only read-only evaluation separates the two.
                norms = full_step(net, opt, x, chunk)
                full_updates += 1
                fit_last(net, x, M, target, chunk)
                fits += 1
            else:
                norms = joint_epoch(net, opt, x)
            if not full or projected:
                schedule.step()
            elapsed = perf_counter() - start
            train_seconds += elapsed
            net.eval()
            train_mse = mse(net, x)
            val_mse = mse(net, val)
            if not math.isfinite(train_mse + val_mse):
                raise FloatingPointError(f'Non-finite loss at epoch {epoch}')
            if val_mse <= best:
                best, best_epoch = val_mse, epoch
                torch.save(net.state_dict(), prefix.with_suffix('.best.pt'))
            updates += len(norms)
            clipped = int(projected and norms[-1][0] > 1.)
            steps.writerows((epoch, i, *row, clipped) for i, row in enumerate(norms, 1))
            epochs.writerow([epoch, phase, lr, len(norms), train_mse, val_mse, elapsed,
                             train_seconds, *norms[-1], max(t[2] for t in norms), clipped])
            f.flush()
            g.flush()
            if epoch in (1, args.warmup, args.warmup + 1) or epoch % 10 == 0:
                print(f'{prefix.name} {epoch}/{args.epochs} val={val_mse:.8f} '
                      f'elapsed={perf_counter() - wall_start:.1f}s', flush=True)
    wall_seconds = perf_counter() - wall_start
    torch.save(net.state_dict(), prefix.with_suffix('.last.pt'))
    net.load_state_dict(torch.load(prefix.with_suffix('.best.pt'), weights_only=True))
    net.eval()
    if full and best_epoch > args.warmup:
        # Explicitly verify the restored model with a new training-only fit.
        fit_last(net, x, M, target, chunk)
    rechecked = mse(net, val)
    if not math.isclose(rechecked, best, rel_tol=1e-5, abs_tol=1e-7):
        raise RuntimeError(f'Restored validation mismatch: {rechecked} vs {best}')
    result = dict(method=method, seed=args.seed, train_n=n, val_n=len(val), test_n=len(test),
                  epochs=args.epochs, warmup=args.warmup if full else 0, batch_size=BATCH,
                  gradient_chunk=chunk if full else BATCH, adam_updates=updates,
                  full_updates=full_updates, training_fits=fits, lr=1e-3, gamma=0.9,
                  step_size=100, encoder_clip=1.0 if full else None, decoder_ridge=0.,
                  training_seconds=train_seconds, wall_seconds=wall_seconds,
                  best_epoch=best_epoch, validation_mse=best, rechecked_val_mse=rechecked,
                  test_mse=mse(net, test), initial_sha256=initial_sha256,
                  torch=str(torch.__version__), device='cpu', threads=torch.get_num_threads(),
                  source='new_local_run')
    with prefix.with_suffix('.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', '--data_dir', type=Path, default=Path('data'),
                   help='Directory with MNIST IDX images or a nested MNIST/raw folder.')
    p.add_argument('--download', action='store_true',
                   help='Use torchvision to fetch MNIST if it is missing.')
    p.add_argument('--out', type=Path, default=Path('runs/full_batch_varpro'))
    p.add_argument('--sizes', '--n_train', nargs='+', type=int, default=[1000])
    p.add_argument('--methods', nargs='+', choices=['joint', 'full'], default=['full'],
                   help='joint trains all parameters. full uses full-batch VarPro after warm-up.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', '--max_epochs', type=int, default=200)
    p.add_argument('--warmup', '--n_warmup', type=int, default=10)
    p.add_argument('--chunk', type=int, default=1000,
                   help='Maximum images per gradient accumulation chunk. One update per epoch.')
    p.add_argument('--threads', type=int, default=1)
    # Retain the original documented command line while rejecting settings that
    # would silently change the published architecture, split or optimizer.
    fixed = p.add_argument_group('Fixed experiment settings')
    for key, value in (
        ('n_val', 10000), ('n_test', 10000), ('width', 10), ('auto_width', 20),
        ('batch_size', BATCH), ('lr', 1e-3), ('gamma', 0.9), ('step_size', 100),
        ('max_grad_norm', 1.), ('M', 'dct'), ('weight_decay', 0.),
    ):
        fixed.add_argument('--' + key, type=type(value), choices=[value], default=value)
    args = p.parse_args()
    if args.epochs < 1 or args.warmup < 0 or ('full' in args.methods and args.warmup >= args.epochs):
        p.error('Require positive epochs and at least one reduced update for VarPro')
    if min(args.chunk, args.threads) < 1 or any(not 1 <= n <= 50000 for n in args.sizes):
        p.error('Invalid training size, thread count or chunk size')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.download:
        from torchvision.datasets import MNIST
        for train_split in (True, False):
            MNIST(str(args.data), train=train_split, download=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for n in args.sizes:
        for method in args.methods:
            train(args, n, method)


if __name__ == '__main__':
    main()
