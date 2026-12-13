# Variable Projection for Tensor Neural Network Autoencoders

This repository extends the matrix-mimetic tensor neural network (`tNN`) codebase
introduced by Newman, Horesh, Avron, and Kilmer in *Stable tensor neural networks
for efficient deep learning*. The original tNN framework replaces dense matrix
layers with transform-based tensor `\star_M` layers. This project builds on that
framework by adding a variable projection (VarPro) training method for a tNN
autoencoder on MNIST.

The associated research report is available in the repository, under "Variable_Projection_For_Improved_Training_of_Tensor_Neural_Networks.pdf". 

The main experiment compares:

- a baseline tNN autoencoder trained with mini-batch Adam on all weights, and
- a VarPro tNN autoencoder that solves the final decoder layer by least squares
  while training the remaining layers with full-batch Adam.

## Acknowledgment

This project is based on the original tNN implementation and paper:

```bibtex
@article{newman_stable_2024,
  title   = {Stable tensor neural networks for efficient deep learning},
  author  = {Newman, Elizabeth and Horesh, Lior and Avron, Haim and Kilmer, Misha E.},
  journal = {Frontiers in Big Data},
  volume  = {7},
  pages   = {1363978},
  year    = {2024},
  doi     = {10.3389/fdata.2024.1363978}
}
```

The paper is available here:
https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2024.1363978/full

## Installation

From the repository root:

```console
python -m pip install -e .
```

The experiments require PyTorch, NumPy, pandas, matplotlib, and SciPy. MNIST is
downloaded automatically by the setup script when needed.

## Main Files

```text
examples/mnist/ex_mnist_tensor_standard_regression.py
examples/mnist/ex_mnist_tensor_varpro_regression.py
examples/mnist/report.py
examples/mnist/reconstructions.py
```

## Reproducing the MNIST Experiments

 Both training methods are implemented in `examples/mnist/ex_mnist_tensor_varpro_regression.py` to ensure identical
network architectures, initializations, and data splits.

### Standard Adam Baseline

Train all network parameters using mini-batch Adam with batch size 32
for 200 epochs across all five training set sizes.

```console
python -m examples.mnist.ex_mnist_tensor_varpro_regression --data data --download --out runs/seed42 --methods joint --sizes 1000 5000 10000 20000 50000 --epochs 200 --lr 1e-3 --gamma 0.9 --step_size 100 --M dct --seed 42
```

### Full-Batch VarPro Training

Train all network parameters for 10 warm-up epochs using mini-batch Adam.
For the remaining 190 epochs, solve for the final decoder layer using
least squares over the entire training set and update the nonlinear
parameters using full-batch Adam.

```console
python -m examples.mnist.ex_mnist_tensor_varpro_regression --data data --download --out runs/seed42 --methods full --sizes 1000 5000 10000 20000 50000 --epochs 200 --warmup 10 --lr 1e-3 --gamma 0.9 --step_size 100 --max_grad_norm 1.0 --M dct --seed 42
```

Both methods use a fixed validation set of 10,000 images and a test set
of 10,000 images. The model with the lowest validation loss is selected
for test evaluation. Training histories, gradient norms, model checkpoints, and experimental
results are saved in `runs/seed42/`.

## Regenerating Figures

After completing both training experiments, run the following commands
from the repository root.

```console
python examples/mnist/report.py --results runs/seed42 --out runs/figures
python examples/mnist/reconstructions.py --data data --results runs/seed42 --out runs/figures
```

These scripts generate the validation loss curves (Figures 3 and 4),
reconstruction examples (Figures 5 and 6), and the test reconstruction
loss and training time comparison (Table 1) used in the report.

All figures are saved in PNG and PDF formats under `runs/figures/`.

(c) Vutichart Buranasiri

*This copyright notice applies only to original contributions and modifications by Vutichart Buranasiri. The original tNN code retains Elizabeth Newman’s copyright notice and MIT License, as provided in the LICENSE file*.
