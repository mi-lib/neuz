neuZ - Neural Network library
=================================================================
Copyright (C) Tomomichi Sugihara (Zhidao) since 2020

-----------------------------------------------------------------
## [What is this?]

neuZ is a neural network library written in C (with C++ interfaces).
It mainly aims at online learning in real-time control loops; a
network is updated and trained at every control cycle without dynamic
memory allocation, with a bounded computational cost per cycle, and
its structure can be changed while it runs.

A network comprises ganglia (sets of neurons) connected by nerves
(bundles of axons) with delays. Synapses are represented as tensors
of arbitrary rank, and can be shared among nerves. Neurons may have
internal states that evolve according to their dynamics, and the
network keeps a history of their outputs. Hence, the networks that
can be represented with neuZ include:

 - multilayer perceptrons
 - N-dimensional convolutional networks
 - recurrent networks
 - echo state networks
 - transformers
 - networks of physiological neuron models (Hodgkin-Huxley,
   FitzHugh-Nagumo)
 - networks of leaky integrators and Matsuoka's oscillators

Various types of activation functions (identity, sigmoid, tanh, ReLU,
leaky ReLU, softplus, softmax, layer normalization) and loss functions
(squared error, Huber, cross entropy, linear loss for external error
signals) are available. Training based on truncated backpropagation
through time with some optimizers (stochastic gradient descent,
momentum method, Adam, gradient descent with Armijo's line search) is
supported, together with learning rate schedules, decoupled weight
decay, gradient clipping, dropout and minibatch training. Recursive
least squares (FORCE learning) is also available for readouts.

The Jacobian matrix of the outputs of a network with respect to its
inputs can be computed, which is useful, for example, to obtain the
gradient of a learned model of a controlled object.

Networks can be read from and written to files in ZTK (ASCII) and
ZBD (binary) formats, which are supported by ZEDA.

ZEDA and ZM are required to be installed.

-----------------------------------------------------------------
## [Installation / Uninstallation]

### install

Install ZEDA and ZM in advance.

Move to a directly under which you want to install neuZ, and run:

   ```
   % git clone https://github.com/zhidao/neuz.git
   % cd neuz
   ```

Edit **PREFIX** in *config* file if necessary in order to specify
a directory where the header files, the library and some utilities
are installed. (default: ~/usr)

   - header files: $PREFIX/include/neuz
   - library file: $PREFIX/lib
   - utilities: $PREFIX/bin

Then, make and install.

   ```
   % make && make install
   ```

### uninstall

Do:

   ```
   % make uninstall
   ```

which removes $PREFIX/lib/libneuz.so and $PREFIX/include/neuz.

-----------------------------------------------------------------
## [How to use]

When you want to compile your code *test.c*, for example, the following line will work.

   ```
   % gcc `neuz-config -L` `neuz-config -I` test.c `neuz-config -l`
   ```

-----------------------------------------------------------------
## [Contact]

zhidao@ieee.org
