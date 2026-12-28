"""
The starting weights of the Keras layers, with which the architectures of DeLFT were tuned.
"""

import torch.nn as nn


def init_like_keras(model: nn.Module, skip: tuple = ()) -> None:
    """
    Initialise the dense, convolutional and recurrent layers of ``model`` as Keras does:
    Glorot uniform kernels, orthogonal recurrent kernels, and zero biases, except for the
    forget gate of an LSTM, whose bias is one. The kernels of a recurrent layer are drawn
    once for all its gates, so that those of each gate are smaller than if drawn alone.
    Embedding layers are left as they are.

    PyTorch draws all the weights and biases of a recurrent layer uniformly within
    1 / sqrt(hidden size) instead. With these, the GRU classifiers learnt so slowly that
    early stopping kept a model of the first epochs, which predicted the most frequent
    classes only (license classifier).

    ``skip`` are the modules to leave as they are, with all that they contain, such as a
    pretrained transformer.
    """
    skipped = {id(inner) for module in skip for inner in module.modules()}
    for module in model.modules():
        if id(module) in skipped:
            continue
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.GRU, nn.LSTM)):
            _init_recurrent(module)


def _init_recurrent(module) -> None:
    for name, parameter in module.named_parameters():
        if name.startswith("weight_ih"):
            nn.init.xavier_uniform_(parameter)
        elif name.startswith("weight_hh"):
            nn.init.orthogonal_(parameter)
        else:
            nn.init.zeros_(parameter)
            if isinstance(module, nn.LSTM) and name.startswith("bias_ih"):
                # PyTorch adds two biases where Keras has one: the one of the inputs holds it.
                # The gates are in the order input, forget, cell, output.
                nn.init.ones_(parameter.data.chunk(4, 0)[1])
