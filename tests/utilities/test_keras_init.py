import pytest
import torch
import torch.nn as nn

from delft.sequenceLabelling.config import ModelConfig
from delft.sequenceLabelling.models import get_model
from delft.utilities.crf_pytorch import CRF
from delft.utilities.keras_init import init_like_keras


def _assert_glorot(kernel):
    kernel = kernel.detach()
    limit = (6 / sum(kernel.shape)) ** 0.5
    assert kernel.abs().max() <= limit
    assert kernel.std().item() == pytest.approx(limit / 3**0.5, rel=0.15)


def _assert_like_keras(layer):
    gates = 4 if isinstance(layer, nn.LSTM) else 3
    for suffix in ("", "_reverse") if layer.bidirectional else ("",):
        # one kernel for all the gates
        _assert_glorot(getattr(layer, "weight_ih_l0" + suffix))
        recurrent = getattr(layer, "weight_hh_l0" + suffix).detach()
        torch.testing.assert_close(recurrent.T @ recurrent, torch.eye(layer.hidden_size), atol=1e-5, rtol=0)
        bias = getattr(layer, "bias_ih_l0" + suffix) + getattr(layer, "bias_hh_l0" + suffix)
        for index, gate in enumerate(bias.chunk(gates, 0)):
            forget = isinstance(layer, nn.LSTM) and index == 1
            assert torch.all(gate == (1.0 if forget else 0.0))


@pytest.mark.parametrize("layer_class", [nn.LSTM, nn.GRU])
@pytest.mark.parametrize("bidirectional", [True, False])
def test_should_initialise_the_recurrent_layers_like_keras(layer_class, bidirectional):
    layer = layer_class(60, 40, batch_first=True, bidirectional=bidirectional)
    init_like_keras(layer)
    _assert_like_keras(layer)


def test_should_leave_the_skipped_modules_and_the_embeddings_as_they_are():
    model = nn.ModuleDict(
        {"skipped": nn.Sequential(nn.Linear(4, 4)), "emb": nn.Embedding(5, 3), "head": nn.Linear(4, 4)}
    )
    before = {name: value.clone() for name, value in model.state_dict().items()}
    init_like_keras(model, skip=(model["skipped"],))
    changed = {name for name, value in model.state_dict().items() if not torch.equal(value, before[name])}
    assert changed == {"head.weight", "head.bias"}


@pytest.mark.parametrize(
    "architecture", ["BidLSTM_CRF", "BidLSTM_CRF_FEATURES", "BidLSTM_ChainCRF_FEATURES", "BidGRU_CRF"]
)
def test_should_initialise_the_sequence_labelling_models_like_keras(architecture):
    config = ModelConfig(architecture=architecture, word_embedding_size=50, features_indices=[0, 1])
    config.char_vocab_size = 40
    model = get_model(config, 9)
    layers = [module for module in model.modules() if isinstance(module, (nn.LSTM, nn.GRU))]
    assert layers
    for layer in layers:
        if layer.input_size * layer.hidden_size > 500:
            _assert_like_keras(layer)
    _assert_glorot(model.dense.weight)


def test_should_start_the_crf_from_orthogonal_transitions_and_zero_boundaries():
    crf = CRF(7)
    parameters = {name.split(".")[-1]: value for name, value in crf.named_parameters()}
    transitions = parameters["transitions"].detach()
    torch.testing.assert_close(transitions @ transitions.T, torch.eye(7), atol=1e-5, rtol=0)
    assert not parameters["start_transitions"].any() and not parameters["end_transitions"].any()
