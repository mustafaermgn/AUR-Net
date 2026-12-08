'''Reproducibility utilities for AUR-Net.'''

import random

import numpy as np
import torch


def seed_everything(
    seed,
    *,
    deterministic=True,
    include_cuda=False
):
    '''Configure random number generators.'''

    if type(seed) is not int:
        raise TypeError("Seed must be an integer")

    if not 0 <= seed < 2 ** 32:
        raise ValueError("Seed outside uint32 range")

    if type(deterministic) is not bool:
        raise TypeError("deterministic must be boolean")

    if type(include_cuda) is not bool:
        raise TypeError("include_cuda must be boolean")

    if include_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    random.seed(seed)
    np.random.seed(seed)

    torch.random.default_generator.manual_seed(seed)

    if include_cuda:
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(
        deterministic
    )

    torch.backends.cudnn.deterministic = (
        deterministic
    )

    torch.backends.cudnn.benchmark = False

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    return seed


def capture_rng_state(*, include_cuda=False):
    '''Capture global random generator states.'''

    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone()
    }

    if include_cuda:

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

        state["torch_cuda"] = [
            item.clone()
            for item in torch.cuda.get_rng_state_all()
        ]

    return state


def restore_rng_state(state):
    '''Restore previously captured RNG states.'''

    if "torch_cuda" in state:

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise RuntimeError("CUDA device count changed")

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])

    if "torch_cuda" in state:
        torch.cuda.set_rng_state_all(
            state["torch_cuda"]
        )


def capture_loader_state(loader):
    '''Capture the DataLoader generator state.'''

    if loader.generator is None:
        raise ValueError("Loader has no generator")

    return loader.generator.get_state().clone()


def restore_loader_state(loader, state):
    '''Restore the DataLoader generator state.'''

    if loader.generator is None:
        raise ValueError("Loader has no generator")

    loader.generator.set_state(state.clone())
