"""Reproducibility helper. A study that cannot be reproduced cannot be audited."""
import random
import numpy as np


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    # PYTHONHASHSEED is not set here: Python reads it only at start-up. Nothing in this
    # project depends on hash order; export it before launching Python if you need it.
    try:
        import torch
        torch.set_num_threads(2)      # results change with the thread count, not only the seed
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
