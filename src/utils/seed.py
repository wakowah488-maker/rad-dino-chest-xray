"""复现性: 固定 random seed."""
import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # 性能 vs 复现性折中
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
