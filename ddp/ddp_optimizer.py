import torch
import torch.nn as nn
import torch.distributed as dist
from torch.optim import Optimizer
from typing import Callable


class DDPOptimizer:
    def __init__(self, optimizer: Optimizer, sync_grads: Callable):
        self.optimizer = optimizer
        self.sync_grads = sync_grads

    def step(self):
        self.sync_grads()
        self.optimizer.step()

    def zero_grad(self, set_to_none: bool = False):
        self.optimizer.zero_grad(set_to_none)
