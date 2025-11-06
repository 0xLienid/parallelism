import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.optim import Optimizer
from typing import Callable
from ddp.ddp_model import DDPModel
from ddp.ddp_optimizer import DDPOptimizer


class DDPManager:
    def __init__(self):
        dist.init_process_group(backend="nccl") if torch.cuda.is_available(
        ) else dist.init_process_group(backend="gloo")

    def prepare(self, model: nn.Module, dataloader: DataLoader, optimizer: Optimizer):
        model = self._prepare_model(model)
        dataloader = self._prepare_dataloader(dataloader)
        optimizer = self._prepare_optimizer(optimizer, model.sync_grads)
        return model, dataloader, optimizer

    def _prepare_model(self, model: nn.Module):
        return DDPModel(model)

    def _prepare_dataloader(self, dataloader: DataLoader):
        world_size = dist.get_world_size()
        rank = dist.get_rank()

        dataset = dataloader.dataset
        batch_size = dataloader.batch_size  # We treat this as the per-device batch size
        num_workers = dataloader.num_workers
        collate_fn = dataloader.collate_fn
        pin_memory = dataloader.pin_memory

        perm = list(range(len(dataset)))
        per_rank_indices = perm[rank::world_size]
        dataset = Subset(dataset, per_rank_indices)
        dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                                collate_fn=collate_fn, pin_memory=pin_memory)

        return dataloader

    def _prepare_optimizer(self, optimizer: Optimizer, sync_grads: Callable):
        return DDPOptimizer(optimizer, sync_grads)
