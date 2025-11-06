import torch
import torch.nn as nn
import torch.distributed as dist
from collections import defaultdict
from contextlib import contextmanager


class DDPModel(nn.Module):
    def __init__(self, model: nn.Module, bucket_size_mb: int = 50):
        super().__init__()
        self.model = model
        self.bucket_size = bucket_size_mb * 1024 * 1024
        self.world_size = dist.get_world_size()

        self.name_to_bucket_map = {}  # key: param, value: bucket
        self.bucket_to_name_map = defaultdict(
            list)  # key: bucket, value: param
        self.param_to_pos_map = {}  # key: param, value: position in the bucket

        self.handles = []

        self._init_params_and_buckets()

    def _init_params_and_buckets(self):
        cur_bucket_id = 0
        cur_bucket_size = 0
        prev_param_dtype = None

        for name, param in self.model.named_parameters():
            dist.broadcast(param.data, src=0)

            if param.is_leaf and param.requires_grad:
                param_bytes = param.data.numel() * param.element_size()
                param_dtype = param.data.dtype

                if (prev_param_dtype is not None and prev_param_dtype != param_dtype) or (cur_bucket_size + param_bytes > self.bucket_size):
                    cur_bucket_id += 1
                    cur_bucket_size = 0

                self.name_to_bucket_map[name] = cur_bucket_id
                self.param_to_pos_map[name] = len(
                    self.bucket_to_name_map[cur_bucket_id])
                self.bucket_to_name_map[cur_bucket_id].append(name)

                cur_bucket_size += param_bytes
                prev_param_dtype = param_dtype

    def sync_grads(self):
        if self.world_size == 1:
            return

        param_dict = dict(self.model.named_parameters())
        for bucket_idx, names in self.bucket_to_name_map.items():
            grads = []

            for name in names:
                param = param_dict[name]
                g = param.grad

                if g is None:
                    g = torch.zeros_like(param.data)
                    param.grad = g

                grads.append(g)

            flattened_grads = torch._utils._flatten_dense_tensors(grads)
            handle = dist.all_reduce(
                flattened_grads, op=dist.ReduceOp.SUM, async_op=True)

            def _on_finish(_, flattened_grads=flattened_grads, grads=grads):
                flattened_grads.div_(self.world_size)
                unflattened_grads = torch._utils._unflatten_dense_tensors(
                    flattened_grads, grads)
                for dst, src in zip(grads, unflattened_grads):
                    dst.copy_(src)

            handle.get_future().then(_on_finish)
            self.handles.append(handle)

        for handle in self.handles:
            handle.wait()
        self.handles.clear()

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
