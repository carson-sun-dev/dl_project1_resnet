"""TRL-compatible RepeatSampler with replayable per-pass permutations.

The first pass exactly matches TRL 0.18.1. Replaying the generator's prior
randperm calls preserves its later-pass sequence when Trainer skips old epochs.
"""
import torch
from trl.trainer.grpo_trainer import RepeatSampler


class ReplayRepeatSampler(RepeatSampler):
    def __init__(self, *args, minimum_epoch=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.minimum_epoch = minimum_epoch
        self.epoch = minimum_epoch

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Invalid sampler epoch")
        # Accelerate 1.7 skip_first_batches creates a fresh DataLoaderShard with
        # iteration=0, even after Trainer set the current epoch on the old loader.
        # Keep that wrapper from rewinding a resumed sampler to its first pass.
        self.epoch = max(epoch, self.minimum_epoch)

    def __iter__(self):
        if self.shuffle:
            self.generator = torch.Generator().manual_seed(self.seed)
            for _ in range(self.epoch):
                torch.randperm(self.num_samples, generator=self.generator)
        return super().__iter__()
