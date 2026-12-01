# Connect custom training samplers to the standard Ultralytics trainer.

import os
from pathlib import Path

import torch
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import torch_distributed_zero_first

from dataset import load_dataset
from sampler import TrainingSampler


class HindsightTrainer(DetectionTrainer):
    """Train YOLO using custom sampling and a fixed number of samples per epoch."""

    def __init__(
        self,
        dataset_name,
        sampling_strategy,
        sampling_seed,
        num_samples,
        **kwargs,
    ):
        # Store the dataset name, sampling strategy, sampling seed,
        # and number of samples per epoch received from train.py.
        self.dataset_name = dataset_name
        self.sampling_strategy = sampling_strategy
        self.sampling_seed = sampling_seed
        self.num_samples = num_samples

        # Initialize the standard YOLO trainer using the training
        # configuration passed through kwargs.
        super().__init__(**kwargs)

    def get_dataloader(
        self,
        dataset_path,
        batch_size=16,
        rank=0,
        mode="train",
    ):
        # Use the standard Ultralytics DataLoader for validation because
        # our custom sampling strategies apply only to training.
        if mode != "train":
            return super().get_dataloader(
                dataset_path, batch_size, rank, mode
            )

        # Ensure single-GPU training because our custom sampler
        # does not support distributed training across multiple GPUs.
        if rank != -1:
            raise ValueError("Only single-GPU training is supported.")

        # Build the standard YOLO training dataset, which handles
        # image loading, annotation loading, and data augmentation.
        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(
                dataset_path, mode, batch_size
            )

        # Load the corresponding training CSV from data/experiments/
        # into the list records, including the patient ID of each image.
        records = load_dataset(self.dataset_name)

        # Create the dictionary record_by_path, where each key is an
        # absolute image path and its value is the corresponding record.
        record_by_path = {
            Path(record["image_path"]).resolve(): record
            for record in records
        }

        # Store the absolute image paths from the YOLO dataset in the
        # list yolo_paths, preserving YOLO's internal image ordering.
        yolo_paths = [
            Path(path).resolve()
            for path in dataset.im_files
        ]

        # Ensure neither the training CSV nor the YOLO dataset contains
        # duplicate image paths and that both contain exactly the same images.
        if (
            len(record_by_path) != len(records)
            or len(yolo_paths) != len(set(yolo_paths))
            or set(yolo_paths) != set(record_by_path)
        ):
            raise ValueError(
                "YOLO dataset does not match the experiment CSV."
            )

        # Rearrange the records to match YOLO's internal image ordering
        # and store them in the list ordered_records. This ensures that
        # each sampled index refers to the correct image and patient.
        ordered_records = [
            record_by_path[path]
            for path in yolo_paths
        ]

        # Initialize the custom sampler from sampler.py using the ordered
        # records, sampling strategy, number of samples per epoch,
        # and sampling seed received from train.py.
        sampler = TrainingSampler(
            records=ordered_records,
            strategy=self.sampling_strategy,
            num_samples=self.num_samples,
            seed=self.sampling_seed,
        )

        # Limit the number of DataLoader workers to the smaller of
        # the detected CPU count and the worker count set in train.py.
        num_workers = min(
            os.cpu_count() or 1,
            self.args.workers,
        )

        # Initialize a PyTorch random number generator using the sampling
        # seed to make DataLoader worker initialization reproducible.
        generator = torch.Generator()
        generator.manual_seed(self.sampling_seed)

        # Create the training DataLoader using our custom sampler.
        # Disable shuffling because the sampler determines image ordering.
        # Each worker can prepare up to four batches in advance.
        # Retain YOLO's standard batch construction and worker seeding.
        return InfiniteDataLoader(
            dataset=dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=num_workers,
            prefetch_factor=4 if num_workers > 0 else None,
            pin_memory=self.device.type == "cuda",
            collate_fn=dataset.collate_fn,
            worker_init_fn=seed_worker,
            generator=generator,
            drop_last=False,
        )

    def resume_training(self, ckpt):
        """Restore training state and continue the sampling sequence."""

        # Restore the training state from the checkpoint using YOLO's
        # standard resume mechanism and determine the starting epoch.
        super().resume_training(ckpt)

        # Set the sampler's epoch to the resumed training epoch and reset
        # the DataLoader so that sampling does not restart from epoch zero.
        if self.resume:
            self.train_loader.sampler.epoch = self.start_epoch
            self.train_loader.reset()