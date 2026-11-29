# Implement reproducible image-uniform and patient-uniform sampling with replacement.

import random

from torch.utils.data import Sampler

from dataset import group_by_patient


SAMPLING_STRATEGIES = {"image_uniform", "patient_uniform"}


class TrainingSampler(Sampler):
    """Generate fresh, reproducible image indices for each training epoch."""

    def __init__(self, records, strategy, num_samples, seed):

        # Ensure the requested sampling strategy is supported, the training
        # dataset is not empty, and the number of samples per epoch is positive.
        if strategy not in SAMPLING_STRATEGIES:
            raise ValueError(f"Unknown sampling strategy: {strategy}")

        if not records:
            raise ValueError("Cannot sample from an empty dataset.")

        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")

        self.records = records
        self.strategy = strategy
        self.num_samples = num_samples
        self.seed = seed
        self.epoch = 0

        # For patient-uniform sampling, group image indices by patient ID
        # in the dictionary patient_groups and store the sorted patient IDs
        # in the list patient_ids. This is done once to avoid regrouping
        # the images at every epoch.
        if strategy == "patient_uniform":
            self.patient_groups = group_by_patient(records)
            self.patient_ids = sorted(self.patient_groups)

    def __iter__(self):

        # Use the training seed and current epoch to initialize the random
        # number generator. This produces a different but reproducible
        # sampling sequence for each epoch.
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        if self.strategy == "image_uniform":

            # Randomly select num_samples image indices from records with
            # replacement, giving every training image an equal probability
            # of being selected. Store the selected indices in the list indices.
            indices = [
                rng.randrange(len(self.records))
                for _ in range(self.num_samples)
            ]
        else:

            # Randomly select a patient from patient_ids with equal probability,
            # then randomly select one of that patient's image indices from
            # patient_groups. Repeat num_samples times with replacement and
            # store the selected image indices in the list indices.
            indices = [
                rng.choice(self.patient_groups[rng.choice(self.patient_ids)])
                for _ in range(self.num_samples)
            ]

        # Return an iterator over the selected image indices for the DataLoader.
        return iter(indices)

    def __len__(self):

        # Return the number of images sampled per epoch, including repetitions.
        return self.num_samples