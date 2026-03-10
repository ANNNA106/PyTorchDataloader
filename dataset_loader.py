import os
import numpy as np
import torch
from torch.utils.data import Dataset


class DiskDataset(Dataset):

    def __init__(self, data_dir):

        self.files = sorted(
            [os.path.join(data_dir, f) for f in os.listdir(data_dir)]
        )

        sample = np.load(self.files[0])
        self.samples_per_file = sample["data"].shape[0]

        self.total_samples = len(self.files) * self.samples_per_file

        # file cache
        self.current_file_index = None
        self.current_file_data = None

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):

        file_index = idx // self.samples_per_file
        sample_index = idx % self.samples_per_file

        # load new file only when needed
        if file_index != self.current_file_index:

            file_path = self.files[file_index]
            data = np.load(file_path)

            self.current_file_data = data["data"]
            self.current_file_index = file_index

        sample = self.current_file_data[sample_index]

        return torch.from_numpy(sample)