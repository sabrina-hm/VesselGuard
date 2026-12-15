import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

class nnUNetTrainer_VG100ep(nnUNetTrainer):
    """nnUNetTrainer_100epochs + checkpoint every 10 epochs (VesselGard, Kaggle 12 h sessions)."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
        self.save_every = 10

class nnUNetTrainer_VG150ep(nnUNetTrainer):
    """nnUNetTrainer_150epochs + checkpoint every 10 epochs (VesselGard, Kaggle 12 h sessions)."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 150
        self.save_every = 10

class nnUNetTrainer_VG250ep(nnUNetTrainer):
    """nnUNetTrainer_250epochs + checkpoint every 10 epochs (VesselGard, Kaggle 12 h sessions)."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.save_every = 10
