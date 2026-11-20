"""Pretrained CheMeleon model with a readout from models/readouts.py. """
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from chemprop import data, featurizers, nn as chemprop_nn
from chemprop.data import Datum, MolGraph
from chemprop.data.collate import collate_batch

from models.readouts import build_readout

class CachedGraphs(Dataset):
    def __init__(self, frame, folder, targets):
        self.frame = frame.reset_index(drop=True)
        self.folder = folder
        self.y = self.frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        key = self.frame.iloc[i].key
        path = self.folder / f'{key}.npz'

        with np.load(path) as d:
            graph = MolGraph(
                V = d['V'],
                E = d['E'],
                edge_index = d['edge_index'],
                rev_edge_index = d['rev_edge_index']
            )

        return Datum(graph, None, None, self.y[i], 1.0, None, None)

CHEMELEON_URL = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"

def _get_checkpoint(checkpoint):
    """Resolve a local checkpoint or download the official CheMeleon weights."""
    checkpoint = str(checkpoint)
    if checkpoint.lower() in {"chemeleon", "default", "official"}:
        cache = Path.home() / ".cache" / "chemeleon"
        path = cache / "chemeleon_mp.pt"
        if not path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".download")
            try:
                urlretrieve(CHEMELEON_URL, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return path

    path = Path(checkpoint).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"CheMeleon checkpoint does not exist: {path}")
    return path

def collate_chemeleon(batch):
    chem_batch = collate_batch(batch)
    return {
        'bmg': chem_batch.bmg,
        'y': chem_batch.Y
    }

class CheMeleonModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg = cfg
        self._device = device
        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        self.folder = data_dir / 'chemeleon'
        
        checkpoint_path = _get_checkpoint(cfg.checkpoint)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        
        self.encoder = chemprop_nn.BondMessagePassing(**checkpoint["hyper_parameters"])
        self.encoder.load_state_dict(checkpoint["state_dict"], strict=True)
        self.aggregation = chemprop_nn.MeanAggregation()
        self.encoder.requires_grad_(not cfg.freeze_encoder)

        self.readout = build_readout(readout, self.encoder.output_dim, n_targets)
        self.to(self._device)
        
    @property
    def device(self):
        return self._device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        return None

    def loader(self, frame, targets, batch_size, shuffle=False):
        """Load precomputed Chemprop graphs from disk."""
        dataset = CachedGraphs(frame, self.folder, targets)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            collate_fn=collate_chemeleon,
        )

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        bmg = batch['bmg']
        bmg.to(self.device)
        atom_embeddings = self.encoder(bmg)
        molecule_embeddings = self.aggregation(atom_embeddings, bmg.batch)
        return self.readout(molecule_embeddings)
