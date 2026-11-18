"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout


class Conformers(Dataset):
    """index selects the conformer when a file holds several (pos [K, N, 3]); None draws one at random."""

    def __init__(self, frame, folder, targets, index=0):
        self.frame, self.folder, self.index = frame.reset_index(drop=True), folder, index
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        with np.load(self.folder / f'{self.frame.iloc[i].key}.npz') as d:
            z, pos = d['z'], d['pos']
        if pos.ndim == 3:
            pos = pos[np.random.randint(len(pos)) if self.index is None else min(self.index, len(pos) - 1)]
        return {'atomic_numbers': torch.tensor(z, dtype=torch.long),
                'node_coordinates': torch.tensor(pos, dtype=torch.float32),
                'y': torch.tensor(self.y[i])}


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg = cfg
        self.folder = data_dir / ('conformers_multi' if cfg.multi_conformers else 'conformers')
        self.encoder = AtomJEPA.from_pretrained(cfg.checkpoint, device=device,
                                                precision=cfg.precision, cuequivariance=False)
        self.set_frozen(cfg.freeze_encoder or cfg.freeze_epochs > 0)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def set_frozen(self, frozen):
        self.frozen = frozen
        self.encoder.set_grad_checkpointing(not frozen)
        self.encoder.requires_grad_(not frozen)

    def set_epoch(self, epoch):
        """Called before each epoch: with freeze_epochs=k the encoder is frozen for epochs 1..k."""
        if not self.cfg.freeze_encoder:
            self.set_frozen(epoch <= self.cfg.freeze_epochs)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False, conformer=0):
        # With multi_conformers every training step draws a random conformer; evaluation uses a fixed one.
        index = None if shuffle and self.cfg.multi_conformers else conformer
        return DataLoader(Conformers(frame, self.folder, targets, index), batch_size=batch_size,
                          shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
