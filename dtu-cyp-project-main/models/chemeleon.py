"""Pretrained CheMeleon model"""
import torch

from chemprop import featurizers, nn
from models.readouts import build_readout

class CheMeleonModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        self.agg = nn.MeanAggregation()
        self.chemeleon_mp = torch.load("chemeleon_mp.pt", weights_only=True)
        self.mp = nn.BondMessagePassing(**self.chemeleon_mp['hyper_parameters'])
        self.mp.load_state_dict(self.chemeleon_mp['state_dict'])
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        return #DataLoader(Conformers(frame, self.folder, targets), batch_size=batch_size,
               #             shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
