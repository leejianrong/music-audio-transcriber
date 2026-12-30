"""A small onsets-and-frames piano transcriber (Hawthorne et al. 2018 shape, our own code, MIT).

Log-mel spectrogram, a conv stack, then two bidirectional GRU heads: onsets, and frames that also
see the onset logits. About 1.2 M parameters, which a free Colab T4 trains in minutes per epoch.
"""

from __future__ import annotations

import librosa
import torch
from torch import nn

from mat.train.shards import HOP, KEYS, SR

N_FFT, N_MELS = 2048, 229


class LogMel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        mel = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=30.0, fmax=8000.0)
        self.register_buffer("mel", torch.from_numpy(mel).float())
        self.register_buffer("window", torch.hann_window(N_FFT))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Samples `(B, frames*HOP)` to log-mel `(B, frames, N_MELS)`, frame t centred on t*HOP."""
        spec = torch.stft(audio, N_FFT, HOP, window=self.window, return_complex=True).abs() ** 2
        mel = torch.einsum("mf,bft->btm", self.mel, spec[..., :-1])
        return torch.log(mel.clamp_min(1e-5))


def _gru(inp: int, hidden: int) -> nn.GRU:
    return nn.GRU(inp, hidden, batch_first=True, bidirectional=True)


class PianoNet(nn.Module):
    def __init__(self, ch: int = 16, hidden: int = 128) -> None:
        super().__init__()
        self.mel = LogMel()
        self.conv = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.MaxPool2d((1, 2)), nn.Dropout(0.25),
            nn.Conv2d(ch, 2 * ch, 3, padding=1), nn.BatchNorm2d(2 * ch), nn.ReLU(),
            nn.MaxPool2d((1, 2)), nn.Dropout(0.25),
        )  # fmt: skip
        self.proj = nn.Sequential(
            nn.Linear(2 * ch * (N_MELS // 4), 256), nn.ReLU(), nn.Dropout(0.5)
        )
        self.onset_rnn, self.onset_out = _gru(256, hidden), nn.Linear(2 * hidden, KEYS)
        self.frame_pre = nn.Linear(256, KEYS)
        self.frame_rnn, self.frame_out = _gru(2 * KEYS, hidden), nn.Linear(2 * hidden, KEYS)

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Onset and frame logits, each `(B, frames, 88)`."""
        x = self.mel(audio)
        x = (x - x.mean(dim=(1, 2), keepdim=True)) / (x.std(dim=(1, 2), keepdim=True) + 1e-5)
        x = self.conv(x.unsqueeze(1))  # (B, C, T, mel/4)
        x = self.proj(x.permute(0, 2, 1, 3).flatten(2))
        onset = self.onset_out(self.onset_rnn(x)[0])
        frame_in = torch.cat([self.frame_pre(x), torch.sigmoid(onset)], dim=-1)
        return onset, self.frame_out(self.frame_rnn(frame_in)[0])
