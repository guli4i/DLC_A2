"""Score URL or HDFS event CSV files using the team's saved CNN or GRU.

Example:
  python predict.py --input redteam_urls.csv --output urls_scored.csv --model cnn_checkpoint.pt
  python predict.py --input hdfs_test_20_input.csv --output logs_scored.csv --model hdfs_gru.pt
Only load checkpoints created by the team from a trusted source.
"""
import argparse
import ast
import re
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence


class CharCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5, padding=2)
        self.dropout = nn.Dropout(.3)
        self.output = nn.Linear(128, 1)

    def forward(self, x, lengths):
        h = torch.relu(self.conv(self.embedding(x).transpose(1, 2)))
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        h = h.masked_fill(~mask[:, None, :], float('-inf'))
        return self.output(self.dropout(h.max(dim=2).values)).squeeze(1)


class HDFS_GRU(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 16, padding_idx=0)
        self.gru = nn.GRU(input_size=16, hidden_size=64, batch_first=True)
        self.output = nn.Linear(64, 1)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.output(hidden[-1]).squeeze(1)


def parse_events(value):
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        parsed = text
    if isinstance(parsed, (list, tuple)):
        events = [str(x).strip() for x in parsed]
    elif isinstance(parsed, str):
        events = re.findall(r'E\d+', parsed, flags=re.IGNORECASE)
    else:
        raise ValueError('Unrecognized event sequence: ' + text[:100])
    if not events or any(not re.fullmatch(r'E\d+', e, flags=re.IGNORECASE) for e in events):
        raise ValueError('Invalid or empty event sequence: ' + text[:100])
    return [e.upper() for e in events]


def score_urls(frame, checkpoint, batch_size):
    vocab = checkpoint['char_to_id']
    length = int(checkpoint['max_length'])
    model = CharCNN(len(vocab) + 2)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    if frame['url'].isna().any() or frame['url'].astype(str).str.len().eq(0).any():
        raise ValueError('The url column contains missing or empty values.')
    scores = []
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            urls = frame['url'].iloc[start:start + batch_size].astype(str)
            encoded = [[vocab.get(ch, 1) for ch in url[:length]] for url in urls]
            lengths = torch.tensor([len(ids) for ids in encoded], dtype=torch.long)
            x = torch.zeros((len(encoded), length), dtype=torch.long)
            for i, ids in enumerate(encoded):
                x[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            scores.extend(torch.sigmoid(model(x, lengths)).tolist())
    return scores


def score_events(frame, checkpoint, batch_size):
    vocab = checkpoint['event_to_index']
    length = int(checkpoint['max_length'])
    model = HDFS_GRU(int(checkpoint['vocab_size']))
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    if frame['events'].isna().any():
        raise ValueError('The events column contains missing values.')
    scores = []
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            sequences = [parse_events(value)[:length] for value in frame['events'].iloc[start:start + batch_size]]
            encoded = [torch.tensor([vocab.get(e, 1) for e in seq], dtype=torch.long) for seq in sequences]
            lengths = torch.tensor([len(ids) for ids in encoded], dtype=torch.long)
            tokens = pad_sequence(encoded, batch_first=True, padding_value=0)
            scores.extend(torch.sigmoid(model(tokens, lengths)).tolist())
    return scores


def main():
    parser = argparse.ArgumentParser(description='Score CSV rows with the saved CNN or HDFS GRU.')
    parser.add_argument('--input', required=True, help='CSV with url or events column')
    parser.add_argument('--output', required=True, help='Output CSV path')
    parser.add_argument('--model', required=True, help='CNN or GRU .pt checkpoint for the selected input')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if Path(args.input).resolve() == Path(args.output).resolve():
        parser.error('Input and output paths must differ.')
    frame = pd.read_csv(args.input, dtype={'url': str, 'events': str})
    kinds = [column for column in ('url', 'events') if column in frame.columns]
    if len(kinds) != 1:
        parser.error('CSV must contain exactly one of the columns: url, events.')
    if any(column in frame.columns for column in ('score', 'alert')):
        parser.error('Input already contains score or alert. Use a fresh input CSV.')
    checkpoint = torch.load(args.model, map_location='cpu', weights_only=True)
    expected = 'char_to_id' if kinds[0] == 'url' else 'event_to_index'
    if expected not in checkpoint:
        parser.error(f'Checkpoint does not match input type {kinds[0]}.')
    threshold = float(checkpoint['threshold'])
    scores = score_urls(frame, checkpoint, args.batch_size) if kinds[0] == 'url' else score_events(frame, checkpoint, args.batch_size)
    frame['score'] = scores
    frame['alert'] = (frame['score'] >= threshold).astype(int)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f'Input type: {kinds[0]} | rows: {len(frame)} | threshold: {threshold:.8f}')
    print(f'Alerts: {int(frame.alert.sum())} | output: {output}')
    print(frame.head().to_string(index=False))


if __name__ == '__main__':
    main()
