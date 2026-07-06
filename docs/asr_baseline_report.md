# Kannada ASR Baseline Report

## Dataset
- Dataset: CIIL Kannada
- Train samples: (fill after training)
- Validation samples: (fill after training)
- Test samples: (fill after training)
- Number of speakers: (fill after training)
- Speaker-disjoint split: Yes

## Model
- Architecture: Conv1D + BiLSTM + CTC
- Input: 80-bin log mel spectrogram
- Output: Kannada characters
- Training initialization: Random weights
- Pretrained checkpoint used: No

## Training
- GPU/CPU: (fill)
- Epochs: (fill)
- Batch size: (fill)
- Learning rate: 0.0003
- Augmentation: Gaussian noise, random gain, SpecAugment

## Results
- Test CER: (fill after evaluation)
- Test WER: (fill after evaluation)
- Best validation CER: (fill after training)

## Known Limitations
- Limited data
- Character-level tokenizer
- Greedy CTC decoding (no beam search)
- No language model rescoring
- No Conformer/Transformer encoder yet

## Next Improvement
Replace the BiLSTM baseline with a Conformer-style encoder and improve decoding.
