"""Verify no speaker leakage between train/val/test splits."""
import pandas as pd


train = pd.read_csv("data/metadata/ciil_kannada_train.csv")
val = pd.read_csv("data/metadata/ciil_kannada_val.csv")
test = pd.read_csv("data/metadata/ciil_kannada_test.csv")

train_speakers = set(train["speaker_id"])
val_speakers = set(val["speaker_id"])
test_speakers = set(test["speaker_id"])

assert train_speakers.isdisjoint(val_speakers), "Speaker leakage: train ∩ val"
assert train_speakers.isdisjoint(test_speakers), "Speaker leakage: train ∩ test"
assert val_speakers.isdisjoint(test_speakers), "Speaker leakage: val ∩ test"

print("PASS: No speaker leakage between train, validation, and test.")
