# Project Saraswati

A multilingual speech-to-speech translation system for Kannada, Hindi,
English, Tamil, and Telugu with speaker identity preservation.

## Core flow

Input audio → ASR → translation → speaker embedding → multilingual TTS → output audio

## Rule

No third-party AI inference APIs and no pretrained AI checkpoints.
Core models will be trained from randomly initialized weights.
