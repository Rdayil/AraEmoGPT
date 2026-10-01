# Ethical Considerations

This document mirrors the Ethical Issues section of the paper and provides
additional guidance for responsible use of AraEmoGPT.

## Demographic and dialectal bias

AraEmoGPT is trained primarily on Saudi-dialect Arabic data (ArPanEmo).
The model may produce systematically different outcomes for speakers of
Levantine, Egyptian, Moroccan, or Iraqi Arabic. Deployment in mental health
monitoring, customer service analytics, or any high-stakes application must
be preceded by dialect-stratified fairness audits. Future work explicitly
targets extension to Moroccan, Egyptian, Iraqi, and Levantine Arabic corpora.

## Informed consent

Emotion recognition infers a sensitive personal attribute. Any production
deployment must obtain explicit, informed consent from users whose speech
or text will be analysed. Users must be told what data is collected, how
long it is retained, and for what purpose emotion labels will be used.

## Clinical applications

AraEmoGPT is a research prototype. In mental health applications, automated
emotion recognition must function as a complementary aid to — not a
replacement for — qualified clinical evaluation. No clinical decision
should be made solely on the basis of model output.

## Synthetic speech

ArPanEmo evaluation results are obtained on TTS-synthesized audio. These
results reflect synthetic acoustic conditions and should NOT be represented
as performance on natural Arabic conversational speech.

## Fairness audits

Prior to any deployment, the following audits should be conducted:
- Per-dialect WA and UAR across Gulf, Levantine, Hijazi, and MSA speakers.
- Per-speaker-gender WA and UAR.
- Per-age-group analysis where speaker metadata is available.

## Data minimization

This repository does not redistribute any licensed dataset. All datasets
must be obtained directly from their original sources (see DATASET_LICENSES.md).
