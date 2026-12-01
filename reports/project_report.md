# Facial manipulation detection on VidTIMIT and DeepfakeTIMIT

## Study design

The detector predicts whether one prominent face in a short video was manipulated. The negative class consists of VidTIMIT sentence recordings. Each positive example uses the higher-quality DeepfakeTIMIT swap of the same host and utterance. Both classes use the same final H.264 settings. The original material arrived as JPEG sequences and the swaps arrived as compressed videos, so differences inherited from their production pipelines can still influence the model.

| Partition | Speaker pairs | Speakers | Original videos | Manipulated videos | Usable at CRF 23 |
|---|---:|---:|---:|---:|---:|
| Training | 10 | 20 | 100 | 100 | 200/200 |
| Validation | 3 | 6 | 25 | 25 | 50/50 |
| Test | 3 | 6 | 25 | 25 | 50/50 |

The selection used seed 42. Each swap pair, its speakers, and their utterances stayed in one partition. The split was assigned before crop extraction. The test covers six speakers and one manipulation method. It measures generalization to these held-out people under controlled recording conditions.

## Training and threshold

OpenCV sampled up to 16 evenly spaced frames and located the largest frontal face in each. At least four face crops qualified a clip for a verdict. The model received RGB crops at 224 × 224 with ImageNet normalization. A frozen ResNet-18 supplied features to a two-output linear classifier. AdamW trained this head for five epochs on CPU with batch size 32, learning rate 0.001 and seed 42. Training used 3,199 face frames and their mirrored views. Validation used 800 unflipped frames.

Validation F1 for the manipulated class was 0.792, 0.794, 0.794, 0.816 and 0.800 in epoch order. Epoch 4 selected a threshold of 0.503438 on the mean manipulated-class probability per video. Both test encodings and the dashboard use this checkpoint and threshold.

## Compression protocol

How does increased video compression affect detection? Every selected test recording was independently encoded from its source at H.264 CRF 23 and CRF 40 with the same encoder preset and pixel format. All 50 pairs had matching frame counts, dimensions and frame rates. The experiment compares face-detection coverage for all matched videos and classification metrics for the videos scored at both settings. A false positive is an original labeled manipulated. A false negative is a missed swap. ROC-AUC uses the continuous scores.

## Held-out results

| H.264 setting | Coverage | Precision | Recall | F1 | ROC-AUC | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| CRF 23 | 50/50 | 0.613 | 0.760 | 0.679 | 0.750 | 12 | 6 |
| CRF 40 | 50/50 | 0.500 | 1.000 | 0.667 | 0.622 | 25 | 0 |

At CRF 23, the detector correctly classified 13 originals and 19 swaps. At CRF 40, every clip crossed the saved threshold. Recall reached 1.0 because the detector flagged every swap alongside all 25 originals. Coverage stayed at 100% with zero decoding or insufficient-footage exclusions at either setting. The drop in ROC-AUC from 0.750 to 0.622 also indicates weaker ranking on the more compressed clips. These results describe this small paired test and a single trained model.

[Per-video scores](results/videos.csv) · [Full metrics and confusion matrices](results/results.md)

## Presentation clips

Both rows below are held-out host/sentence pairs. Scores are rounded to three decimal places. Click the files from the project folder or select them in the uploader.

| Host and sentence | Original score | Face-swap score | Interpretation |
|---|---:|---:|---|
| mjar0, sx98 | [0.463](../data/timit/original/crf23/mjar0_sx98.mp4) | [0.620](../data/timit/manipulated/crf23/mjar0_sx98_mgwt0.mp4) | The threshold correctly separates this pair. |
| mgwt0, sx99 | [0.758](../data/timit/original/crf23/mgwt0_sx99.mp4) | [0.885](../data/timit/manipulated/crf23/mgwt0_sx99_mjar0.mp4) | Both cross the threshold, illustrating a false alarm. |

## Dashboard verification

A Chrome browser uploaded the held-out mgwt0 original and swap to a fresh copy of the trained app. The scores matched the offline evaluation, and both videos produced 16 usable frames. A face-free MP4 returned insufficient footage and a null score. A corrupt MP4 showed a decode error. After a page reload and a full Streamlit server restart, SQLite still contained exactly the three completed actions. Verification used an isolated database so the user's history starts with their own uploads.

## Sources

- Pavel Korshunov and Sébastien Marcel. *DeepFakes: a New Threat to Face Recognition? Assessment and Detection*, 2018. [Paper](https://arxiv.org/abs/1812.08685) · [DeepfakeTIMIT dataset](https://zenodo.org/records/4068245)
- Conrad Sanderson and Brian C. Lovell. *Multi-Region Probabilistic Histograms for Robust and Scalable Identity Inference*, LNCS 5558, 2009. [VidTIMIT documentation and citation](https://conradsanderson.id.au/vidtimit/)
- Andreas Rössler et al. *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019. The project retains an optional preparation and evaluation route for this dataset. The reported run used TIMIT. [Paper](https://arxiv.org/abs/1901.08971)

