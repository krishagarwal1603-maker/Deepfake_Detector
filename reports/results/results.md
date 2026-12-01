# Held-out video results

Subset from manifest.csv: 25 original and 25 manipulated videos. Fixed validation threshold 0.50343822.

## crf23 test set

50/50 scored (100.0%), 0 insufficient, 0 decode errors.

Scored videos: 50. Precision 0.6129, recall 0.7600, F1 0.6786, ROC-AUC 0.7504. Flagged 12 original videos and missed 6 manipulated videos.

![crf23 test videos](confusion_crf23.png)

## How does increased video compression affect detection?

50 matched video IDs, 0 missing counterparts.

### crf23

Matched coverage: 50/50 scored (100.0%), 0 insufficient, 0 decode errors.

Scored videos: 50. Precision 0.6129, recall 0.7600, F1 0.6786, ROC-AUC 0.7504. Flagged 12 original videos and missed 6 manipulated videos.

![crf23 jointly scored videos](common_crf23.png)

### crf40

Matched coverage: 50/50 scored (100.0%), 0 insufficient, 0 decode errors.

Scored videos: 50. Precision 0.5000, recall 1.0000, F1 0.6667, ROC-AUC 0.6224. Flagged 25 original videos and missed 0 manipulated videos.

![crf40 jointly scored videos](common_crf40.png)

Positive class: manipulated. Undefined precision or recall is reported as zero. ROC-AUC uses continuous mean scores.