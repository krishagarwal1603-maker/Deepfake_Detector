# Deepfake Video Detector

Upload a short MP4 or a JPEG, PNG, or WebP photo with one prominent face. Preview it and click **Analyze video** or **Analyze photo**. Videos show the mean manipulation score and a frame-by-frame chart. Photos show a single score for the largest detected face. Analysis History stores completed actions in local SQLite. Inference runs on CPU.

Photo results are experimental. They reuse the face classifier and cutoff validated on videos. Photos are limited to 20 megapixels and 100 MiB. If the detector finds no face, the history entry shows **No face detected** and leaves the score blank.

The project includes the trained TIMIT checkpoint at `artifacts/detector.pt`, so you can run the dashboard after installing dependencies. On 50 identity-disjoint test videos at CRF 23 it achieved F1 0.679 and ROC-AUC 0.750. At CRF 40 it classified every clip as manipulated. See the [measured report](reports/project_report.md).

For the live demo, upload `data/timit/original/crf23/mjar0_sx98.mp4` followed by `data/timit/manipulated/crf23/mjar0_sx98_mgwt0.mp4`. The demo recordings come from the research datasets and are prepared locally using the commands below. You can also try the dashboard with your own MP4 or photo.

## Run on Windows

Use 64-bit Python 3.11–3.13. Open PowerShell in the project folder. If the local `.venv` already exists, use its Python directly.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Remove-Item Env:DEEPFAKE_TEST_STUB -ErrorAction SilentlyContinue
.\.venv\Scripts\python -m streamlit run app.py --theme.base dark --theme.primaryColor "#60A5FA"
```

With an activated environment the launch command is:

```powershell
python -m streamlit run app.py --theme.base dark --theme.primaryColor "#60A5FA"
```

The trained dashboard loads `artifacts/detector.pt` locally. A clean checkout without local data or weights requires the rebuild below. Uploads are limited to 100 MiB. H.264 MP4 is recommended for previews. Files with fewer than four usable face frames receive **Insufficient face footage** with an empty score. Invalid input or a missing checkpoint produces an error. Only completed clicks enter `analysis_history.db`, including insufficient-footage results. The table stores UTC time, filename, verdict, score and usable frame count, alongside a numeric primary key.

## Dataset and split

VidTIMIT provides original sentence recordings as ordered JPEGs. DeepfakeTIMIT provides swaps of these recordings in AVI format. This project uses the higher-quality face-swap release and pairs by the host speaker and sentence ID. The two quality releases represent different generator resolutions. The compression experiment uses independent H.264 encodes of the same source recording.

The 32 speakers form 16 reciprocal swap pairs. With seed 42, 10 pairs go to training, three to validation and three to testing. The defaults take 100, 25 and 25 recordings respectively. Each selected recording contributes an original and a matching swap. Sampling rotates among speakers so small subsets have broad identity coverage. A manifest records the class, both relevant IDs, split, path, frame indices, usable count and status. Training and evaluation check identity overlap. A trained checkpoint also records its development identities.

DeepfakeTIMIT and VidTIMIT are public downloads. Review their terms before sharing data or derived material. Local downloads, converted videos, face crops, and analysis databases are excluded from Git. Cite both dataset papers in presentations and reports. [DeepfakeTIMIT official release and license](https://zenodo.org/records/4068245) · [VidTIMIT official release](https://zenodo.org/records/158963) · [Original dataset documentation](https://conradsanderson.id.au/vidtimit/)

## Rebuild the trained project

Install FFmpeg with the libx264 encoder and make `ffmpeg` and `curl` available on PATH. Windows includes curl. FFmpeg is used for dataset preparation. Allow several GB of free disk space for archives, clips, and cached training faces. The first training run downloads the pretrained ImageNet weights if they are absent from the PyTorch cache.

```powershell
winget install --id Gyan.FFmpeg -e
# Open a fresh PowerShell after installing FFmpeg.
.\.venv\Scripts\python download_timit.py
.\.venv\Scripts\python prepare_data.py --train-limit 100 --val-limit 25 --test-limit 25 --seed 42
.\.venv\Scripts\python train.py --epochs 5 --batch-size 32 --lr 0.001 --device auto --seed 42
.\.venv\Scripts\python evaluate.py --compare-compression
```

- **Download.** The downloader checks the publisher's MD5 for the swap archive and each matching original speaker ZIP. Restarting reuses verified downloads.
- **Prepare.** Each original JPEG sequence and swap AVI is encoded to silent, browser-playable H.264 at CRF 23. Test clips also receive a CRF 40 encode directly from the same source. `--train-limit`, `--val-limit`, and `--test-limit` are per class, before face filtering. Set a limit to zero to use every available recording for that split.
- **Detect faces.** Sample up to 16 distinct frames, keep the largest frontal face per frame, add a 15% margin, then convert BGR to RGB and resize to 224 × 224. Training, evaluation and the dashboard use the same crop logic and ImageNet normalization.
- **Train.** Freeze a pretrained ResNet-18 backbone and its batch-normalization statistics. Cache features for original and horizontally flipped training crops. Each epoch randomly chooses one view per crop, then fits the two-output head using AdamW and cross-entropy. Validation uses unflipped crops. Mean frame probabilities give one score per video. The highest validation video F1 selects both epoch and threshold, with the earliest epoch winning a tie. CPU and CUDA training are supported. CUDA requires compatible PyTorch and TorchVision wheels. [PyTorch installation options](https://pytorch.org/get-started/previous-versions/)
- **Evaluate.** Use the same manifest and saved checkpoint. Coverage includes every selected test video. Compute precision, recall, F1, ROC-AUC and confusion matrices on scored videos. Compare CRF 23 and 40 on identities and recordings held fixed. Coverage uses all matched clips and paired classification metrics use jointly scored clips. Read the generated [results](reports/results/results.md) and [per-video scores](reports/results/videos.csv).

## Presentation checklist

1. Open the dashboard and upload one original and its swap from the held-out test manifest. Show the preview, verdict and score chart after each click.
2. Explain that the model learned from these training examples. Unfamiliar manipulations, higher compression, and poor lighting may affect its estimates. Controlled recordings and a single face-swap method limit generalization.
3. Upload a face-free clip and a damaged MP4. Show the insufficient-footage outcome and the decode error.
4. Open Analysis History and restart the app. Each completed click should still appear once.
5. Open the [project report](reports/project_report.md) and explain coverage, false alarms, missed swaps and the measured compression effect.

For an isolated interface demo, run `scripts/make_demo_clips.py` and set `$env:DEEPFAKE_TEST_STUB="1"` before launch. That mode displays a warning, uses brightness scores and writes a separate test history. Clear the variable before using the trained model.

## Optional FaceForensics++ compatibility

For the original FF++ experiment, read the terms and submit the access form. After approval, place the provided downloader in the project folder. Use its supplied filename and verify its options. The commands below assume an activated environment. Partial downloads via `--num_videos` may omit a class from an official split. Preparation checks coverage before extraction. [Official dataset instructions](https://github.com/ondyari/FaceForensics/tree/master/dataset) · [Access form](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform)

```powershell
python download-FaceForensics.py -h
foreach ($compression in "c23","c40") {
    python download-FaceForensics.py data/faceforensics -d original -c $compression -t videos
    python download-FaceForensics.py data/faceforensics -d Deepfakes -c $compression -t videos
}
New-Item -ItemType Directory -Force data/splits | Out-Null
foreach ($split in "train","val","test") {
    Invoke-WebRequest "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/$split.json" -OutFile "data/splits/$split.json"
}
python prepare_data.py --format faceforensics --output data/prepared-ff
python train.py --prepared data/prepared-ff --checkpoint artifacts/ff.pt
python evaluate.py --format faceforensics --manifest data/prepared-ff/manifest.csv --checkpoint artifacts/ff.pt --output reports/results-ff --compare-compression
```

## References

- Pavel Korshunov and Sébastien Marcel. *DeepFakes: a New Threat to Face Recognition? Assessment and Detection*, 2018. [Paper](https://arxiv.org/abs/1812.08685)
- Conrad Sanderson and Brian C. Lovell. *Multi-Region Probabilistic Histograms for Robust and Scalable Identity Inference*, LNCS 5558, 2009. [Author's publication information](https://conradsanderson.id.au/vidtimit/)
- Andreas Rössler et al. *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019. [Paper](https://arxiv.org/abs/1901.08971)

