# LST-AI Lesion Segmentation Pipeline

This repository provides a framework to automatically apply [LST-AI](https://github.com/CompImg/LST-AI) lesion segmentation to all images in a BIDS-compliant database. The main script (`run_lst_ai.py`) processes all subjects, checks for the availability of the required images, runs the segmentation, and renames the outputs so that they follow BIDS (Brain Imaging Data Structure) conventions. Additional scripts check processing completeness, collect lesion statistics into a single table, and support visual quality control of the lesion segmentation.

The scripts are written for **LST-AI v2.0.0rc1**. The scripts for LST-AI v1.1.0 are available under the tag `lst-ai-v1.1.0` (`git checkout lst-ai-v1.1.0`).

## Table of Contents

- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Input Data](#input-data)
- [Usage](#usage)
- [Arguments](#arguments)
- [Pipeline Details](#pipeline-details)
- [Outputs](#outputs)
- [Further Scripts](#further-scripts)
- [Quality Control Tool](#quality-control-tool)
- [Changing the LST-AI Version](#changing-the-lst-ai-version)
- [License](#license)

## Repository Structure

```
├── source/
│   ├── run_lst_ai.py          # main pipeline: run LST-AI on the whole BIDS database
│   ├── check_processed.py     # list sessions with missing / available segmentations
│   ├── collect_volumes.py     # collect lesion stats of all sessions in one table
│   └── utils.py               # BIDS helpers and LST-AI version (LSTAI_VERSION)
└── QC/
    └── LST-AI_qc_tool.py      # snapshot generator + web viewer for visual QC
```

## Installation

The pipeline requires Python (>= 3.10) and pandas. In addition, LST-AI v2.0.0rc1 must be installed (https://github.com/CompImg/LST-AI). Since this is a pre-release, pip has to be told the version explicitly:

```bash
pip install lst-ai==2.0.0rc1
```

LST-AI v2 annotates lesions based on a FastSurfer segmentation of the T1w image. The pip install brings its own FastSurfer, so no additional setup is needed.

The scripts should be run from the environment in which LST-AI is installed: `run_lst_ai.py` checks the installed LST-AI version and aborts if it does not match the version the scripts are written for (`LSTAI_VERSION` in `utils.py`). The `lst` command must be available on the `PATH`.

The QC tool additionally requires:

```bash
pip install nibabel numpy matplotlib pandas
```

## Input Data

The pipeline expects a BIDS database with a T1w and a FLAIR image per session. Session folders are optional for `run_lst_ai.py`:

```
<bids_root>/
├── sub-<ID>/
│   └── ses-<ID>/
│       └── anat/
│           ├── sub-<ID>_ses-<ID>_T1w.nii.gz
│           └── sub-<ID>_ses-<ID>_FLAIR.nii.gz
└── sub-<ID>/                      # without session folders
    └── anat/
        ├── sub-<ID>_T1w.nii.gz
        └── sub-<ID>_FLAIR.nii.gz
```

For every T1w image, the matching FLAIR image is found by replacing `_T1w.nii.gz` with `_FLAIR.nii.gz`. T1w images with `GADOLINIUM` in their path are ignored.

## Usage

To run the LST-AI pipeline, use the following command:

```bash
python source/run_lst_ai.py -i /path/to/bids/dataset -n 4 --cpu --clipping 0.5 99.5
```

The results are saved in `/path/to/bids/dataset/derivatives/lst-ai-v2.0.0rc1`. The pipeline can be re-run at any time: sessions that already have a lesion segmentation are skipped, so only new or previously failed sessions are processed.

## Arguments

*    `-i, --input_directory`: (Required) Path to the root folder of the BIDS database.
*    `-n, --number_of_workers`: Number of subjects processed in parallel (default: `os.cpu_count()-1`). Use `-n 1` to run without multiprocessing, which makes debugging easier.
*    `-t, --threads`: Number of threads assigned to one worker, used by LST-AI for image registration (default: 8). The total CPU load is roughly `number_of_workers × threads`.
*    `--cpu`: Process using CPU only (default: GPU, all workers use device 0).
*    `--remove_temp`: Remove the temporary folder containing auxiliary files after processing. The QC tool needs the MNI-space images from this folder, so do not set this flag if you want to use it.
*    `--clipping`: Lower and upper percentile for clipping during standardization of image intensities (default: `0.5 99.5`).
*    `--probability_map`: Save probability maps of the ensemble network and of each individual model. LST-AI saves them in the temp folder, so this flag cannot be combined with `--remove_temp`.
*    `--lesion_threshold`: Minimum lesion volume in mm³. All smaller lesions are removed from the segmentation (default: 0, i.e., no size filtering).

## Pipeline Details

The script performs the following steps:
1.  Version check: Aborts if the installed LST-AI version does not match `LSTAI_VERSION` in `utils.py`.
2.  Availability check: Finds all subjects with at least one session that has a T1w and a FLAIR image but no lesion mask yet. The remaining subjects are skipped.
3.  Segmentation: Runs LST-AI lesion segmentation and annotation (including skull-stripping, registration and FastSurfer segmentation) on the original T1w and FLAIR images of each session without a lesion mask. Subjects are distributed across the parallel workers.
4.  Output handling: Checks whether the segmentation was successful and renames the output files to comply with BIDS conventions. If LST-AI did not produce a lesion mask, the derivatives folder of that session is deleted, so the session is processed again in the next run.

## Outputs

For each session, the following files are saved in the `anat` folder of the derivatives:
*    `sub-<ID>_ses-<ID>_space-FLAIR_label-lesion_mask.nii.gz`: binary lesion mask
*    `sub-<ID>_ses-<ID>_space-FLAIR_desc-annotated_label-lesion_mask.nii.gz`: annotated lesion mask (1: periventricular, 2: juxtacortical, 3: subcortical, 4: infratentorial)
*    `sub-<ID>_ses-<ID>_lesion_stats.csv` and `sub-<ID>_ses-<ID>_annotated_lesion_stats.csv`: number of lesions, number of lesion voxels and lesion volume (mm³), in total and per lesion location

Unless `--remove_temp` is set, the auxiliary files of LST-AI (e.g., skull-stripped and MNI-registered images, probability maps) are kept in the `temp` folder of each session and prefixed with `sub-<ID>_ses-<ID>_`. The QC tool reads the MNI-space T1w, FLAIR and lesion mask from this folder.

```
derivatives/lst-ai-v2.0.0rc1/
└── sub-<ID>/
    └── ses-<ID>/
        ├── anat/   # lesion masks and stats
        └── temp/   # auxiliary files (empty or absent with --remove_temp)
```

## Further Scripts

Both scripts currently expect session folders (`sub-<ID>/ses-<ID>/`).

*    `check_processed.py`: Lists the sessions for which the LST-AI lesion segmentation is missing or available. It checks every T1w image in the database, so sessions without a FLAIR image are listed as missing.

     ```bash
     python source/check_processed.py -i /path/to/bids/dataset -o /path/to/output/folder
     ```

     Writes `lst-ai_cross_missing.csv` and `lst-ai_cross_processed.csv` (columns `subject-ID`, `session-ID`) to the output folder.

*    `collect_volumes.py`: Collects the lesion stats of all sessions in one table.

     ```bash
     python source/collect_volumes.py -i /path/to/bids/dataset -o /path/to/output/folder
     ```

     Writes `lst-ai_lesion_stats.csv` to the output folder, with five rows per session (columns `sub-ID`, `ses-ID`, `Region`, `Num_Lesions`, `Num_Vox`, `Lesion_Volume`). `Region` is `WM` for all lesions and `Periventricular`, `Juxtacortical`, `Subcortical` or `Infratentorial` for the annotated lesions. The output folder defaults to the current working directory.

## Quality Control Tool

`QC/LST-AI_qc_tool.py` supports visual quality control of the lesion segmentation. It generates one PNG snapshot per session and serves a browser-based viewer in which each session can be graded.

### Snapshots

Each snapshot shows three rows: the T1w image, the FLAIR image, and the FLAIR image with the binary lesion mask overlaid. Each column is one axial slice, given as a fraction of the z-axis (default: `0.25 0.35 0.45 0.55 0.65 0.75`, i.e., z = -30 to +66 mm in MNI space, from the pons to the high convexity).

All images are shown in MNI space, where LST-AI segments the lesions. There, T1w, FLAIR and lesion mask are co-registered, and every session is shown at the same anatomical positions. The tool reads them from the `temp` folder of each session:

```
derivatives/lst-ai-v2.0.0rc1/sub-<ID>/ses-<ID>/temp/
├── sub-<ID>_ses-<ID>_space-mni_T1w.nii.gz
├── sub-<ID>_ses-<ID>_space-mni_FLAIR.nii.gz
└── sub-<ID>_ses-<ID>_space-mni_seg-lst.nii.gz    # binary lesion mask
```

These files are only kept when `run_lst_ai.py` runs **without** `--remove_temp`. Sessions without them are skipped. Sessions without session folders (`sub-<ID>/temp/`) are supported.

### Selecting Sessions

By default, all sessions with an LST-AI lesion mask are included. To review a subset, pass a cohort CSV with `--cohort`:

```csv
mr.folder,mr.date
001,2023-04-03
002,20230512
```

*    Subject column: `mr.folder`, `subject`, `sub` or `participant_id`, with or without the `sub-` prefix.
*    Session column (optional): `mr.date`, `session`, `ses` or `date`. Dates (`YYYY-MM-DD`, `YYYY/MM/DD`) are converted to `YYYYMMDD`; other values (e.g., `20230403`, `ses-M24`) are used as they are. Leave it out or empty for datasets without session folders.

### Usage

```bash
# 1. Generate PNG snapshots, manifest.json and the viewer
python QC/LST-AI_qc_tool.py generate --bids-dir /path/to/bids/dataset --output-dir ./qc_output

# 2. Start the interactive viewer
python QC/LST-AI_qc_tool.py serve --output-dir ./qc_output

# Or both in one step
python QC/LST-AI_qc_tool.py run --bids-dir /path/to/bids/dataset --output-dir ./qc_output
```

Arguments of `generate` and `run`:
*    `--bids-dir`: (Required) Root folder of the BIDS database.
*    `--cohort`: Cohort CSV file (see above). Default: all sessions with a lesion mask.
*    `--lstai-version`: Name of the LST-AI derivatives folder (default: `lst-ai-v<LSTAI_VERSION>` from `utils.py`, currently `lst-ai-v2.0.0rc1`).
*    `--slices`: Axial slice positions as fractions of the z-axis (default: `0.25 0.35 0.45 0.55 0.65 0.75`).
*    `--mask-alpha`: Opacity of the lesion mask overlay (default: 0.6).
*    `--force`: Regenerate snapshots that already exist (by default, existing PNGs are reused).

Arguments of `serve` and `run`:
*    `--port`: HTTP port of the viewer (default: 8766).
*    `--host`: Address the viewer listens on (default: `127.0.0.1`, i.e., only this machine). Use `0.0.0.0` to allow access from other machines; note that the viewer has no authentication.
*    `--no-browser`: Do not open a browser tab automatically.

All subcommands accept `--output-dir` (default: `./qc_output`).

### Viewer

The viewer runs at `http://localhost:8766`. For each session, the T1w image, the FLAIR image and the lesion segmentation (Lesion) are graded as Good, Bad or Unsure, with an optional comment.

*    Keyboard shortcuts: `←`/`→` (or `↑`/`↓`) to navigate, `1`/`2`/`3` to set all grades to Good/Bad/Unsure. After a session is fully graded, the viewer jumps to the next ungraded session.
*    Filters: All, Unlabeled, Labeled, Has Bad, Has Unsure.
*    Export: The `CSV` button downloads all grades (columns `key`, `sub`, `ses`, `T1w`, `FLAIR`, `Lesion`, `comment`; grades are coded as 1 = Good, 0 = Bad, -1 = Unsure).

To review snapshots that were generated on a remote server, start the viewer there with `--no-browser` and forward the port: `ssh -L 8766:localhost:8766 <user>@<server>`, then open `http://localhost:8766` locally.

### Output Folder

```
qc_output/
├── images/                       # one PNG snapshot per session
├── manifest.json                 # list of sessions shown in the viewer
├── index.html                    # viewer
├── qc_labels.json                # grades and comments, saved on every change
└── qc_labels_backup_<time>.json  # backup of the grades every 100 saves
```

Grades are kept in `qc_labels.json` when `generate` is run again, so new sessions can be added to an ongoing review.

## Changing the LST-AI Version

The LST-AI version is set in one place, `LSTAI_VERSION` in `source/utils.py`. It determines the version that `run_lst_ai.py` requires and the name of the derivatives folder (`lst-ai-v<version>`), so results of different LST-AI versions never end up in the same folder. For the QC tool, pass the matching folder name with `--lstai-version`.

## License

This project is licensed under the MIT License, see [LICENSE](LICENSE).
