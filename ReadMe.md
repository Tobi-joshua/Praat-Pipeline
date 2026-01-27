# PraatProject – Automated Speech Chunking, Labeling & ARPABET Conversion 🎧

PraatProject is a pipeline for automating speech analysis workflows using Praat and Python.  
It processes raw audio files into syllable-level labeled datasets with ARPABET phoneme
transcriptions for use in training, linguistic analysis, or speech technology applications.

## Features ⚙️

- Automatic syllable segmentation from audio recordings using Praat TextGrids
- Manual or automatic syllable labeling
- Optional tone detection (high/low)
- ARPABET conversion from custom label mappings 🔤
- Manifest CSV export for machine learning or corpus building 📄
- Support for large datasets with nested folder structures 📁

## Project Structure 🗂️

PraatProject/
├─ auto_label_and_export.py      📝  # Main script: chunk, label, and export audio
├─ map_to_arpabet.py             🔤  # Converts labels to ARPABET phonemes
├─ arpabet_map.json              📄  # Custom phoneme mapping file
├─ requirements.txt              📦  # Python dependencies
└─ README.md                     📘  # Documentation

Processed datasets follow this structure:

syllables/
├─ sentence1/
│  ├─ Sentence1.wav              🎵
│  ├─ Sentence1.TextGrid         🗂️
│  ├─ extracted_labels/          🏷️  # Chunked audio with original labels
│  ├─ arpabet_db/                🔡  # Chunked audio with ARPABET labels
│  └─ manifest.csv               📊
├─ sentence2/
│  └─ ...
└─ ...


## Installation 🧩

Clone the repository and create a virtual environment:

git clone https://github.com/Tobi-joshua/Praat-Pipeline.git
cd PraatProject

python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

pip install -r requirements.txt

Praat must also be installed separately:
https://www.fon.hum.uva.nl/praat/

## Usage ▶️

### Automatic chunking and labeling

Process a directory containing audio and TextGrid files:

python3 auto_label_and_export.py "/path/to/syllables"

This script segments audio into labeled chunks based on TextGrid annotations.
For each sentence, two folders are created:

- extracted_labels/ – audio chunks with original labels
- arpabet_db/ – audio chunks after ARPABET mapping

### Fully automatic mode 🤖

To run without interactive labeling:

python3 auto_label_and_export.py "/path/to/syllables" --auto

### Convert labels to ARPABET 🔠

After chunking is complete, convert labels using the mapping file:

python3 map_to_arpabet.py "/path/to/syllables"

This uses arpabet_map.json and generates a manifest.csv inside each sentence folder.

## ARPABET Mapping 🔎

The file arpabet_map.json defines how syllable labels are mapped to ARPABET phonemes.

Example:

{
  "lam": "L-AH1-M",
  "yee": "Y-IY1",
  "puug": "P-UW1-G"
}

Mappings can be modified or extended before running the conversion script.

## Example Workflow 🧪

# Segment and label syllables
python3 auto_label_and_export.py "/mnt/c/Users/User/OneDrive/Desktop/syllables"

# Convert labels to ARPABET
python3 map_to_arpabet.py "/mnt/c/Users/User/OneDrive/Desktop/syllables"

The result is a dataset that is chunked, labeled, phonemically transcribed, and ready for
machine learning or linguistic analysis.

## Output: Manifest File 📊

Each arpabet_db/manifest.csv contains structured metadata:

| filename     | label | arpabet |
|--------------|-------|---------|
| Ra3_01.wav   | Ra3   | R-AA3   |
| lam_02.wav   | lam   | L-AH1-M |
| yee_03.wav   | yee   | Y-IY1   |

## Contributing 🤝

Contributions are welcome. Possible areas include:

- Extending ARPABET mappings
- Improving tone detection
- Adding support for additional languages or annotation tiers

Submit a pull request or open an issue for proposed changes.

## License 📜

This project is licensed under the MIT License.
See the LICENSE file for details.

## Acknowledgments 🙏

Praat – speech analysis and annotation  
Librosa – audio processing  
Matplotlib – spectrogram visualization
