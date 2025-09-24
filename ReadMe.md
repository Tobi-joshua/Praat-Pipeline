# 🧠 PraatProject – Automated Speech Chunking, Labeling & ARPABET Conversion

Welcome to **PraatProject** — a complete pipeline for automating speech analysis workflows with **Praat** and **Python**.  
This repository helps you go from raw audio files to **syllable-level labeled datasets** with **ARPABET phoneme transcriptions**, ready for training, linguistic analysis, or speech technology applications.

---

## 🚀 Features

- 🎙️ **Automatic syllable segmentation** from audio recordings (via Praat TextGrids or scripts)  
- 🏷️ **Syllable labeling** — manually or automatically  
- 🔊 **Tone detection (high/low)** *(optional, customizable)*  
- 🔤 **ARPABET conversion** from custom label mappings  
- 📁 **Manifest CSV export** — perfect for ML training or corpus building  
- 🧠 **Supports large datasets** with nested folders (`sentence1/`, `sentence2/`, etc.)

---

## 📁 Project Structure
PraatProject/
├─ auto_label_and_export.py # Main script: cut, label, and export audio chunks
├─ map_to_arpabet.py # Converts labels to ARPABET phonemes
├─ arpabet_map.json # Custom phoneme mapping file
├─ requirements.txt # Python dependencies
└─ README.md # Documentation


Your processed dataset will look like:

syllables/
├─ sentence1/
│ ├─ Sentence1.wav
│ ├─ Sentence1.TextGrid
│ ├─ extracted_labels/ # Chunked + original labels
│ └─ arpabet_db/ # Chunked + ARPABET names 
│ └─ manifest.csv
├─ sentence2/
│ └─ ...
└─ ...


---

## ⚙️ Installation

Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/Tobi-joshua/Praat-Pipeline.git
cd PraatProject
```
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install -r requirements.txt


Make sure you also have Praat installed:
👉 https://www.fon.hum.uva.nl/praat/

🔧 Usage
1️⃣ Automatic chunking and labeling

To process a folder containing audio + TextGrid files:

python3 auto_label_and_export.py "/path/to/syllables"


This script will segment audio into labeled chunks based on TextGrid files.

It creates two folders per sentence:

extracted_labels/ – Original labels

arpabet_db/ – Final chunks after phoneme mapping

2️⃣ Run in fully automatic mode

If you want the script to automatically guess labels and export without interaction:

python3 auto_label_and_export.py "/path/to/syllables" --auto

3️⃣ Convert labels to ARPABET

Once chunks are generated, run the mapping script:

python3 map_to_arpabet.py "/path/to/syllables"


This will use arpabet_map.json to rename files and generate manifest.csv inside each folder.

📄 ARPABET Mapping

The mapping file arpabet_map.json defines how syllable labels are converted to ARPABET phonemes.
Example:

{
  "lam": "L-AH1-M",
  "yee": "Y-IY1",
  "puug": "P-UW1-G"
}


You can add or edit mappings as needed before running map_to_arpabet.py.

🧪 Example Workflow
# 1. Segment & label syllables
python3 auto_label_and_export.py "/mnt/c/Users/User/OneDrive/Desktop/syllables"

# 2. Convert all syllable labels to ARPABET
python3 map_to_arpabet.py "/mnt/c/Users/User/OneDrive/Desktop/syllables"


✅ Result: Your dataset will be chunked, labeled, phonemically transcribed, and ready for machine learning, linguistic analysis, or further processing.

📊 Output: Manifest File

Each arpabet_db/manifest.csv contains structured metadata for downstream tasks:

| filename    | label | arpabet |
| ----------- | ----- | ------- |
| Ra3\_01.wav | Ra3   | R-AA3   |
| lam\_02.wav | lam   | L-AH1-M |
| yee\_03.wav | yee   | Y-IY1   |


🧑‍💻 Contributing

Contributions are welcome!

💡 Add new ARPABET mappings

🛠️ Improve tone detection

🧪 Add support for new languages or annotation tiers

Open an issue or submit a pull request if you have improvements.

📜 License

This project is licensed under the MIT License.
See the LICENSE
 file for more information.

🙌 Acknowledgments

Praat
 – for speech analysis and annotation

Librosa
 – for audio processing

Matplotlib
 – for spectrogram visualization