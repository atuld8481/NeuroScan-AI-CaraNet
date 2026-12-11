# NeuroScan AI – Brain Tumor Segmentation using CaraNet V2

An AI-powered brain MRI segmentation application built using **Deep Learning, PyTorch, CaraNet V2, and Streamlit**. The application helps visualize predicted brain tumor regions from MRI scans through segmentation masks, overlays, probability heatmaps, and downloadable PDF reports.

## 🚀 Live Demo

**Try the application:**  
https://neuroscan-ai-caranet-xfwe2pwwu2ptthvjezlymk.streamlit.app/

**GitHub Repository:**  
https://github.com/atuld8481/NeuroScan-AI-CaraNet

**Pretrained Model:**  
https://huggingface.co/AtulDubey22/neuroscan-caranet-v2

---

## 📌 Project Overview

NeuroScan AI is a deep learning-based medical image analysis prototype designed for brain tumor segmentation from MRI scans.

It uses an adapted **CaraNet V2 architecture** implemented in PyTorch to generate segmentation predictions. The application provides an interactive dashboard where users can upload MRI data, run model inference, visualize segmentation results, and generate downloadable PDF reports.

The model checkpoint is hosted on Hugging Face and is automatically downloaded when required, keeping large model files separate from the GitHub source repository.

## ✨ Key Features

- **AI-Based Segmentation:** Brain tumor segmentation using the CaraNet V2 deep learning model.
- **MRI Image Analysis:** Upload and process supported brain MRI inputs.
- **Segmentation Visualization:** View original MRI images and predicted segmentation masks.
- **Overlay Visualization:** Compare MRI images with predicted tumor regions.
- **Probability Heatmap:** Visualize model prediction probabilities.
- **Interactive Dashboard:** User-friendly interface developed using Streamlit.
- **PDF Report Generation:** Generate and download reports containing analysis details and visualizations.
- **Automated Model Download:** Retrieve pretrained model weights from Hugging Face.
- **Cloud Deployment:** Publicly accessible application hosted on Streamlit Community Cloud.

## 🧠 Deep Learning Model

The project uses an adapted **CaraNet V2 architecture** for medical image segmentation.

| Component | Description |
|---|---|
| Model | CaraNet V2 |
| Framework | PyTorch |
| Application | Brain MRI Segmentation |
| Input Resolution | 352 × 352 |
| Output | Predicted segmentation mask |
| Model Parameters | Approximately 46.64 million |
| Model Checkpoint | Hugging Face Hub |

The model processes MRI input channels and produces a segmentation prediction that can be visualized through the application.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architecture | CaraNet V2 |
| Web Framework | Streamlit |
| Image Processing | OpenCV, NumPy, Pillow |
| Medical Imaging | NiBabel |
| Visualization | Matplotlib, Plotly |
| PDF Generation | ReportLab |
| Model Hosting | Hugging Face Hub |
| Version Control | Git and GitHub |
| Deployment | Streamlit Community Cloud |

## ⚙️ System Architecture

```text
       User
        |
        v
   Streamlit Dashboard
        |
        v
   Upload Brain MRI
        |
        v
   MRI Preprocessing
        |
        v
   CaraNet V2 Model
        |
        v
   Segmentation Prediction
        |
        v
   Result Visualization
        |
        +----------------------+
        |                      |
        v                      v
  MRI Visualizations       PDF Report
        |                      |
        +----------+-----------+
                   |
                   v
             User Output
```

**Model Hosting:** The pretrained checkpoint is hosted separately on Hugging Face and downloaded automatically by the application when a local checkpoint is unavailable.

## 📂 Project Structure

```text
NeuroScan-AI-CaraNet/
│
├── neuroscan_app.py
├── CaraNet.py
├── requirements.txt
├── README.md
├── LICENSE
│
├── lib/
│   ├── axial_atten.py
│   ├── context_module.py
│   ├── conv_layer.py
│   ├── partial_decoder.py
│   └── self_attention.py
│
├── pretrain/
│   ├── Res2Net_v1b.py
│   └── ResNet.py
│
├── utils/
│   ├── dataloader.py
│   ├── format_conversion.py
│   └── utils.py
│
└── .streamlit/
    └── config.toml
```

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/atuld8481/NeuroScan-AI-CaraNet.git

cd NeuroScan-AI-CaraNet
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run neuroscan_app.py
```

The application will be available at:

```text
http://localhost:8501
```

The pretrained model checkpoint is automatically downloaded from Hugging Face if it is not available locally.

## ☁️ Deployment

The application is deployed using:

- **GitHub:** Source code and project version control.
- **Hugging Face Hub:** Pretrained model checkpoint hosting.
- **Streamlit Community Cloud:** Web application hosting.

This deployment approach keeps the large model checkpoint separate from the GitHub repository.

## 📊 Output and Reporting

The application provides:

- Original MRI visualization.
- Predicted tumor segmentation.
- MRI segmentation overlay.
- Prediction probability heatmap.
- Analysis details and segmentation statistics.
- Downloadable PDF report.

Dice Score is meaningful as a comparison metric only when a suitable ground-truth segmentation mask is provided.

## 🧪 Sample Test Data

Want to try NeuroScan AI?

Download the sample MRI test files from the [`sample_data`](./sample_data/) folder.

1. Download the sample MRI `.npy` file.
2. Open the [Live NeuroScan AI Application](https://neuroscan-ai-caranet-xfwe2pwwu2ptthvjezlymk.streamlit.app/).
3. Upload the MRI file and run segmentation.
4. Optionally upload the ground-truth mask to evaluate the prediction using Dice Score.

These sample files are provided for research and educational demonstration.

## ⚠️ Disclaimer

NeuroScan AI is a research and educational prototype. Its predictions are generated by an artificial intelligence model and are not intended for clinical diagnosis, treatment decisions, or replacement of professional medical evaluation.

## 👨‍💻 Author

**Atul Dhar Dubey**  
M.Tech – Biological Sciences and Bioengineering  
Indian Institute of Technology Kanpur

**GitHub:** https://github.com/atuld8481

---

⭐ If you find this project interesting, feel free to explore the repository and try the live demo.
