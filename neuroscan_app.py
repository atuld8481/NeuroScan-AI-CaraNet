
import os
import io
import tempfile
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import cv2
import nibabel as nib

from PIL import Image
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

# =========================================================
# CONFIGURATION
# =========================================================

APP_TITLE = "NeuroScan AI"
MODEL_NAME = "CaraNet V2"

BASE_DIR = Path(__file__).resolve().parent

LOCAL_CHECKPOINT_PATH = (
    BASE_DIR / "CaraNet-BraTS-v2" / "CaraNet-best.pth"
)

HF_REPO_ID = "AtulDubey22/neuroscan-caranet-v2"
HF_FILENAME = "CaraNet-best.pth"

MODEL_DIR = str(BASE_DIR)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE = 352

st.set_page_config(
    page_title="NeuroScan AI | CaraNet V2",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
.stApp {
    background: #07111f;
    color: #e8f1ff;
}
section[data-testid="stSidebar"] {
    background: #0c1b2d;
}
h1, h2, h3 {
    color: #eaf3ff !important;
}
p, label, span {
    color: #c6d6e9;
}
div[data-testid="stMetric"] {
    background: #10243a;
    border: 1px solid #1d4264;
    padding: 15px;
    border-radius: 12px;
}
div.stButton > button,
div.stDownloadButton > button {
    background: #0875e1;
    color: white;
    border: none;
    border-radius: 8px;
}
div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background: #1595ff;
    color: white;
}
hr {
    border-color: #24415e;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():

    import sys
    sys.path.insert(0, MODEL_DIR)

    from CaraNet import caranet

    # Prefer local checkpoint; download from Hugging Face if absent.
    checkpoint_path = LOCAL_CHECKPOINT_PATH

    if not checkpoint_path.exists():
        from huggingface_hub import hf_hub_download

        st.info("Downloading CaraNet V2 model. Please wait...")

        checkpoint_path = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=HF_FILENAME,
                repo_type="model"
            )
        )

    model = caranet().to(DEVICE)

    checkpoint = torch.load(
        str(checkpoint_path),
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):
        state = checkpoint.get(
            "state_dict",
            checkpoint.get("model", checkpoint)
        )
    else:
        state = checkpoint

    state = {
        k.replace("module.", "", 1) if k.startswith("module.") else k: v
        for k, v in state.items()
    }

    model.load_state_dict(state)
    model.eval()

    return model


# =========================================================
# FILE READING
# Internal volume format: (Z, 3, H, W)
# Channels: T1ce, T2, FLAIR
# =========================================================

def load_npy_volume(array):

    array = np.asarray(array)

    if array.ndim == 2:
        raise ValueError(
            "Single-channel 2D image received. "
            "CaraNet V2 expects 3 MRI channels."
        )

    # One slice: (3,H,W)
    if array.ndim == 3:

        if array.shape[0] == 3:
            return array[np.newaxis, ...].astype(np.float32)

        if array.shape[-1] == 3:
            return np.transpose(
                array, (2, 0, 1)
            )[np.newaxis, ...].astype(np.float32)

        raise ValueError(
            "Unsupported NPY shape. Expected (3,H,W) or (H,W,3)."
        )

    # Volume: (3,H,W,Z)
    if array.ndim == 4:

        if array.shape[0] == 3:
            return np.transpose(
                array, (3, 0, 1, 2)
            ).astype(np.float32)

        # Volume: (H,W,Z,3)
        if array.shape[-1] == 3:
            return np.transpose(
                array, (2, 3, 0, 1)
            ).astype(np.float32)

        raise ValueError(
            "Unsupported 4D NPY shape. "
            "Expected (3,H,W,Z) or (H,W,Z,3)."
        )

    raise ValueError("Unsupported NPY dimensions.")


def load_nifti_volume(uploaded_file):

    suffix = ".nii.gz" if uploaded_file.name.endswith(".nii.gz") else ".nii"

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix, delete=False
        ) as temp:
            temp.write(uploaded_file.getvalue())
            temp_path = temp.name

        nii = nib.load(temp_path)
        data = nii.get_fdata().astype(np.float32)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    if data.ndim != 4:
        raise ValueError(
            "NIfTI input must be 4D with 3 MRI modalities."
        )

    # Common NIfTI format: (X,Y,Z,3) or (X,Y,Z,4)
    if data.shape[-1] in (3, 4):

        if data.shape[-1] == 4:
            data = data[..., 1:4]

        return np.transpose(
            data, (2, 3, 0, 1)
        ).astype(np.float32)

    # Alternative: (3,X,Y,Z) or (4,X,Y,Z)
    if data.shape[0] in (3, 4):

        if data.shape[0] == 4:
            data = data[1:4]

        return np.transpose(
            data, (3, 0, 1, 2)
        ).astype(np.float32)

    raise ValueError(
        "Could not identify the 3 MRI modality channels. "
        "Expected 3 or 4 channels."
    )


# =========================================================
# OPTIONAL GROUND-TRUTH MASK
# =========================================================

def load_mask_file(uploaded_file):

    if uploaded_file is None:
        return None

    if uploaded_file.name.endswith(".npy"):

        mask = np.load(
            io.BytesIO(uploaded_file.getvalue()),
            allow_pickle=False
        )

    elif uploaded_file.name.endswith((".nii", ".nii.gz")):

        suffix = ".nii.gz" if uploaded_file.name.endswith(".nii.gz") else ".nii"

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=suffix, delete=False
            ) as temp:
                temp.write(uploaded_file.getvalue())
                temp_path = temp.name

            mask = nib.load(temp_path).get_fdata()

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    else:
        raise ValueError("Unsupported mask file.")

    return np.asarray(mask)


def get_mask_slice(mask, slice_index, expected_shape):

    if mask is None:
        return None

    if mask.ndim == 2:
        current = mask

    elif mask.ndim == 3:
        if slice_index >= mask.shape[2]:
            return None
        current = mask[:, :, slice_index]

    else:
        return None

    current = (current > 0).astype(np.uint8)

    return cv2.resize(
        current,
        (expected_shape[1], expected_shape[0]),
        interpolation=cv2.INTER_NEAREST
    )


# =========================================================
# VERIFIED V2 PREPROCESSING
# =========================================================

def preprocess_image(image):

    image = image.astype(np.float32)
    processed = np.zeros((3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)

    for channel in range(3):

        current = image[channel]

        low = np.percentile(current, 1)
        high = np.percentile(current, 99)

        current = np.clip(current, low, high)

        mn = current.min()
        mx = current.max()

        current = (current - mn) / (mx - mn + 1e-8)

        processed[channel] = cv2.resize(
            current,
            (INPUT_SIZE, INPUT_SIZE),
            interpolation=cv2.INTER_LINEAR
        )

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )[:, None, None]

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )[:, None, None]

    processed = (processed - mean) / std

    tensor = torch.from_numpy(
        processed
    ).unsqueeze(0).float().to(DEVICE)

    return tensor


# =========================================================
# INFERENCE
# =========================================================

def run_inference(model, image):

    tensor = preprocess_image(image)

    with torch.no_grad():

        outputs = model(tensor)

        logits = (
            outputs[0]
            if isinstance(outputs, (tuple, list))
            else outputs
        )

        probability = torch.sigmoid(logits)[0, 0]

    probability = probability.cpu().numpy()

    # Resize raw sigmoid probabilities to native dimensions.
    probability = cv2.resize(
        probability,
        (image.shape[2], image.shape[1]),
        interpolation=cv2.INTER_LINEAR
    )

    return np.clip(probability, 0, 1)


# =========================================================
# VISUALIZATION
# =========================================================

def create_rgb_image(image):

    # FLAIR channel as grayscale MRI background.
    flair = image[2].astype(np.float32)

    low, high = np.percentile(flair, [1, 99])
    flair = np.clip(flair, low, high)

    flair = (
        (flair - flair.min()) /
        (flair.max() - flair.min() + 1e-8)
    )

    gray = (flair * 255).astype(np.uint8)

    return np.stack([gray, gray, gray], axis=-1)


def create_overlay(image, prediction, opacity):

    base = create_rgb_image(image)

    colored_mask = np.zeros_like(base)
    colored_mask[prediction > 0] = [0, 180, 255]

    overlay = base.copy()

    selected = prediction > 0

    overlay[selected] = (
        (1 - opacity) * base[selected] +
        opacity * colored_mask[selected]
    ).astype(np.uint8)

    return overlay


def create_probability_map(probability):

    prob_uint8 = (
        np.clip(probability, 0, 1) * 255
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        prob_uint8,
        cv2.COLORMAP_JET
    )

    return cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )


# =========================================================
# PDF REPORT
# =========================================================




def create_pdf_report(
    slice_number,
    threshold,
    tumor_pixels,
    tumor_percentage,
    dice_score=None,
    original_rgb=None,
    overlay_rgb=None,
    probability_rgb=None,
    prediction=None,
    ground_truth=None
):
    import io
    import numpy as np
    from datetime import datetime
    from PIL import Image as PILImage

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table,
        TableStyle, Image, KeepTogether
    )

    buffer = io.BytesIO()

    def prepare_image(data):
        if data is None:
            return None

        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()

        arr = np.asarray(data)
        arr = np.squeeze(arr)

        if arr.ndim not in (2, 3):
            return None

        if arr.dtype == np.bool_:
            arr = arr.astype(np.uint8) * 255
        elif np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr)
            if arr.size and arr.max() <= 1 and arr.min() >= 0:
                arr = arr * 255
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[:, :, 0]

        if arr.ndim == 2:
            pil = PILImage.fromarray(arr)
        else:
            pil = PILImage.fromarray(arr).convert("RGB")

        image_buffer = io.BytesIO()
        pil.save(image_buffer, format="PNG")
        image_buffer.seek(0)
        return image_buffer

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.7 * cm
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="NS_Title",
        parent=styles["Title"],
        fontSize=23,
        leading=28,
        textColor=colors.HexColor("#17365D"),
        alignment=1,
        spaceAfter=6
    ))

    styles.add(ParagraphStyle(
        name="NS_Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        alignment=1,
        textColor=colors.HexColor("#526579"),
        spaceAfter=16
    ))

    styles.add(ParagraphStyle(
        name="NS_Heading",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=7
    ))

    styles.add(ParagraphStyle(
        name="NS_Body",
        parent=styles["BodyText"],
        fontSize=9,
        leading=13,
        spaceAfter=7
    ))

    styles.add(ParagraphStyle(
        name="NS_Caption",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        alignment=1,
        textColor=colors.HexColor("#334155")
    ))

    story = []

    story.append(Paragraph("NeuroScan AI", styles["NS_Title"]))
    story.append(Paragraph(
        "CaraNet V2 | Brain Tumor Segmentation Report",
        styles["NS_Subtitle"]
    ))

    story.append(Paragraph("1. Analysis Details", styles["NS_Heading"]))

    details = [
        ["Parameter", "Analysis Value"],
        ["Report date", datetime.now().strftime("%d %B %Y, %I:%M %p")],
        ["MRI Slice", f"{int(slice_number) + 1} of 1"],
        ["Prediction threshold", f"{threshold:.2f}"],
        ["Predicted tumor pixels", f"{tumor_pixels:,}"],
        ["Predicted tumor area", f"{tumor_percentage:.2f}%"],
        ["Dice score", f"{dice_score:.4f}" if dice_score is not None else "Not available"]
    ]

    table = Table(details, colWidths=[7 * cm, 9 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F1F5F9")]),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))
    story.append(table)

    story.append(Paragraph(
        "2. MRI and Segmentation Visualizations",
        styles["NS_Heading"]
    ))

    images = [
        ("Original MRI", original_rgb),
        ("Predicted Segmentation Overlay", overlay_rgb),
        ("Prediction Probability Heatmap", probability_rgb),
        ("Predicted Tumor Mask", prediction),
        ("Ground-Truth Mask", ground_truth)
    ]

    prepared = []

    for caption, data in images:

        # Binary masks must be scaled from 0/1 to 0/255.
        if data is not None and caption in (
            "Predicted Tumor Mask",
            "Ground-Truth Mask"
        ):
            mask_data = data

            if hasattr(mask_data, "detach"):
                mask_data = mask_data.detach().cpu().numpy()

            mask_array = np.asarray(mask_data).squeeze()

            if mask_array.ndim == 2:
                mask_array = (
                    (mask_array > 0).astype(np.uint8) * 255
                )
                data = mask_array

        img_buffer = prepare_image(data)

        if img_buffer is not None:
            prepared.append((caption, img_buffer))

    image_rows = []

    for i in range(0, len(prepared), 2):
        row = []

        for caption, img_buffer in prepared[i:i+2]:
            img = Image(
                img_buffer,
                width=7.4 * cm,
                height=5.2 * cm,
                kind="proportional"
            )

            row.append([
                Paragraph(caption, styles["NS_Caption"]),
                Spacer(1, 4),
                img
            ])

        if len(row) == 1:
            row.append("")

        image_rows.append(row)

    if image_rows:
        visual_table = Table(
            image_rows,
            colWidths=[8.1 * cm, 8.1 * cm],
            hAlign="CENTER"
        )

        visual_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8)
        ]))

        story.append(visual_table)
    else:
        story.append(Paragraph(
            "No visualization images were available.",
            styles["NS_Body"]
        ))

    story.append(Paragraph(
        "3. Result Interpretation",
        styles["NS_Heading"]
    ))

    story.append(Paragraph(
        f"The model predicted {tumor_pixels:,} tumor-region pixels, "
        f"representing {tumor_percentage:.2f}% of the evaluated image. "
        f"The prediction threshold was {threshold:.2f}.",
        styles["NS_Body"]
    ))

    if dice_score is not None:
        story.append(Paragraph(
            f"The Dice score against the supplied reference mask was "
            f"{dice_score:.4f}. Dice measures spatial overlap between "
            "the predicted segmentation and reference mask. It is not "
            "diagnostic accuracy or model confidence.",
            styles["NS_Body"]
        ))
    else:
        story.append(Paragraph(
            "No Dice score was available because a reference mask "
            "was not evaluated.",
            styles["NS_Body"]
        ))

    story.append(Paragraph(
        "4. Methodology",
        styles["NS_Heading"]
    ))

    story.append(Paragraph(
        "The application uses the CaraNet V2 deep-learning segmentation "
        "pipeline. The selected MRI slice is processed by the model to "
        "generate a prediction map. A threshold is applied to obtain "
        "the binary segmentation mask. The report includes available "
        "visualizations for research and educational review.",
        styles["NS_Body"]
    ))

    story.append(Paragraph(
        "5. Important Disclaimer",
        styles["NS_Heading"]
    ))

    story.append(Paragraph(
        "<b>Research and educational prototype only.</b> NeuroScan AI "
        "is not a clinically validated diagnostic system. AI-generated "
        "segmentation may contain errors. This report must not be used "
        "as a substitute for professional medical diagnosis, clinical "
        "interpretation, or treatment decisions.",
        styles["NS_Body"]
    ))

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(
            1.5 * cm, 1.0 * cm,
            "NeuroScan AI | Research and Educational Use Only"
        )
        canvas.drawRightString(
            A4[0] - 1.5 * cm, 1.0 * cm,
            f"Page {document.page}"
        )
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)

    buffer.seek(0)
    return buffer.getvalue()


# =========================================================
# HEADER
# =========================================================

st.markdown(
    "<h1>🧠 NeuroScan AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "**CaraNet V2 | Brain Tumor Segmentation Dashboard**"
)

st.caption(
    "AI-powered MRI segmentation | Research prototype"
)

st.divider()

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("⚙️ Configuration")

st.sidebar.markdown("### Model Information")
st.sidebar.write("Model: CaraNet V2")
st.sidebar.write("Input size: 352 × 352")
st.sidebar.write(f"Device: {DEVICE}")
st.sidebar.write("Input modalities: T1ce, T2, FLAIR")

st.sidebar.divider()

threshold = st.sidebar.slider(
    "Prediction Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05
)

opacity = st.sidebar.slider(
    "Tumor Overlay Opacity",
    min_value=0.10,
    max_value=0.90,
    value=0.45,
    step=0.05
)

st.sidebar.divider()

st.sidebar.caption(
    "Expected NPY slice: (3, H, W)\n\n"
    "Expected NPY volume: (3, H, W, Z)\n\n"
    "Expected NIfTI volume: (X, Y, Z, 3) or (X, Y, Z, 4)"
)

# =========================================================
# FILE UPLOAD
# =========================================================

left, right = st.columns([1.4, 1])

with left:
    st.subheader("📁 Upload MRI Data")

    uploaded_file = st.file_uploader(
        "Upload MRI (.npy, .nii, .nii.gz)",
        type=["npy", "nii", "gz"]
    )

with right:
    st.subheader("🎯 Ground Truth (Optional)")

    mask_file = st.file_uploader(
        "Upload segmentation mask",
        type=["npy", "nii", "gz"],
        key="ground_truth"
    )

st.divider()

# =========================================================
# MAIN APPLICATION
# =========================================================

if uploaded_file is None:

    st.info(
        "Upload a 3-channel MRI slice or volume to start segmentation."
    )

    st.markdown("### Dashboard Features")

    feature_cols = st.columns(3)

    feature_cols[0].markdown(
        "**🧠 MRI Viewer**\n\n"
        "View MRI slices and navigate through a volume."
    )

    feature_cols[1].markdown(
        "**🔍 AI Segmentation**\n\n"
        "Visualize predicted tumor regions and probability maps."
    )

    feature_cols[2].markdown(
        "**📊 Analysis Report**\n\n"
        "View segmentation statistics and export results."
    )

else:

    try:

        with st.spinner("Reading MRI data..."):

            if uploaded_file.name.endswith(".npy"):

                raw_array = np.load(
                    io.BytesIO(uploaded_file.getvalue()),
                    allow_pickle=False
                )

                volume = load_npy_volume(raw_array)

            else:

                volume = load_nifti_volume(uploaded_file)

        total_slices = volume.shape[0]

        st.success(
            f"MRI loaded successfully | "
            f"{total_slices} slice(s)"
        )

        st.write(
            f"Volume format: `{volume.shape}` "
            f"| Channels: T1ce, T2, FLAIR"
        )

        # MRI SLICE SELECTOR
        st.subheader("MRI Slice Selection")

        if total_slices > 1:
            selected_slice = st.slider(
                "Select MRI Slice (0-based index)",
                min_value=0,
                max_value=total_slices - 1,
                value=total_slices // 2,
                step=1,
                key="neuroscan_slice_selector"
            )

            st.success(
                f"Total MRI slices: {total_slices} | "
                f"Selected index: {selected_slice} | "
                f"Slice number: {selected_slice + 1}"
            )

        else:
            selected_slice = 0
            st.info("Only one MRI slice is available.")

        current_image = volume[selected_slice]
        # Load model
        with st.spinner("Loading CaraNet V2 model..."):
            model = load_model()

        # Inference
        with st.spinner("Running AI segmentation..."):

            probability = run_inference(
                model,
                current_image
            )

        prediction = (
            probability >= threshold
        ).astype(np.uint8)

        # Optional ground truth
        ground_truth = None

        if mask_file is not None:

            mask_volume = load_mask_file(mask_file)

            ground_truth = get_mask_slice(
                mask_volume,
                selected_slice,
                current_image.shape[1:]
            )

        # Metrics
        tumor_pixels = int(prediction.sum())

        total_pixels = prediction.size

        tumor_percentage = (
            tumor_pixels / total_pixels
        ) * 100

        dice_score = None

        if ground_truth is not None:

            intersection = int(
                (prediction * ground_truth).sum()
            )

            dice_score = (
                2.0 * intersection + 1e-8
            ) / (
                prediction.sum() +
                ground_truth.sum() + 1e-8
            )

        # Visualizations
        original_rgb = create_rgb_image(current_image)

        overlay_rgb = create_overlay(
            current_image,
            prediction,
            opacity
        )

        probability_rgb = create_probability_map(
            probability
        )

        # =================================================
        # METRICS
        # =================================================

        st.subheader("📊 Segmentation Statistics")

        metric_cols = st.columns(4)

        metric_cols[0].metric(
            "Tumor Pixels",
            f"{tumor_pixels:,}"
        )

        metric_cols[1].metric(
            "Tumor Area",
            f"{tumor_percentage:.2f}%"
        )

        metric_cols[2].metric(
            "Max Probability",
            f"{probability.max():.3f}"
        )

        metric_cols[3].metric(
            "Dice Score",
            f"{dice_score:.4f}"
            if dice_score is not None
            else "N/A"
        )

        # =================================================
        # IMAGE VIEWER
        # =================================================

        st.divider()
        st.subheader("🖼️ MRI Visualization")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Original MRI (FLAIR)**")
            st.image(
                original_rgb,
                use_container_width=True
            )

        with col2:
            st.markdown("**Tumor Segmentation Overlay**")
            st.image(
                overlay_rgb,
                use_container_width=True
            )

        with col3:
            st.markdown("**Probability Heatmap**")
            st.image(
                probability_rgb,
                use_container_width=True
            )

        # Ground truth comparison
        if ground_truth is not None:

            st.divider()
            st.subheader("🎯 Ground Truth Comparison")

            gt_col1, gt_col2 = st.columns(2)

            gt_col1.image(
                ground_truth * 255,
                caption="Ground Truth Mask",
                use_container_width=True
            )

            gt_col2.image(
                prediction * 255,
                caption="Predicted Mask",
                use_container_width=True
            )

        # =================================================
        # DOWNLOADS
        # =================================================

        st.divider()
        st.subheader("⬇️ Export Results")

        png_buffer = io.BytesIO()

        Image.fromarray(
            (prediction * 255).astype(np.uint8)
        ).save(png_buffer, format="PNG")

        png_buffer.seek(0)

        pdf_bytes = create_pdf_report(
            selected_slice,
            threshold,
            tumor_pixels,
            tumor_percentage,
            dice_score,
            original_rgb=original_rgb,
            overlay_rgb=overlay_rgb,
            probability_rgb=probability_rgb,
            prediction=prediction,
            ground_truth=ground_truth
        )

        download_cols = st.columns(2)

        with download_cols[0]:

            st.download_button(
                label="⬇️ Download Segmentation PNG",
                data=png_buffer.getvalue(),
                file_name=f"neuroscan_slice_{selected_slice}_mask.png",
                mime="image/png",
                use_container_width=True
            )

        with download_cols[1]:

            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"neuroscan_report_slice_{selected_slice + 1}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        # =================================================
        # DISCLAIMER
        # =================================================

        st.divider()

        st.warning(
            "**Research and Educational Use Only**\n\n"
            "NeuroScan AI is an experimental research prototype. "
            "Its segmentation output is not a medical diagnosis "
            "and must not be used independently for clinical "
            "decision-making."
        )

    except Exception as error:

        st.error("Unable to process the uploaded MRI.")

        st.exception(error)

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "NeuroScan AI | CaraNet V2 | Brain Tumor Segmentation "
    "| Research Prototype"
)
