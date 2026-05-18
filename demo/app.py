"""
Streamlit demo for U-Net retinal vessel segmentation.

Run with:
    streamlit run demo/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

# Clean import from repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import UNet
from src.evaluation.metrics import compute_metrics
from src.evaluation.visualize import overlay_prediction

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="U-Net — Retinal Vessel Segmentation",
    page_icon="🔬",
    layout="wide",
)

# ── Dark theme accent CSS ─────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .stApp { background-color: #0f1117; color: #e0e0e0; }
    .metric-card {
        background: #1a1d27;
        border: 1px solid #2d3148;
        border-radius: 10px;
        padding: 18px 20px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-label { font-size: 13px; color: #8890b0; margin-bottom: 4px; }
    .metric-value { font-size: 26px; font-weight: 700; color: #a78bfa; }
    .warning-banner {
        background: #2d2200;
        border: 1px solid #f59e0b;
        border-radius: 8px;
        padding: 12px 16px;
        color: #f59e0b;
        font-size: 14px;
        margin-bottom: 16px;
    }
    h1, h2, h3 { color: #c4b5fd; }
    .stTabs [data-baseweb="tab"] { color: #8890b0; }
    .stTabs [aria-selected="true"] { color: #a78bfa; border-bottom: 2px solid #a78bfa; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Constants ─────────────────────────────────────────────────────────────────

CHECKPOINT_PATH = ROOT / "results" / "checkpoints" / "best_model.pt"
IMAGE_SIZE = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

ARCHITECTURE_ASCII = """
Input (3, 512, 512)
│
├─ EncoderBlock 1: DoubleConv(3→64)    → skip1  [64, 512, 512]
│   └─ MaxPool2d(2)
├─ EncoderBlock 2: DoubleConv(64→128)  → skip2  [128, 256, 256]
│   └─ MaxPool2d(2)
├─ EncoderBlock 3: DoubleConv(128→256) → skip3  [256, 128, 128]
│   └─ MaxPool2d(2)
├─ EncoderBlock 4: DoubleConv(256→512) → skip4  [512, 64, 64]
│   └─ MaxPool2d(2)
│
├─ Bottleneck: DoubleConv(512→1024)             [1024, 32, 32]
│
├─ DecoderBlock 4: ConvT(1024→512) + cat(skip4) → DoubleConv(1024→512)
├─ DecoderBlock 3: ConvT(512→256)  + cat(skip3) → DoubleConv(512→256)
├─ DecoderBlock 2: ConvT(256→128)  + cat(skip2) → DoubleConv(256→128)
├─ DecoderBlock 1: ConvT(128→64)   + cat(skip1) → DoubleConv(128→64)
│
└─ Final Conv: Conv2d(64→1, k=1) → sigmoid → Output [1, 512, 512]

DoubleConv = Conv2d(k=3, p=1) → [BN] → ReLU → Conv2d(k=3, p=1) → [BN] → ReLU
Skip connections: encoder output concatenated to decoder input (torch.cat)
"""

# ── Model loading ─────────────────────────────────────────────────────────────


@st.cache_resource
def load_model() -> tuple[UNet, bool]:
    """Load trained U-Net. Returns (model, has_checkpoint)."""
    model = UNet(in_channels=3, out_channels=1, base_channels=64, depth=4, use_batchnorm=True)

    if CHECKPOINT_PATH.exists():
        checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model, True

    model.eval()
    return model, False


# ── Inference helpers ─────────────────────────────────────────────────────────


def preprocess(pil_image: Image.Image) -> torch.Tensor:
    """Resize, normalize, and convert to (1, 3, H, W) tensor."""
    img = pil_image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
    return tensor


@torch.no_grad()
def predict_with_tta(model: UNet, tensor: torch.Tensor) -> np.ndarray:
    """Inference with horizontal flip TTA. Returns (H, W) probability map."""
    logits_orig = model(tensor)
    logits_flip = model(torch.flip(tensor, dims=[3]))
    logits_flip = torch.flip(logits_flip, dims=[3])
    avg_logits = (logits_orig + logits_flip) / 2.0
    prob = torch.sigmoid(avg_logits).squeeze().numpy()
    return prob


def prob_to_mask(prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (prob >= threshold).astype(np.uint8)


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized tensor (3, H, W) back to uint8 (H, W, 3)."""
    arr = tensor.squeeze().permute(1, 2, 0).numpy()
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return arr


# ── Sidebar ───────────────────────────────────────────────────────────────────


def build_sidebar() -> tuple[Image.Image | None, float]:
    with st.sidebar:
        st.title("U-Net Demo")
        st.caption("Retinal Vessel Segmentation")

        st.markdown("---")
        st.subheader("Input Image")

        source = st.radio("Image source", ["Upload image", "Use sample"])
        pil_image: Image.Image | None = None

        if source == "Upload image":
            uploaded = st.file_uploader(
                "Upload a retinal fundus image", type=["png", "jpg", "jpeg", "tif", "tiff"]
            )
            if uploaded:
                pil_image = Image.open(uploaded)
        else:
            sample_path = ROOT / "demo" / "sample_fundus.png"
            if sample_path.exists():
                pil_image = Image.open(sample_path)
            else:
                st.info("No sample image found. Upload one or run with real DRIVE data.")

        st.markdown("---")
        threshold = st.slider("Decision threshold", 0.1, 0.9, 0.5, 0.05)

    return pil_image, threshold


# ── Tab: Segmentation ─────────────────────────────────────────────────────────


def render_segmentation_tab(
    model: UNet,
    has_checkpoint: bool,
    pil_image: Image.Image | None,
    threshold: float,
) -> None:
    if not has_checkpoint:
        st.markdown(
            '<div class="warning-banner">'
            "No trained checkpoint found at <code>results/checkpoints/best_model.pt</code>. "
            "Predictions shown are from an <strong>untrained model</strong> and are meaningless. "
            "Run <code>python train.py</code> to train the model first."
            "</div>",
            unsafe_allow_html=True,
        )

    if pil_image is None:
        st.info("Upload a fundus image or select 'Use sample' in the sidebar to get started.")
        return

    tensor = preprocess(pil_image)
    prob_map = predict_with_tta(model, tensor)
    pred_mask = prob_to_mask(prob_map, threshold)
    img_np = denormalize(tensor)

    # Dummy ground truth (all zeros) when we have no label
    gt_mask = np.zeros_like(pred_mask)
    ov = overlay_prediction(img_np, gt_mask, pred_mask)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Input Image")
        st.image(img_np, use_container_width=True)
    with col2:
        st.subheader("Vessel Probability Map")
        st.image((prob_map * 255).astype(np.uint8), use_container_width=True, clamp=True)
    with col3:
        st.subheader("Predicted Mask")
        st.image((pred_mask * 255).astype(np.uint8), use_container_width=True, clamp=True)

    st.subheader("Overlay (Green = vessel)")
    st.image(ov, use_container_width=True)

    st.markdown("---")
    st.subheader("Pixel Statistics")
    n_vessel = pred_mask.sum()
    n_total = pred_mask.size
    vessel_pct = 100.0 * n_vessel / n_total

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Vessel pixels</div>'
            f'<div class="metric-value">{n_vessel:,}</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Vessel coverage</div>'
            f'<div class="metric-value">{vessel_pct:.1f}%</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Image resolution</div>'
            f'<div class="metric-value">{IMAGE_SIZE}×{IMAGE_SIZE}</div></div>',
            unsafe_allow_html=True,
        )


# ── Tab: Architecture ─────────────────────────────────────────────────────────


def render_architecture_tab(model: UNet) -> None:
    st.subheader("U-Net Architecture")
    st.markdown(
        "Encoder-decoder with skip connections. Channel count doubles at each encoder level "
        "and halves at each decoder level. Skip connections (torch.cat) preserve spatial detail."
    )
    st.code(ARCHITECTURE_ASCII, language=None)

    n_params = model.count_parameters()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Total parameters</div>'
            f'<div class="metric-value">{n_params:,}</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Encoder depth</div>'
            '<div class="metric-value">4</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Base channels</div>'
            '<div class="metric-value">64</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Why Skip Connections?")
    st.markdown(
        """
Downsampling (MaxPool) compresses spatial information to capture semantic context.
But for precise pixel-level segmentation of thin structures like retinal vessels,
we need fine-grained spatial detail that pooling destroys.

Skip connections solve this by concatenating the encoder's high-resolution feature maps
directly into the corresponding decoder stage. The decoder then has access to **both**:

- **Semantic context** from the bottleneck (what is a vessel)
- **Spatial precision** from the skip (where exactly the vessel edge is)

Without skip connections, U-Net's performance on DRIVE drops from ~0.82 Dice to ~0.74 Dice.
        """
    )


# ── Tab: About ────────────────────────────────────────────────────────────────


def render_about_tab() -> None:
    st.subheader("About the Paper")
    st.markdown(
        """
**U-Net: Convolutional Networks for Biomedical Image Segmentation**
Ronneberger, Fischer & Brox — MICCAI 2015
[arxiv.org/abs/1505.04597](https://arxiv.org/abs/1505.04597)

**Why it mattered:**
Prior to U-Net, deep segmentation models required thousands of annotated images.
Biomedical datasets are expensive to annotate (requires domain expert) and often
have fewer than 30 training examples. U-Net showed that with the right architecture
(skip connections) and data augmentation strategy (elastic deformations), strong
segmentation was achievable from very small datasets.

**Key contributions:**
1. Symmetric encoder-decoder with skip connections
2. Aggressive data augmentation with elastic deformations
3. Weighted cross-entropy loss emphasizing cell boundaries

**DRIVE Dataset:**
Digital Retinal Images for Vessel Extraction. 40 color fundus photographs
(20 train, 20 test) at 565×584 pixels with manually labelled binary vessel masks.
Vessel segmentation is clinically relevant for diagnosing diabetic retinopathy,
glaucoma, and hypertension.

**This implementation:**
- Full U-Net from scratch (no torchvision.models)
- Optional BatchNorm (ablation flag `--no-batchnorm` for strict replication)
- Padded convolutions for fixed-resolution training
- BCE + Dice combined loss
- Horizontal flip test-time augmentation
        """
    )

    st.markdown("---")
    st.subheader("References")
    st.markdown(
        """
1. Ronneberger et al. (2015). U-Net. MICCAI. https://arxiv.org/abs/1505.04597
2. Staal et al. (2004). Ridge-based vessel segmentation. IEEE Trans. Med. Imaging.
3. Milletari et al. (2016). V-Net. 3DV. https://arxiv.org/abs/1606.04797
        """
    )


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    st.title("U-Net — Retinal Vessel Segmentation")
    st.caption("Replicating Ronneberger et al. (2015) on the DRIVE dataset")

    model, has_checkpoint = load_model()
    pil_image, threshold = build_sidebar()

    tab_seg, tab_arch, tab_about = st.tabs(
        ["Segmentation", "Architecture", "About the Paper"]
    )

    with tab_seg:
        render_segmentation_tab(model, has_checkpoint, pil_image, threshold)

    with tab_arch:
        render_architecture_tab(model)

    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
