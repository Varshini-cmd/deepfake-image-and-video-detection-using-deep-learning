"""
Face Detection & Preprocessing Pipeline
Uses MTCNN for robust face detection even in low-quality / blurry frames.
"""

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter, ImageEnhance
from typing import Optional, List, Tuple, Union
import warnings
warnings.filterwarnings("ignore")


# ── try importing MTCNN (facenet-pytorch preferred) ──────────────────────────
try:
    from facenet_pytorch import MTCNN
    _MTCNN_BACKEND = "facenet"
except ImportError:
    try:
        from mtcnn import MTCNN as _MTCNN_LEGACY
        _MTCNN_BACKEND = "legacy"
    except ImportError:
        _MTCNN_BACKEND = "none"


# ─────────────────────────────────────────────
# MTCNN wrapper
# ─────────────────────────────────────────────
class FaceDetector:
    """
    MTCNN-based face detector with low-quality image fallbacks.
    Falls back to Haar cascades when MTCNN finds no face (blurry / small).
    """

    def __init__(self, device: str = "cpu", face_size: int = 224,
                 margin: int = 20, min_face_size: int = 20,
                 thresholds: Tuple[float, float, float] = (0.6, 0.7, 0.7)):
        self.device    = device
        self.face_size = face_size
        self.margin    = margin

        if _MTCNN_BACKEND == "facenet":
            self.mtcnn = MTCNN(
                image_size=face_size,
                margin=margin,
                min_face_size=min_face_size,
                thresholds=list(thresholds),
                factor=0.709,
                post_process=False,
                keep_all=False,
                device=device,
            )
        elif _MTCNN_BACKEND == "legacy":
            self.mtcnn = _MTCNN_LEGACY()
        else:
            self.mtcnn = None

        # Haar cascade fallback
        self._haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    # ── image enhancement before detection ────────────────────────────────────
    @staticmethod
    def _enhance(img: np.ndarray) -> np.ndarray:
        """Sharpen + contrast-boost to help with blurry frames."""
        pil   = Image.fromarray(img)
        pil   = ImageEnhance.Contrast(pil).enhance(1.5)
        pil   = ImageEnhance.Sharpness(pil).enhance(2.0)
        sharp = pil.filter(ImageFilter.UnsharpMask(radius=2, percent=150))
        return np.array(sharp)

    # ── single image face crop ────────────────────────────────────────────────
    def detect_face(self, img: Union[np.ndarray, Image.Image],
                    try_enhance: bool = True) -> Optional[np.ndarray]:
        """
        Returns (face_size, face_size, 3) RGB numpy array, or None.
        """
        if isinstance(img, np.ndarray):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
        else:
            rgb = np.array(img.convert("RGB"))

        face = self._mtcnn_detect(rgb)
        if face is None and try_enhance:
            face = self._mtcnn_detect(self._enhance(rgb))
        if face is None:
            face = self._haar_detect(rgb)
        return face

    def _mtcnn_detect(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        if self.mtcnn is None:
            return None
        try:
            pil = Image.fromarray(rgb)
            if _MTCNN_BACKEND == "facenet":
                tensor = self.mtcnn(pil)
                if tensor is None:
                    return None
                arr = tensor.permute(1, 2, 0).numpy()
                arr = ((arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255).astype(np.uint8)
                return cv2.resize(arr, (self.face_size, self.face_size))
            else:
                result = self.mtcnn.detect_faces(rgb)
                if not result:
                    return None
                x, y, w, h = result[0]["box"]
                x, y = max(0, x), max(0, y)
                crop = rgb[y:y+h, x:x+w]
                return cv2.resize(crop, (self.face_size, self.face_size))
        except Exception:
            return None

    def _haar_detect(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        gray  = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = self._haar.detectMultiScale(gray, scaleFactor=1.1,
                                            minNeighbors=3, minSize=(30, 30))
        if len(faces) == 0:
            # aggressive: resize up and retry
            big  = cv2.resize(rgb, None, fx=2, fy=2)
            gray2 = cv2.cvtColor(big, cv2.COLOR_RGB2GRAY)
            faces = self._haar.detectMultiScale(gray2, 1.05, 2, minSize=(20, 20))
            if len(faces) > 0:
                x, y, w, h = faces[0]
                x, y, w, h = x // 2, y // 2, w // 2, h // 2
                rgb = rgb
            else:
                # last resort: use full frame centre crop
                h, w = rgb.shape[:2]
                s = min(h, w)
                y0, x0 = (h - s) // 2, (w - s) // 2
                crop = rgb[y0:y0+s, x0:x0+s]
                return cv2.resize(crop, (self.face_size, self.face_size))
        else:
            x, y, w, h = faces[0]

        m  = self.margin
        x1 = max(0, x - m)
        y1 = max(0, y - m)
        x2 = min(rgb.shape[1], x + w + m)
        y2 = min(rgb.shape[0], y + h + m)
        crop = rgb[y1:y2, x1:x2]
        return cv2.resize(crop, (self.face_size, self.face_size))

    # ── video frame sampling ───────────────────────────────────────────────────
    def extract_frames(self, video_path: str, n_frames: int = 16,
                       uniform: bool = True) -> List[np.ndarray]:
        """Extract up to n_frames face crops from a video."""
        cap    = cv2.VideoCapture(video_path)
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = (np.linspace(0, total - 1, n_frames, dtype=int)
                   if uniform else np.arange(min(n_frames, total)))
        faces  = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue
            face = self.detect_face(frame)
            if face is not None:
                faces.append(face)
        cap.release()
        # pad with last frame if we got fewer faces than requested
        if faces and len(faces) < n_frames:
            faces += [faces[-1]] * (n_frames - len(faces))
        return faces[:n_frames]


# ─────────────────────────────────────────────
# TENSOR PREPROCESSING
# ─────────────────────────────────────────────
import torchvision.transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

_train_tf = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(10),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    T.RandomGrayscale(p=0.05),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

_val_tf = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def preprocess_faces(faces: List[np.ndarray],
                     train: bool = False) -> torch.Tensor:
    """
    faces : list of (H, W, 3) uint8 RGB arrays
    returns: (T, 3, 224, 224) float tensor
    """
    tf = _train_tf if train else _val_tf
    return torch.stack([tf(f) for f in faces])


def preprocess_single_image(img: Union[np.ndarray, Image.Image],
                             detector: Optional[FaceDetector] = None,
                             train: bool = False) -> torch.Tensor:
    """
    Returns (1, 1, 3, 224, 224) ready for the model (batch=1, time=1).
    """
    if isinstance(img, Image.Image):
        img = np.array(img.convert("RGB"))

    if detector is not None:
        face = detector.detect_face(img)
        if face is None:
            face = cv2.resize(img, (224, 224))
    else:
        face = cv2.resize(img, (224, 224))

    t = preprocess_faces([face], train=train)   # (1, 3, 224, 224)
    return t.unsqueeze(0)                        # (1, 1, 3, 224, 224)


def preprocess_video(video_path: str,
                     detector: FaceDetector,
                     n_frames: int = 16,
                     train: bool = False) -> Optional[torch.Tensor]:
    """
    Returns (1, T, 3, 224, 224) or None.
    """
    faces = detector.extract_frames(video_path, n_frames=n_frames)
    if not faces:
        return None
    t = preprocess_faces(faces, train=train)   # (T, 3, 224, 224)
    return t.unsqueeze(0)                       # (1, T, 3, 224, 224)


# ─────────────────────────────────────────────
# QUALITY METRICS
# ─────────────────────────────────────────────
def laplacian_variance(img: np.ndarray) -> float:
    """Higher = sharper image."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_quality(img: np.ndarray) -> dict:
    lv   = laplacian_variance(img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    return {
        "sharpness"   : round(lv, 2),
        "quality_tag" : "High" if lv > 100 else ("Medium" if lv > 30 else "Low"),
        "brightness"  : round(float(gray.mean()), 2),
        "contrast"    : round(float(gray.std()), 2),
    }
