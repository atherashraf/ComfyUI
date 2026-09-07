from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

from PIL import Image
from tqdm import tqdm


@dataclass
class FaceCropConfig:
    target_size: int = 1024
    face_padding: float = 0.25  # Padding around face
    hair_expand_top: float = 0.5  # Extra expansion upward for hair
    body_expand_bottom: float = 0.3  # Expansion downward for upper body
    side_expand: float = 0.2  # Side expansion
    min_confidence: float = 0.4  # Minimum confidence for detection
    number_of_faces: int = 1
    overwrite: bool = False
    verbose: bool = True


def _square_pad(img: Image.Image) -> Image.Image:
    """Pad image to square with black borders"""
    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


class RobustFaceDetector:
    """
    Face detector with multiple fallback strategies:
    1. MediaPipe FaceLandmarker (most accurate)
    2. OpenCV Haar Cascade (fallback)
    3. Center crop (last resort)
    """
    
    def __init__(self, min_confidence: float = 0.4, number_of_faces: int = 1):
        self.min_confidence = min_confidence
        self.number_of_faces = number_of_faces
        self._mediapipe_available = False
        self._mediapipe_detector = None
        self._opencv_available = False
        self._opencv_cascade = None
        
        # Try to initialize MediaPipe
        self._init_mediapipe()
        
        # Try to initialize OpenCV as fallback
        self._init_opencv()
    
    def _init_mediapipe(self):
        """Initialize MediaPipe face detector"""
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            
            self.mp = mp
            self.vision = vision
            
            # Get or download model
            model_path = self._get_mediapipe_model_path()
            
            if model_path and Path(model_path).exists():
                base_options = python.BaseOptions(model_asset_path=model_path)
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=self.number_of_faces,
                    min_face_detection_confidence=self.min_confidence,
                    min_face_presence_confidence=self.min_confidence,
                    min_tracking_confidence=self.min_confidence,
                    output_face_blendshapes=False,
                    output_facial_transformation_matrixes=False,
                )
                self._mediapipe_detector = vision.FaceLandmarker.create_from_options(options)
                self._mediapipe_available = True
                print("✓ MediaPipe face detector initialized")
            else:
                print("⚠ MediaPipe model not found, will use OpenCV fallback")
                
        except Exception as e:
            print(f"⚠ MediaPipe initialization failed: {e}")
            self._mediapipe_available = False
    
    def _get_mediapipe_model_path(self) -> Optional[str]:
        """Download MediaPipe face landmarker model if needed"""
        try:
            import urllib.request
            
            # Use cache directory
            cache_dir = Path.home() / ".cache" / "mediapipe"
            cache_dir.mkdir(parents=True, exist_ok=True)
            
            model_path = cache_dir / "face_landmarker.task"
            
            if not model_path.exists():
                print("Downloading MediaPipe face landmarker model...")
                model_url = (
                    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                    "face_landmarker/float16/latest/face_landmarker.task"
                )
                urllib.request.urlretrieve(model_url, str(model_path))
                print(f"✓ Model downloaded to {model_path}")
            
            return str(model_path)
        except Exception as e:
            print(f"⚠ Failed to download MediaPipe model: {e}")
            return None
    
    def _init_opencv(self):
        """Initialize OpenCV face detector as fallback"""
        try:
            import cv2
            self.cv2 = cv2
            
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self._opencv_cascade = cv2.CascadeClassifier(cascade_path)
            
            if self._opencv_cascade.empty():
                raise Exception("Failed to load cascade classifier")
            
            self._opencv_available = True
            print("✓ OpenCV face detector initialized (fallback)")
        except Exception as e:
            print(f"⚠ OpenCV initialization failed: {e}")
            self._opencv_available = False
    
    def detect_face_mediapipe(self, image: Image.Image) -> Optional[Tuple[float, float, float, float]]:
        """
        Detect face using MediaPipe.
        Returns: (x1, y1, x2, y2) or None
        """
        if not self._mediapipe_available or self._mediapipe_detector is None:
            return None
        
        try:
            import mediapipe as mp
            
            # Convert PIL to MediaPipe format
            rgb = np.asarray(image.convert("RGB"))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            
            # Detect faces
            results = self._mediapipe_detector.detect(mp_image)
            
            if not results.face_landmarks:
                return None
            
            # Get first face landmarks
            face_landmarks = results.face_landmarks[0]
            img_h, img_w = rgb.shape[:2]
            
            # Get bounding box from all landmarks
            xs = [int(lm.x * img_w) for lm in face_landmarks]
            ys = [int(lm.y * img_h) for lm in face_landmarks]
            
            if not xs:
                return None
            
            x1 = max(0, min(xs))
            y1 = max(0, min(ys))
            x2 = min(img_w, max(xs))
            y2 = min(img_h, max(ys))
            
            return (x1, y1, x2, y2)
            
        except Exception as e:
            if self.min_confidence > 0.1:  # Only print once to avoid spam
                print(f"MediaPipe detection error: {e}")
            return None
    
    def detect_face_opencv(self, image: Image.Image) -> Optional[Tuple[float, float, float, float]]:
        """
        Detect face using OpenCV Haar Cascade.
        Returns: (x1, y1, x2, y2) or None
        """
        if not self._opencv_available or self._opencv_cascade is None:
            return None
        
        try:
            # Convert PIL to OpenCV format
            img_cv = self.cv2.cvtColor(np.array(image), self.cv2.COLOR_RGB2BGR)
            gray = self.cv2.cvtColor(img_cv, self.cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self._opencv_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            if len(faces) == 0:
                return None
            
            # Get largest face by area
            faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
            fx, fy, fw, fh = faces[0]
            
            return (float(fx), float(fy), float(fx + fw), float(fy + fh))
            
        except Exception as e:
            print(f"OpenCV detection error: {e}")
            return None
    
    def get_face_with_expansion(
        self,
        image: Image.Image,
        face_padding: float = 0.25,
        hair_expand_top: float = 0.5,
        body_expand_bottom: float = 0.3,
        side_expand: float = 0.2
    ) -> Tuple[Optional[Tuple[float, float, float, float]], str]:
        """
        Detect face with multiple methods and expand to include hair/body.
        
        Returns:
            (bounds, method_used) where bounds is (x1, y1, x2, y2) or None
            method_used is "mediapipe", "opencv", or "none"
        """
        img_w, img_h = image.size
        bounds = None
        method = "none"
        
        # Try MediaPipe first (most accurate)
        bounds = self.detect_face_mediapipe(image)
        if bounds:
            method = "mediapipe"
        
        # Fallback to OpenCV if MediaPipe failed
        if bounds is None and self._opencv_available:
            bounds = self.detect_face_opencv(image)
            if bounds:
                method = "opencv"
        
        # If no face detected, return None
        if bounds is None:
            return None, method
        
        x1, y1, x2, y2 = bounds
        face_w = x2 - x1
        face_h = y2 - y1
        
        # Calculate expansions
        pad_x = face_w * side_expand
        pad_top = face_h * hair_expand_top  # Extra for hair
        pad_bottom = face_h * body_expand_bottom  # For upper body
        
        # Apply expansions
        final_x1 = max(0, x1 - pad_x)
        final_y1 = max(0, y1 - pad_top)
        final_x2 = min(img_w, x2 + pad_x)
        final_y2 = min(img_h, y2 + pad_bottom)
        
        return (final_x1, final_y1, final_x2, final_y2), method
    
    def cleanup(self):
        """Clean up resources"""
        if self._mediapipe_detector is not None:
            self._mediapipe_detector.close()
            self._mediapipe_detector = None


def robust_face_hair_crop(
    input_folder: Path,
    output_folder: Path,
    target_size: int = 1024,
    face_padding: float = 0.25,
    hair_expand_top: float = 0.5,
    body_expand_bottom: float = 0.3,
    side_expand: float = 0.2,
    overwrite: bool = False,
    min_confidence: float = 0.4,
    number_of_faces: int = 1,
    fallback_to_center: bool = True,
    verbose: bool = True
) -> Dict[str, int]:
    """
    Robust face cropping with multiple fallback strategies:
    1. MediaPipe FaceLandmarker (most accurate)
    2. OpenCV Haar Cascade (fallback)
    3. Center crop (last resort)
    
    This ensures maximum success rate across different image types.
    """
    
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize the robust detector
    detector = RobustFaceDetector(
        min_confidence=min_confidence,
        number_of_faces=number_of_faces
    )
    
    # Supported image extensions
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    images = [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in exts]
    images.sort()
    
    stats = {
        "total": len(images),
        "saved": 0,
        "detected_mediapipe": 0,
        "detected_opencv": 0,
        "fallback_center": 0,
        "skipped": 0,
        "errors": 0
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Processing {len(images)} images")
        print(f"Detection methods: MediaPipe → OpenCV → Center crop")
        print(f"{'='*60}\n")
    
    for img_path in tqdm(images, desc="Face+Hair crop", unit="img"):
        try:
            # Determine output filename
            out_file = output_path / f"{img_path.stem}.jpg"
            
            if out_file.exists() and not overwrite:
                stats["skipped"] += 1
                continue
            
            # Load image
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            
            # Try to detect face with expansion
            result, method = detector.get_face_with_expansion(
                img,
                face_padding=face_padding,
                hair_expand_top=hair_expand_top,
                body_expand_bottom=body_expand_bottom,
                side_expand=side_expand
            )
            
            if result:
                x1, y1, x2, y2 = result
                if method == "mediapipe":
                    stats["detected_mediapipe"] += 1
                else:
                    stats["detected_opencv"] += 1
                    
            elif fallback_to_center:
                # Last resort: center crop
                min_dim = min(w, h)
                x1 = (w - min_dim) // 2
                y1 = (h - min_dim) // 2
                x2 = x1 + min_dim
                y2 = y1 + min_dim
                stats["fallback_center"] += 1
                method = "center"
            else:
                stats["errors"] += 1
                continue
            
            # Crop, pad to square, and resize
            cropped = img.crop((int(x1), int(y1), int(x2), int(y2)))
            cropped = _square_pad(cropped)
            cropped = cropped.resize((target_size, target_size), Image.Resampling.LANCZOS)
            cropped.save(out_file, quality=95, optimize=True)
            stats["saved"] += 1
            
            # Optional verbose output for first few images
            if verbose and stats["saved"] <= 5:
                print(f"\n  ✓ {img_path.name}: detected with {method}")
                
        except Exception as e:
            stats["errors"] += 1
            print(f"\n✗ Error processing {img_path.name}: {e}")
    
    # Clean up
    detector.cleanup()
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"CROPPING SUMMARY")
    print(f"{'='*60}")
    print(f"Total images:        {stats['total']}")
    print(f"Saved:               {stats['saved']}")
    print(f"  - MediaPipe:       {stats['detected_mediapipe']}")
    print(f"  - OpenCV:          {stats['detected_opencv']}")
    print(f"  - Center fallback: {stats['fallback_center']}")
    print(f"Skipped:             {stats['skipped']}")
    print(f"Errors:              {stats['errors']}")
    print(f"{'='*60}")
    
    return stats


# For backward compatibility with your existing code
def yolo_face_hair_crop(
    input_folder: Path,
    output_folder: Path,
    target_size: int = 1024,
    padding: float = 0.25,
    overwrite: bool = False,
    yolo_weights: str = "yolov8n.pt",  # Ignored now
    min_conf: float = 0.35,
    include_hair_segmentation: bool = False,
    hair_expand_factor: float = 0.3
) -> Dict[str, int]:
    """
    Backward-compatible wrapper that uses the new robust cropping.
    """
    print("Using robust face detection (MediaPipe → OpenCV → Center crop)")
    return robust_face_hair_crop(
        input_folder=input_folder,
        output_folder=output_folder,
        target_size=target_size,
        face_padding=padding,
        hair_expand_top=hair_expand_factor * 1.5,  # Convert to new scale
        body_expand_bottom=padding,
        side_expand=padding,
        overwrite=overwrite,
        min_confidence=min_conf,
        fallback_to_center=True
    )


# Simple one-function solution for your training pipeline
def prepare_face_dataset(
    input_dir: str,
    output_dir: str,
    target_size: int = 1024,
    overwrite: bool = True
) -> Dict[str, int]:
    """
    One-stop function for preparing face-focused dataset.
    This is what you should call from your training pipeline.
    
    Args:
        input_dir: Source directory with original images
        output_dir: Output directory for processed images
        target_size: Target size (default 1024 for SDXL)
        overwrite: Whether to overwrite existing files
    
    Returns:
        Statistics dictionary
    """
    return robust_face_hair_crop(
        input_folder=Path(input_dir),
        output_folder=Path(output_dir),
        target_size=target_size,
        face_padding=0.25,
        hair_expand_top=0.6,      # Good default for hair
        body_expand_bottom=0.3,   # Include upper body
        side_expand=0.2,
        overwrite=overwrite,
        min_confidence=0.4,
        number_of_faces=1,
        fallback_to_center=True,
        verbose=True
    )


if __name__ == "__main__":
    import argparse
    
    ap = argparse.ArgumentParser(description="Robust face cropping with multiple fallback methods")
    ap.add_argument("--input", required=True, help="Input folder")
    ap.add_argument("--output", required=True, help="Output folder")
    ap.add_argument("--size", type=int, default=1024, help="Target size (default: 1024)")
    ap.add_argument("--padding", type=float, default=0.25, help="Padding around face (default: 0.25)")
    ap.add_argument("--hair-expand", type=float, default=0.6, help="Extra space for hair (default: 0.6)")
    ap.add_argument("--body-expand", type=float, default=0.3, help="Extra space for upper body (default: 0.3)")
    ap.add_argument("--min-conf", type=float, default=0.4, help="Minimum confidence (default: 0.4)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    
    args = ap.parse_args()
    
    robust_face_hair_crop(
        input_folder=Path(args.input),
        output_folder=Path(args.output),
        target_size=args.size,
        face_padding=args.padding,
        hair_expand_top=args.hair_expand,
        body_expand_bottom=args.body_expand,
        side_expand=args.padding,
        overwrite=args.overwrite,
        min_confidence=args.min_conf,
        fallback_to_center=True,
        verbose=True
    )