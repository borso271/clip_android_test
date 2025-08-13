# Install the necessary package
# pip install huggingface_hub

# download_clip_quant_models.py
from huggingface_hub import snapshot_download
from pathlib import Path

def download_quant_clip_models(output_dir: str = "./clip_quant_models"):
    repo_id = "PK03/clip-onnx-int8"
    allow_patterns = ["clip-image-encoder-quant-int8.ort",
                      "clip-text-encoder-quant-int8.ort"]
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    
    local_path = snapshot_download(
        repo_id=repo_id,
        allow_patterns=allow_patterns,
        local_dir=str(out_dir),
        local_dir_use_symlinks=False
    )
    print(f"Downloaded files to: {local_path}")

if __name__ == "__main__":
    download_quant_clip_models()
