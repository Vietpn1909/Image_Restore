"""
Tải toàn bộ trọng số cần cho demo (khoảng 1.4 GB), không cần tài khoản.

Cách dùng:
    python scripts/download_weights.py           # tải file còn thiếu
    python scripts/download_weights.py --check   # chỉ xem file nào thiếu

Chạy lại bao nhiêu lần cũng được: file đã có thì giữ nguyên, không ghi đè.
File tải về được đối chiếu SHA-256 trước khi đặt vào đúng chỗ. Chỉ dùng thư viện
chuẩn của Python.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = "https://github.com/Vietpn1909/Image_Restore/releases/download/v1.0"

# (đường dẫn trong project, URL, kích thước byte, SHA-256)
FILES = [
    ("checkpoints/stage3/best.pth",
     f"{RELEASE}/stage3_demo.pth", 421830664,
     "21040481c34cf84fbabc7ff1e26d60e05bb92d89b4caf0c3d3e0807fa9ebdd91"),
    ("checkpoints/stage2/best.pth",
     f"{RELEASE}/stage2_demo.pth", 421386094,
     "c7c5d6c4c6e8792e128afeb91f72458d8f7c6769b1ed2dfbb834d7c874f70ef2"),
    ("checkpoints/pretrained/GFPGANv1.4.pth",
     "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
     348632874,
     "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad"),
    ("checkpoints/pretrained/RealESRGAN_x4plus.pth",
     "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
     67040989,
     "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"),
    # Hai file dưới: thư viện gfpgan dùng để tìm và tách khuôn mặt
    ("gfpgan/weights/detection_Resnet50_Final.pth",
     "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
     109497761,
     "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d"),
    ("gfpgan/weights/parsing_parsenet.pth",
     "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
     85331193,
     "3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2"),
]


def download(url: str, dest: Path, size: int, sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest, done, shown = hashlib.sha256(), 0, -1
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                percent = done * 100 // size
                if percent != shown:
                    shown = percent
                    print(f"\r    {percent:3d}%  {done / 1e6:.0f}/{size / 1e6:.0f} MB",
                          end="", flush=True)
        print()
        if digest.hexdigest() != sha256:
            raise OSError("file tải về bị thiếu hoặc hỏng (sai SHA-256)")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Tải trọng số cho demo")
    parser.add_argument("--check", action="store_true",
                        help="chỉ liệt kê file còn thiếu, không tải")
    args = parser.parse_args()

    missing = [f for f in FILES if not (ROOT / f[0]).exists()]
    if not missing:
        print("Đã có đủ trọng số cho demo.")
        return 0

    print(f"Còn thiếu {len(missing)} file, "
          f"tổng {sum(f[2] for f in missing) / 1e6:.0f} MB:")
    for rel, _, size, _ in missing:
        print(f"  - {rel} ({size / 1e6:.0f} MB)")
    if args.check:
        return 1

    failed = []
    for rel, url, size, sha256 in missing:
        print(f"Đang tải {rel}")
        try:
            download(url, ROOT / rel, size, sha256)
        except OSError as e:
            print(f"\n  [LỖI] {e}\n  Có thể tải tay từ {url}\n  rồi lưu thành {rel}")
            failed.append(rel)

    if failed:
        print(f"Chưa tải được {len(failed)} file. Kiểm tra mạng rồi chạy lại lệnh này.")
        return 1
    print("Đã tải đủ trọng số cho demo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
