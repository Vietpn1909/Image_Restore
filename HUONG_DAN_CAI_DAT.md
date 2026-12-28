# Hướng dẫn cài đặt và chạy demo

Tài liệu này hướng dẫn từng bước cài đặt môi trường, tải mô hình và chạy demo
phục chế ảnh chân dung cũ trên máy cá nhân.

## 1. Yêu cầu hệ thống

### Phần cứng tối thiểu

- **CPU**: Intel Core i5 (gen 8+) hoặc tương đương.
- **RAM**: 8 GB.
- **Ổ cứng**: 10 GB trống cho mô hình và môi trường.
- **GPU (tùy chọn nhưng khuyến nghị)**: NVIDIA với $\geq 4$ GB VRAM.

### Phần cứng khuyến nghị

- **GPU**: NVIDIA T4 / RTX 2060 / RTX 3060 trở lên, $\geq 8$ GB VRAM.
- Đã kiểm chứng trên RTX 5070 Ti 16 GB (Windows 11).

### Phần mềm

- **Hệ điều hành**: Windows 10/11, Ubuntu 20.04+, macOS 12+.
- **Python**: 3.11 (basicsr 1.4.2 và gfpgan chưa chạy được trên Python 3.13).
- **Driver NVIDIA**: hỗ trợ CUDA 12.8 trở lên (GPU RTX 50 bắt buộc dùng torch $\geq 2.7$ bản cu128).

## 2. Cài đặt môi trường

### Bước 1 — Tải mã nguồn

```bash
git clone https://github.com/Vietpn1909/Image_Restore.git
cd Image_Restore
```

Không có git thì bấm **Code → Download ZIP** trên trang GitHub rồi giải nén.

### Cách nhanh (Windows) — một lệnh

Cài [Python 3.11](https://www.python.org/downloads/release/python-3119/) trước (giữ mục
"py launcher" khi cài), rồi mở terminal trong thư mục dự án:

```bat
.\setup_env.bat
```

Script tạo `venv` bằng Python 3.11, cài torch 2.11 + CUDA 12.8, cài basicsr đúng cách,
cài `requirements.txt` rồi vá lỗi import của basicsr. Chạy `setup_env.bat --force` để
xóa và tạo lại venv. Máy không có GPU NVIDIA vẫn dùng
được lệnh này, demo sẽ tự chạy bằng CPU. Xong thì chuyển sang Mục 4. Các bước 2–5 dưới đây là cách cài thủ công.


### Bước 2 — Tạo môi trường ảo Python

**Với conda** (khuyến nghị):

```bash
conda create -n vnrestore python=3.11 -y
conda activate vnrestore
```

**Với venv**:

```bash
python3.11 -m venv venv      # Windows: py -3.11 -m venv venv
# Linux/macOS
source venv/bin/activate
# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

### Bước 3 — Cài PyTorch

**Có GPU NVIDIA** (CUDA 12.8, chạy được cả RTX 50):

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

**Chỉ CPU** (chạy chậm hơn nhiều, không khuyến nghị cho demo):

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
```

### Bước 4 — Cài các package phụ thuộc còn lại

`setup.py` của basicsr import torch, nên phải cài nó trước với `--no-build-isolation`:

```bash
pip install --upgrade pip setuptools wheel
pip install --no-build-isolation basicsr==1.4.2
pip install -r requirements.txt
```

Đợi khoảng 5 phút cho các package cài hoàn tất.

### Bước 5 — Vá lỗi import của basicsr (chỉ thực hiện một lần)

Phiên bản `basicsr 1.4.2` import một module đã bị xóa khỏi `torchvision >= 0.16`,
chạy đoạn lệnh sau để vá:

```bash
python -c "import importlib.util as u, pathlib as p; f = p.Path(u.find_spec('basicsr').submodule_search_locations[0], 'data', 'degradations.py'); t = f.read_text(encoding='utf-8'); f.write_text(t.replace('torchvision.transforms.functional_tensor', 'torchvision.transforms.functional'), encoding='utf-8'); print('Patched', f)"
```

## 3. Tải mô hình đã huấn luyện

Trên Windows, `run_demo.bat` tự tải trong lần chạy đầu nên có thể bỏ qua mục này.
Các trường hợp khác, chạy:

```bash
python scripts/download_weights.py
```

Lệnh này tải khoảng 1.4 GB, không cần tài khoản. File đã có thì được giữ nguyên, nên có thể
chạy lại nếu bị rớt mạng. Danh sách file và link tải tay: `checkpoints/README.md`.

## 4. Chạy demo

### Cách 1 — Demo qua giao diện web Gradio (khuyến nghị)

Trên Windows, chạy `.\run_demo.bat` (tự mở trình duyệt). Dùng `.\run_demo.bat public` nếu cần
thêm link public qua Cloudflare (cần cài `cloudflared`). Hoặc chạy thủ công:

```bash
# Windows cần đặt PYTHONUTF8=1 trước, nếu không script lỗi khi in ký tự tiếng Việt / "✓"
python scripts/demo_gradio.py
```

Sau khi khởi động, mở trình duyệt và truy cập `http://localhost:7860`.

**Tab "Phục chế ảnh"**

1. Tải ảnh chân dung lên. Nên cắt sát khuôn mặt và gần vuông, vì ảnh luôn được đưa về
   256×256 khi xử lý.
2. Chọn phương pháp: Stage 3 (đề xuất), Stage 2, GFPGAN gốc hoặc Real-ESRGAN gốc.
3. Bấm "Phục chế". Lần đầu chọn mỗi phương pháp mất thêm vài giây để nạp mô hình. Sau đó mỗi
   ảnh 256×256 mất dưới 1 giây trên RTX 5070 Ti, khoảng 4 giây khi chạy bằng CPU của cùng máy.

**Tab "Tạo ảnh LQ"**: không có sẵn ảnh cũ thì tải lên một ảnh chân dung rõ nét, chọn mức
hỏng, tải ảnh hỏng về rồi đưa sang tab phục chế.

### Cách 2 — Đánh giá định lượng trên tập test

```bash
python scripts/evaluate_pipeline.py \
    --stage2 checkpoints/stage2/best.pth \
    --stage3 checkpoints/stage3/best.pth \
    --gfpgan checkpoints/pretrained/GFPGANv1.4.pth \
    --test_dir duong_dan/celeba_hq_256 \
    --output_dir results/eval
```

Tập ảnh CelebA-HQ không nằm trong repo, cách tải xem `data/README.md`. Kết quả gồm bảng
metric (PSNR, SSIM, LPIPS, ID-similarity) và bảng LaTeX trong `results/eval/`.

## 5. Huấn luyện lại từ đầu (tùy chọn)

Cần GPU $\geq 15$ GB VRAM (Kaggle T4 là phù hợp nhất).

```bash
# Stage 1 (warmup Degradation Encoder, ~30 phút trên T4)
python scripts/train.py --config configs/stage1_warmup.yaml

# Stage 2 (medium fine-tuning, ~3 giờ trên T4)
python scripts/train.py --config configs/stage2_medium.yaml

# Stage 3 (hard fine-tuning + domain shift, ~2 giờ trên T4)
python scripts/train.py --config configs/stage3_hard.yaml
```

Chi tiết về cấu hình huấn luyện đầy đủ và các bước tiền xử lý dữ liệu xem trong
`data/README.md` và `docs/experiments_log.md`.

## 6. Khắc phục sự cố thường gặp

**Lỗi `CUDA out of memory`**: khi chạy demo, thêm `--device cpu`; khi huấn luyện, giảm batch size
trong file config (`stage*_*.yaml`).

**Lỗi import `basicsr.data.degradations`**: chưa thực hiện Bước 5 ở Mục 2,
quay lại thực hiện rồi chạy lại demo.

**Không tải được trọng số**: kiểm tra mạng rồi chạy lại `python scripts/download_weights.py`,
hoặc tải tay theo link trong `checkpoints/README.md`.

**Kết quả phục chế bị méo**: kiểm tra ảnh đầu vào đã cắt gần vuông và khuôn mặt nằm giữa chưa.

**Demo Gradio không mở được**: kiểm tra port 7860 không bị chiếm bởi tiến trình
khác (`netstat -ano | findstr :7860` trên Windows). Có thể đổi port bằng tham số
`--port 7870` khi chạy `demo_gradio.py`.

