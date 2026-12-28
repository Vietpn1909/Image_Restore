# Checkpoints — Hướng dẫn lấy trọng số mô hình

Các file `.pth` quá lớn nên không nằm trong git. Tải bằng một lệnh, không cần tài khoản
(`run_demo.bat` cũng tự chạy lệnh này):

```bash
python scripts/download_weights.py
```

## Các file được tải

| File | Dung lượng | Nguồn |
|------|-----------|-------|
| `checkpoints/stage3/best.pth` | 422 MB | [GitHub Release v1.0](https://github.com/Vietpn1909/Image_Restore/releases/tag/v1.0), file `stage3_demo.pth` |
| `checkpoints/stage2/best.pth` | 421 MB | [GitHub Release v1.0](https://github.com/Vietpn1909/Image_Restore/releases/tag/v1.0), file `stage2_demo.pth` |
| `checkpoints/pretrained/GFPGANv1.4.pth` | 349 MB | [TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN/releases/tag/v1.3.0) |
| `checkpoints/pretrained/RealESRGAN_x4plus.pth` | 67 MB | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) |
| `gfpgan/weights/detection_Resnet50_Final.pth` | 109 MB | [xinntao/facexlib](https://github.com/xinntao/facexlib/releases) |
| `gfpgan/weights/parsing_parsenet.pth` | 85 MB | [xinntao/facexlib](https://github.com/xinntao/facexlib/releases) |

Nếu tải tay, nhớ đổi `stage3_demo.pth` và `stage2_demo.pth` thành `best.pth` trong đúng thư mục.

Hai file trên Release là bản gọn: giữ nguyên toàn bộ trọng số của mô hình phục chế, chỉ bỏ
bộ phân biệt và trạng thái optimizer. Vì vậy chúng dùng được cho demo và đánh giá, nhưng
không dùng để huấn luyện tiếp được.

## Khi nào dùng checkpoint nào

| Mục đích | Checkpoint cần |
|----------|----------------|
| **Inference** trên ảnh đầu vào (demo, đánh giá cuối) | `stage3/best.pth` |
| **Tiếp tục huấn luyện** từ Stage 3 | Checkpoint đầy đủ `stage3/iter_4000.pth` (không có trên Release) |
| **So sánh ablation** với pipeline trung gian | `stage2/best.pth` |
| **Chỉ chạy Degradation Encoder** | `stage1/best.pth` (không có trên Release) |
| **Khởi tạo huấn luyện từ pretrained gốc** | `pretrained/*.pth` |

## Lưu ý về forward path khi load checkpoint

Stage 2 và Stage 3 được huấn luyện với hai forward path khác nhau, pipeline
inference đã được thiết kế để tự động phát hiện và lựa chọn đúng forward path
tương ứng dựa trên metadata của checkpoint.

- **Stage 2 checkpoint** → tự động dùng `forward_full_upsample` (BG branch
  Real-ESRGAN x4 lên $1024{\times}1024$ rồi downsample về $256$; Face branch
  StyleGAN2 ở $512$ rồi downsample về $256$).
- **Stage 3 checkpoint** → tự động dùng `forward_skip_upsample` (BG branch
  skip conv\_up1/conv\_up2, trực tiếp $256{\times}256$; Face branch vẫn $512$).

Người dùng không cần làm gì thêm — pipeline tự xử lý.

## Tham khảo cross-check

- Mã MD5 của checkpoint, log val_loss và thông tin cấu hình huấn luyện đầy đủ
  được ghi trong `docs/experiments_log.md`.
- File cấu hình tương ứng từng stage nằm trong `configs/`.
