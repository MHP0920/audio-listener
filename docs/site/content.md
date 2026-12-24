# audio-whisper — Hướng dẫn sử dụng

Ứng dụng nghe âm thanh trên máy (mặc định là âm thanh hệ thống/loopback, micrô tắt sẵn), ghi lại lời nói cục bộ bằng faster-whisper (tiếng Việt là mặc định) và báo khi nghe thấy tên riêng hoặc từ khóa của bạn.

**Lưu ý quan trọng:** không có cách nào bảo đảm bắt được mọi tên/từ khóa trong tiếng ồn. Hiệu quả phụ thuộc âm thanh, mô hình, ngưỡng và cách bạn thêm biến thể tên.

## Hình ảnh giao diện {#hinh-anh}

![Cửa sổ chính audio-whisper với ô từ khóa, bảng khớp và các nút Correct / Incorrect](img/main_window.png)

![Các kết quả khớp có nhãn nguồn loopback/mic và nút phản hồi Correct / Incorrect](img/matches_feedback.png)

![Hộp thoại duyệt alias đề xuất từ phản hồi Correct](img/alias_review.png)

Ba ảnh trên được sinh lại tự động bằng lệnh sau (offscreen, không tải mô
hình, không mạng, không khóa, không webhook; ghi ra thư mục tạm rồi copy 3 PNG
vào `docs/site/img/`):

```bash
python3 scripts/capture_doc_screenshots.py --output-dir /tmp/anh-minh-hoa
```

Các ví dụ khớp mức **xác nhận** trong ảnh chỉ dùng tên đầy đủ hoặc nghe nhầm
nhỏ cả cụm (ví dụ `Nguyễn Wan An` trên `Nguyễn Văn An`, `thiêu văng bóng em`
trên `thiếu vắng bóng em`); không dùng khớp một phần (ví dụ `quốc tài` trên
`Cao Minh Quốc Thái`) làm ví dụ mức xác nhận.

## 1. Cài đặt {#cai-dat}

### Linux
1. Cài Python 3.10–3.13 và các gói âm thanh: `sudo apt install python3 python3-venv python3-pip pulseaudio-utils libportaudio2 libpulse0 libegl1 libxkbcommon-x11-0 libgl1 libdbus-1-3 libfontconfig1`.
2. Tạo môi trường ảo: `python3 -m venv .venv && . .venv/bin/activate`.
3. Cài ứng dụng: `pip install -r requirements.txt` (hoặc `pip install -e ".[models,keyring]"`).
4. Chạy: `audio-whisper` hoặc `python3 -m audio_whisper.app`.

### Windows
1. Cài Python 64-bit 3.10–3.13 từ python.org và bật “Add Python to PATH”.
2. Mở PowerShell tại thư mục ứng dụng: `py -3 -m venv .venv`, `.\.venv\Scripts\Activate.ps1`.
3. Cài đặt: `py -3 -m pip install -r requirements.txt`.
4. Chạy `audio-whisper` hoặc `python -m audio_whisper.app`. Giao diện Windows và GPU chưa được kiểm chứng trực tiếp trên máy này (**NOT_LIVE_VERIFIED**).

## 2. Sử dụng cơ bản {#su-dung}

- Nguồn âm thanh mặc định là **loopback** (âm thanh hệ thống); **micrô tắt mặc định**, chỉ bật khi cần.
- Chọn mô hình và thiết bị CPU/GPU trong Cài đặt. CPU dùng int8; GPU cần driver CUDA 12 và runtime `requirements-gpu.txt`.
- Nhập tên/từ khóa trong ô Từ khóa. Có thể thêm biến thể bằng cú pháp `Cao Minh Quốc Thái | alias: anh Tèo; Thái | partial=2`.
- Ngưỡng mặc định 80%. Kết quả có 3 mức: **xác nhận**, **có thể**, **bỏ qua**.
- Khi khớp mức xác nhận: chuông kêu tối đa 3 lần, có nút Dừng/Tắt tiếng, ghi thống kê và có thể gửi Discord.
- Nút **đúng/sai** cho mỗi kết quả (nếu bật) lưu cục bộ để tự điều chỉnh ngưỡng theo từng tên và duyệt alias; dữ liệu nằm trên máy, không gửi đi đâu.

## 3. Discord webhook {#discord-webhook}

- Mở Cài đặt, dán URL webhook Discord vào ô Discord, bấm **Áp dụng webhook** rồi **Gửi thử**.
- Webhook có thể gửi tên, câu khớp, thời gian Việt Nam (UTC+7) và điểm từng nguồn; tệp WAV đính kèm là tùy chọn.
- **Cảnh báo quyền riêng tư:** ai có quyền xem kênh Discord đó đều thấy nội dung. Không dùng webhook công khai cho cuộc họp riêng tư.
- Giới hạn Discord khoảng 5 yêu cầu / 2 giây; ứng dụng tự chờ khi gặp mã 429. Không có webhook thật nào được dùng trong kiểm thử.

## 4. Khóa API và dịch vụ bên thứ ba (tùy chọn) {#khoa-api}

- STT bên thứ ba (Groq, Google, Azure) **tắt mặc định** và chỉ chạy khi bạn bật đồng ý, nhập khóa và bật nhà cung cấp.
- Khóa được che trong log/giao diện và lưu trong keyring hệ điều hành hoặc tệp quyền 0600. Không chia sẻ khóa, không dán khóa vào ảnh chụp màn hình.
- **Cảnh báo quyền riêng tư:** khi bật, một đoạn âm thanh quanh chỗ khớp được gửi lên dịch vụ đó. Hãy đọc chính sách của nhà cung cấp trước khi dùng.
- Có hạn mức miễn phí; ứng dụng tự dừng ở 90% hạn mức đã khai báo. Không vượt hạn mức để tránh phát sinh chi phí.
- Trong môi trường kiểm thử, các nhà cung cấp được giả lập; không có khóa thật và không tiêu tiền.

## 5. Quyền riêng tư và dữ liệu trên máy {#quyen-rieng-tu}

- Ứng dụng ghi âm âm thanh hệ thống có thể chứa thông tin cá nhân, mật khẩu, cuộc họp. Chỉ bật khi bạn được phép ghi âm.
- Bản ghi bằng chứng và âm thanh thô nằm trong thư mục dữ liệu trên máy; hãy xóa khi không cần và không đưa lên nơi công khai.
- Mặc định mọi xử lý chạy cục bộ; không có telemetry. Chỉ gửi ra ngoài khi bạn bật Discord webhook hoặc STT bên thứ ba.

## 6. Chẩn đoán 2 phút {#chan-doan}

Chạy lệnh sau, đọc vài tên khi được nhắc, rồi xem báo cáo số liệu:

```bash
python3 -m audio_whisper.diagnose --duration 120 --names "Cao Minh Quốc Thái,đường phố"
```

Báo cáo gồm thời lượng ghi, RMS/đỉnh dBFS, SNR ước lượng, tỷ lệ im lặng, số khớp theo từng tên, RTF, RAM. Đây chỉ là số đo cho lần ghi đó, không phải cam kết “luôn bắt được”.

## 7. Xử lý sự cố {#xu-ly-su-co}

- **Không có âm thanh / không nghe thấy gì:** kiểm tra thiết bị đầu ra đang phát, chọn đúng monitor source trong `pavucontrol` (Linux), kiểm tra cáp/Cổng WASAPI (Windows).
- **Không khớp tên:** thêm alias cho tên (ví dụ tên gọi tắt), kiểm tra dấu tiếng Việt, thử tăng/giảm ngưỡng cẩn thận vì giảm ngưỡng dễ báo nhầm hơn; dùng nút đúng/sai để điều chỉnh.
- **Báo nhầm nhiều:** tăng ngưỡng hoặc dùng mức “xác nhận”; dùng mục “có thể” để xem trước mà không kêu chuông.
- **GPU lỗi:** chọn CPU (int8), cài `pip install -r requirements-gpu.txt`, cập nhật driver; xem hộp thoại Kiểm tra GPU.
- **Discord không gửi:** kiểm tra URL webhook, kết nối mạng, chờ khi bị giới hạn 429; bấm Gửi thử.
- **Chậm:** chọn mô hình tiny/base hoặc tắt lọc VAD/giảm số luồng; xem RTF trong báo cáo chẩn đoán.
- **Mô hình chưa tải:** chọn mô hình đã cài hoặc dùng nút tải trong ứng dụng; CI kiểm thử không tải trọng số thật.

## 8. Trạng thái kiểm chứng {#trang-thai-kiem-chung}

- Windows, GPU (CUDA), Zoom thật, Discord thật và nhà cung cấp STT thật: **NOT_LIVE_VERIFIED**.
- Các số liệu thực nghiệm Mission E nằm trong [báo cáo Mission E](../REPORT_v6.md): có mục MEASURED và NOT MEASURED; các phương pháp không vượt baseline bị để **OFF**.
- Không có tuyên bố “luôn bắt được” giọng nói trong môi trường ồn.
