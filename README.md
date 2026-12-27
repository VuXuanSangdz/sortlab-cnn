# SortLab

SortLab nhận dạng rác từ camera hoặc video. Có thể chuyển chế độ trong khi quét, ở toàn màn hình hoặc khi đang tạm dừng video.

- **Một vật** ưu tiên vật tại tâm ảnh. Chạm vào vật hoặc di chuyển điểm ngắm bằng phím mũi tên. Phím Home đưa điểm ngắm về tâm. Trong các khung chứa điểm ngắm, ứng dụng chọn khung có tâm gần nhất. Nếu điểm ngắm nằm ngoài mọi khung, ứng dụng chọn vật gần điểm đó nhất. MobileNetV2 chỉ phân loại vùng được chọn. Bảy thanh hiển thị điểm của từng nhóm cho vật này.
- **Nhiều vật** là chế độ mặc định. Mỗi vật phát hiện được có khung và nhãn cùng màu với thanh điểm tương ứng. Nhãn ghi tên nhóm rác và độ tin cậy. Nếu nhiều vật cùng nhóm, thanh điểm lấy giá trị cao nhất của nhóm đó.

MIRA YOLO11n EXP-019 tìm vị trí rác trước khi MobileNetV2 phân loại. Camera và video phát trực tiếp bằng trình phát của trình duyệt. Hai mô hình cập nhật viền ở nhịp riêng, thích ứng với thời gian xử lý của thiết bị. Nhật ký lưu chế độ, nhãn, điểm và tọa độ chuẩn hóa của từng vật, tối đa một khung hình mỗi giây và 600 dòng gần nhất.

## Chạy thử

Từ thư mục dự án, chạy `bash scripts/build.sh`. Bản dựng cần Bash, curl, sha256sum, Node.js 20+ và npm. Trên Windows dùng Git Bash hoặc WSL. Trước khi phát hành, bản dựng chạy hai mô hình thật trên một khung ghép hai ảnh TrashNet và kiểm tra vị trí vật ở cả hai nửa ảnh. Sau đó chạy `python -m http.server 8000 --bind 127.0.0.1 --directory dist` và mở [localhost:8000](http://localhost:8000). Có thể thay `python` bằng `py` trên Windows.

## Triển khai Render

Kết nối repository GitHub với một Blueprint trên Render. Tệp `render.yaml` khai báo Static Site, lệnh dựng `bash scripts/build.sh` và thư mục phát hành `dist`. Render phục vụ ứng dụng qua HTTPS. Trình duyệt yêu cầu quyền camera khi người dùng chọn Bật camera.

## Kho huấn luyện chung

Mở [SortLab Studio](https://sortlab-cnn.onrender.com/studio.html) bằng khóa quản trị. Người có khóa có thể đọc, thay đổi, tải xuống và xóa toàn bộ kho, huấn luyện và phát hành mô hình. Chỉ chia sẻ khóa với người được phép. Trang nhận dạng không yêu cầu khóa và không tự tải ảnh camera lên.

1. Chọn **Thêm ảnh, video**. Ảnh JPEG, PNG, WebP được lưu thành JPEG tối đa 1.920 px ở cạnh dài. Video MP4, MOV hoặc WebM được lưu nguyên tệp, gồm cả âm thanh nếu có. Tối đa 24 MiB mỗi tệp. Nên dùng MP4 H.264 và cắt các cảnh riêng tư trước khi tải lên.
2. Với video, di chuyển đến vị trí mong muốn và bấm **Lấy khung hiện tại**. Để gán nhãn nhiều thời điểm, lưu từng khung trước khi lấy khung tiếp theo.
3. Chọn loại rác rồi kéo từ góc này sang góc đối diện. Có thể vẽ các khung chồng nhau. **Chọn và sửa** cho phép di chuyển, kéo các góc và sửa nhãn. Có thể dùng **Gợi ý bằng AI** rồi chỉnh từng vật. Mỗi khung tối đa 60 vật.
4. **Lưu nháp** để xem lại trên thiết bị khác. **Duyệt và lưu** để đưa vào tập dữ liệu. Chỉ duyệt khi đã khoanh đủ các vật cần nhận dạng. Nếu có thay đổi đồng thời, tải lại bản mới trước khi chỉnh sửa.
5. Trong **Huấn luyện và phát hành**, tạo một ứng viên, xem số mẫu và kết quả từng nhóm rồi quyết định phát hành hoặc giữ bản cũ. Có thể khôi phục bản đã phát hành trước đó hoặc về bản gốc.

### Mô hình dùng chung

Khi lưu, trình duyệt trích vector 1.280 chiều và bảy điểm ban đầu từ chính mô hình MobileNetV2 của trang nhận dạng. Máy chủ lưu ảnh, vùng khoanh, nhãn và đặc trưng trong PostgreSQL. Bộ huấn luyện chạy trong Node Worker, học một lớp tuyến tính hiệu chỉnh bảy log xác suất bằng 36 lượt gradient descent, cân bằng lớp và điều chuẩn L2. Phần trích đặc trưng CNN được giữ cố định. Trọng số công khai chỉ gồm ma trận 7 × 1.280, phiên bản và mã tương thích. Mẫu cá nhân trong trình duyệt vẫn được áp dụng sau mô hình chung.

Cần ít nhất hai nhãn và hai tệp độc lập cho từng nhãn. Thuật toán cố gắng dành khoảng 20% số tệp để kiểm tra, bảo đảm mỗi nhãn có ở cả hai tập. Các khung cùng video đi chung một tập. Loại bỏ trùng khớp byte, nhưng cần tránh tải lên nhiều bản sao, ảnh chụp liên tiếp hoặc các đoạn cắt của cùng cảnh. Kho giữ nguyên cách chia đã dùng sau lần huấn luyện đầu tiên cho mỗi tệp. Nếu thiếu tệp độc lập cho một nhãn, hãy thêm nguồn mới. Giới hạn mỗi lần huấn luyện trên máy chủ miễn phí là 4.000 vùng đã duyệt.

Chỉ có thể phát hành khi tỷ lệ dự đoán đúng tăng, log loss giảm, mỗi nhãn được đánh giá có ít nhất một mẫu đúng và số mẫu đúng của từng nhóm không giảm so với bản đang dùng. Việc sửa dữ liệu làm mất hiệu lực của ứng viên chưa phát hành. Thử trên các video độc lập trước khi dùng cho công việc thực tế. Kết quả phân loại trên vùng khoanh chưa đo khả năng phát hiện, độ bám khung hay tốc độ camera. Các nhãn chưa có trong tập kiểm tra chưa được đánh giá.

Thiết bị kiểm tra phiên bản khi mở trang nhận dạng qua HTTPS, khi bắt đầu quét, quay lại trang và sau mỗi hai phút quét. Nếu máy chủ đang khởi động hoặc mất mạng, trang dùng trọng số gần nhất đã lưu hoặc bản gốc. Máy chủ không nhận ảnh hay video từ trang quét. Xóa tệp khỏi Studio không thu hồi các trọng số từng được phát hành. Hãy huấn luyện lại hoặc quay về bản gốc nếu cần.

### Hạ tầng và sao lưu

Blueprint riêng `training.render.yaml` quản lý dịch vụ Node.js và PostgreSQL tại Singapore. Chỉ tạo một lần. `DATABASE_URL` được Render liên kết nội bộ. `ADMIN_SHA256` là SHA-256 dạng hex của khóa ngẫu nhiên 32 byte mã hóa base64url, không có ký tự xuống dòng. Giữ tệp khóa bên ngoài repo. Thay giá trị băm trên Render khi cần đổi khóa. Khi đổi địa chỉ, cập nhật `WEB_ORIGIN`, `site/cloud.js` và URL trong các công cụ sao lưu, khôi phục.

Gói [Render miễn phí](https://render.com/docs/free#free-postgres) có 1 GB, hết hạn sau 30 ngày. Kho hiện tại hết hạn lúc **01:24 ngày 26/01/2027 theo giờ Việt Nam** trừ khi thay đổi gói. Ứng dụng giới hạn dung lượng dữ liệu khoảng 620 MiB để chừa chỗ cho hệ quản trị. Tải **Tải bản sao ZIP** sau các đợt gán nhãn và trước khi hết hạn. Kiểm tra tệp giải nén được. ZIP riêng tư chứa tệp đã lưu, khung JPEG, nhãn YOLO, đặc trưng, thông tin chia tập, chỉ số và trọng số các phiên bản, không chứa khóa. Với kho lớn, dùng Node.js 22 để tải theo luồng.

```sh
node scripts/backup.cjs /path/to/SortLab-admin.txt SortLab.zip
node scripts/restore.cjs /path/to/unpacked-archive /path/to/SortLab-admin.txt
```

Chỉ khôi phục từ bản sao đáng tin cậy vào một Studio còn trống. Lệnh khôi phục gửi lại tệp, nhãn, trạng thái duyệt và đặc trưng. Lịch sử và trọng số được giữ trong ZIP để đối chiếu. Sau khi khôi phục cần chia tập, huấn luyện và xét duyệt phiên bản mới. Nếu đã hết hạn cơ sở dữ liệu, phải có kho hoạt động trước khi khôi phục.

### Huấn luyện YOLO trên Google Colab

1. Vào [Studio](https://sortlab-cnn.onrender.com/studio.html), mở **Huấn luyện và phát hành**. Kiểm tra số tệp độc lập cho từng nhãn. Tối thiểu hai nhãn, mỗi nhãn xuất hiện ở ít nhất hai nguồn khác nhau. Có thể thử huấn luyện một phần, nhưng chỉ thay thế bộ phát hiện dùng chung khi cả bảy nhãn có trong tập học và tập kiểm tra.
2. Chọn **Tạo mã Colab**, sao chép mã riêng bắt đầu bằng `slc_`. Mở [notebook YOLO11n](https://colab.research.google.com/github/VuXuanSangdz/sortlab-cnn/blob/main/notebooks/SortLab_YOLO.ipynb). Chọn **Thời gian chạy → Thay đổi loại thời gian chạy → GPU**, bấm **Chạy tất cả** và dán mã khi notebook hỏi. Không dùng khóa quản trị ở Colab. [Hạn mức Colab miễn phí](https://research.google.com/colaboratory/faq.html) có thể thay đổi, GPU có thể không khả dụng. Notebook dừng khi không có GPU.
3. Máy ảo Google nhận ảnh JPEG đã duyệt, tọa độ và danh mục nhãn. Tệp video gốc, nhãn nháp, tên tệp và đặc trưng CNN không nằm trong gói. Ảnh đã duyệt vẫn có thể chứa thông tin riêng tư. Chỉ dùng dữ liệu được phép chuyển sang Google. Không chia sẻ mã hay đầu ra phiên riêng tư. Kết thúc phiên và xóa môi trường chạy khi xong.
4. Mỗi mã cho tải bộ dữ liệu trong 30 phút, gửi lại một ứng viên ONNX trong 12 giờ kể từ lúc tạo. Có thể gửi lại chính tệp đó khi mất phản hồi. Tạo mã mới sẽ vô hiệu hóa mã cũ. Có thể thu hồi mã tại Studio. Dữ liệu đã chuyển sang Google không bị xóa khi thu hồi. Không chỉnh sửa dữ liệu hoặc thay đổi bản đang phát hành trong phiên.
5. Sau khi Colab gửi thành công, chọn **Tải kết quả → So sánh trên ảnh kiểm tra**. Studio chạy hai bộ phát hiện trong trình duyệt trên cùng tối đa 35 ảnh kiểm tra, ưu tiên mỗi nhóm ít nhất một ảnh. Cả hai sử dụng cùng bộ phân loại chung, không áp dụng mẫu cá nhân hay lịch sử chuyển động. Không đóng trang trong khi so sánh. Số đo mAP, precision và recall trong báo cáo Colab là của YOLO trên tập xác thực, không đồng nhất với kết quả kết hợp YOLO và MobileNetV2 của Studio.
6. Studio ghép từng cặp khung theo IoU giảm dần, mỗi khung chỉ được dùng một lần và cần IoU ≥ 0,5. F1 vị trí tính các cặp ghép. F1 đúng khung và nhãn chỉ tính cặp đúng lớp. IoU trung bình tính cả vật bỏ sót với điểm 0. Phiên bản mới cần có ít nhất một dự đoán đúng, không giảm hai F1, IoU và số vật đúng của từng loại, đồng thời phải tăng F1 đúng nhãn hoặc IoU. Các kết quả do trình duyệt quản trị gửi về được đối chiếu với nhãn trên máy chủ. Nên kiểm tra riêng video quay tại hiện trường trước khi đưa vào sử dụng rộng rãi.
7. Chọn **Phát hành cho mọi thiết bị** khi đạt yêu cầu. Các trang nhận dạng kiểm tra phiên bản khi mở trang, bắt đầu quét, trở lại trang và mỗi hai phút lúc quét. Trình duyệt kiểm tra SHA-256 và chạy thử ONNX trước khi thay phiên giữa hai lượt nhận dạng. Có thể dùng lại bản đã phát hành hoặc chọn **Về YOLO gốc**. Việc quay lại không thu hồi các tệp từng công khai. Để tiết kiệm dung lượng, xóa ứng viên không cần dùng. ZIP sao lưu chứa các tệp ONNX trong `detectors/` để lưu trữ, lệnh khôi phục chỉ nạp lại dữ liệu gán nhãn.

### Huấn luyện thủ công trên máy riêng

Phần này tách riêng khỏi nút huấn luyện lớp phân loại. Công cụ dùng [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) với trọng số ban đầu `yolo11n.pt` và chỉ đọc ảnh, nhãn của các tập đã duyệt trong ZIP. Dùng một môi trường Python riêng có PyTorch phù hợp với GPU. Có thể thay `0` bằng `cpu` nếu cần.

```sh
python -m pip install ultralytics==8.3.253 onnx==1.19.1 onnxruntime==1.23.2
python scripts/train_detector.py SortLab.zip --device 0 --epochs 50 --output runs/trial1
```

Kiểm tra `report.json`, mAP50, mAP50–95, precision, recall và tốc độ trên video mục tiêu. Để thử cục bộ một ứng viên đã được duyệt, chạy `python scripts/train_detector.py --stage-reviewed runs/trial1`, sau đó chạy `bash scripts/build.sh`. Bước này yêu cầu đủ bảy nhóm ở cả hai tập. Chỉ sau khi kiểm tra mới đưa hai tệp `models/sortlab-detector.onnx` và `models/sortlab-detector.sha256` vào bản phát hành trang tĩnh. Dữ liệu huấn luyện và khóa riêng không được đưa lên GitHub. Khôi phục bộ phát hiện MIRA bằng cách gỡ hai tệp khỏi bản phát hành tiếp theo.

### Kiểm thử Studio

Chạy `npm ci --prefix server` rồi `npm test --prefix server` để kiểm tra API trên PostgreSQL cục bộ trong bộ nhớ. Để kiểm thử trình duyệt, dựng `dist`, cài `puppeteer-core@24.2.1` cho môi trường kiểm thử, đặt `CHROME_PATH` tới Chrome và chạy `node server/studio-test.cjs /path/to/fixtures` với ba tệp `metal.jpg`, `metal2.jpg`, `plastic.jpg` từ tập kiểm thử TrashNet. Dữ liệu minh họa chỉ dùng để kiểm tra luồng thao tác.

## Mô hình

Bộ phát hiện dùng [MIRA EXP-019](https://huggingface.co/Jeremy341/MIRA-AI) với ngưỡng phát hiện chính 0,25. Thông thường, ứng dụng loại khung trùng khi IoU vượt 0,5. Ở chế độ nhiều vật, hai khung khác nhóm và có tâm đủ xa nhau có thể chồng lấn tới IoU 0,68. Mô hình này được huấn luyện trên năm nhóm vật liệu. Khả năng định vị rác hữu cơ cần được kiểm tra riêng. Các vật che khuất nhau có thể bị bỏ sót.

Ở chế độ **Nhiều vật**, ứng dụng theo dõi vị trí và kích thước từng khung bằng các điểm có độ tương phản cao trên ảnh độ sáng có cạnh dài 192 pixel. Bộ theo dõi ưu tiên điểm nằm ngoài vùng chồng lấn và dùng thuật toán Hungarian để ghép từng vùng phát hiện với một vật đã quan sát. Điểm ghép dựa trên độ chồng lấn, đặc trưng ảnh và nhãn. Khi hai vật ở sát nhau, ứng dụng đòi hỏi nhiều lần quan sát nhất quán hơn trước khi đổi nhãn. Với dự đoán thiếu chắc chắn, điểm vật liệu của MIRA có thể đóng góp tối đa 36% vào điểm phân loại trước khi áp dụng mẫu học.

Nếu tạm mất phát hiện nhưng các điểm ảnh vẫn khớp, nhãn **Đang bám** kèm độ tin cậy của lần nhận dạng gần nhất xuất hiện tối đa 3 lượt phân tích. Giới hạn thời gian thay đổi từ 1,1 đến 2 giây theo tốc độ xử lý của thiết bị. Sau khi ẩn khung, hệ thống có thể ghép lại vật vừa mất khi có phát hiện mới khớp cả vị trí và đặc trưng ảnh trong vòng 2,4 giây kể từ lần xác nhận. Thanh điểm, nhật ký, tệp CSV và mẫu học chỉ dùng các vùng vừa được phân loại. Đổi nguồn, tua video hoặc chuyển chế độ sẽ xóa trạng thái bám vật.

Mỗi lần phân tích có thể kiểm tra thêm tối đa hai vùng. Với vùng có điểm phát hiện từ 0,08 đến dưới 0,25, ứng dụng yêu cầu bộ phân loại đồng ý với nhóm vật liệu ở mức từ 85% hoặc tìm thấy vùng có vị trí và đặc trưng tương đồng ở lần phân tích liền trước. Khi bộ phát hiện bỏ sót vật, ứng dụng có thể kiểm tra lại vùng đã bám tối đa hai lượt liên tiếp bằng đặc trưng CNN mới.

Bộ phân loại dùng trọng số [iAny Waste v1](https://huggingface.co/sengtha/iany-waste-v1) của iAny (E-KHMER Technology), giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Mô hình tham chiếu [TrashNet](https://github.com/garythung/trashnet), Drinking Waste Classification và Waste Classification Data. Mô hình lấy đầu vào RGB NHWC 224 × 224, chuẩn hóa về [-1, 1] và trả bảy điểm softmax. Quy trình dựng khóa phiên bản trọng số và xác minh SHA-256 trước khi phát hành.

Ngưỡng 65% là mặc định của giao diện. Khi điểm cao nhất thấp hơn ngưỡng, khung có nét đứt và nhãn được đánh dấu hỏi. Cần đánh giá riêng trên video thực tế có nhãn để báo cáo độ chính xác cho địa điểm sử dụng.

Ứng dụng chạy suy luận bằng [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html), được phân phối theo [giấy phép MIT](https://github.com/microsoft/onnxruntime/blob/v1.22.0/LICENSE).

## Chế độ xem và học từ ví dụ

Camera mở trong trang. Nút **Toàn màn hình** phóng to toàn bộ khung xem, gồm video, nhãn và đường viền. **Thu nhỏ** trở về bố cục ban đầu. Trên trình duyệt thiếu Fullscreen API cho phần tử HTML, ứng dụng phóng to trong vùng hiển thị của trang.

Chọn **Học từ khung này**, kiểm tra ảnh cắt của từng vật, chọn nhãn đúng rồi nhấn **Xác nhận và học**. Với cùng trình duyệt và địa chỉ website, các lần nhận dạng sau dùng các ví dụ đã lưu để điều chỉnh điểm phân loại trong bảy nhóm hiện có. Mỗi nhóm giữ 24 ví dụ mới nhất. Xóa dữ liệu trang sẽ xóa các ví dụ. Chỉ vector đặc trưng và nhãn được lưu trong IndexedDB trên thiết bị.

Bản dựng thêm một đầu ra đặc trưng ngay trước lớp phân loại cuối vào đồ thị ONNX của iAny. Trọng số gốc được giữ nguyên. Với mỗi vùng YOLO tìm được, hệ thống chuẩn hóa vector và tìm ví dụ gần nhất theo độ tương đồng cosine cho từng nhóm. Điểm CNN được kết hợp với nhãn của ví dụ gần khi độ tương đồng lớn hơn 0,80. Ảnh có nhiều nhãn gần nhau được giảm trọng số học. Đây là học có giám sát từ ví dụ tại thiết bị, áp dụng cho bước phân loại vật liệu.
