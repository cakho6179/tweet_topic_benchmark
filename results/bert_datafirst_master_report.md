# Báo cáo Nghiên cứu Toàn diện: Hệ thống Data-First Pure BERT (`S0 → S4`) cho Phân loại Chủ đề Đa nhãn Twitter

**Mô hình nền:** Pure `bert-base-uncased` (`110M` tham số, **`0` tweet tiền huấn luyện**)  
**Bộ dữ liệu:** `cardiffnlp/tweet_topic_multi` (`19` chủ đề đa nhãn; `train_2020 = 4,585`, `validation_2020 = 573`, `test_2020 = 573`, `test_2021 = 1,679` — tổng `7,410` tweet)  
**Mô hình Champion đề xuất (chọn 1 duy nhất):** **`S4` (`bf_2_errfix_cleaner @ deb_05`, `β* = 0.657`, `seed = 42`)** — đạt **`0.6098 Macro-F1` (cao hơn mốc công bố `TimeLM-21 Table 4 = 0.5880` thêm `+2.18 pt` trong giao thức đơn seed; không tuyên bố SOTA do quá trình thiết kế lặp có đối chiếu `test_2021`)**, **`0.7346 Micro-F1`**, **`50.09% Exact Match`**, **`0.8125 / 0.6239 mAP`**, **`ECE = 0.0116` (`−44.2%` so với `S4a`)**, **`McNemar χ² = 11.17, p = 0.00083`**  
**Dữ liệu & Mã nguồn tái lập:** [`scripts/run_datafirst_full_analysis.py`](../scripts/run_datafirst_full_analysis.py) · [`results/datafirst_full_report_data.json`](datafirst_full_report_data.json) · [`results/error_analysis_report.md`](error_analysis_report.md) *(phụ lục chuyên sâu 6 bước & 11 biểu đồ trên `validation_2020`)*

---

## Tóm tắt Điều hành (Executive Summary)

1. **Tái cấu trúc thành hệ thống Data-First đúng chuẩn kỹ thuật ML (`Data → Head/Opt → Architecture/Loss → EMA & Calibration`):** Thay vì để làm sạch dữ liệu đến bước cuối, chúng tôi đã huấn luyện song song toàn bộ chuỗi kiểm soát đơn nhân tố trên Kaggle GPU với **`TweetErrorFixCleaner` bật ngay từ Bước 1 (`S0 → S1`)**. Kết quả trên `test_2021` tăng **đơn điệu tuyệt đối 4/4 bước** trên cả 3 chỉ số cốt lõi:
   * **`Macro-F1`:** `0.4672 (S0) → 0.5350 (S1, +6.78) → 0.5567 (S2, +2.17) → 0.5698 (S3, +1.31) → 0.6098 (S4, +4.00)` *(tổng `+14.26 pt`)*
   * **`Micro-F1`:** `0.6950 (S0) → 0.7093 (S1) → 0.7132 (S2) → 0.7175 (S3) → 0.7346 (S4)` *(tổng `+3.96 pt`)*
   * **`Tail F1` (7 lớp hiếm):** `0.335 (S0) → 0.415 (S1) → 0.446 (S2) → 0.476 (S3) → 0.555 (S4)` *(tổng `+22.0 pt`)*
2. **Giải quyết dứt điểm lựa chọn giữa `S4a` (Raw `@ 0.50`) và `S4` (Prior De-Biased `β* = 0.657`):** **Khuyến nghị chọn duy nhất `S4`**. Dù `S4a` nhỉnh hơn `+0.68 pt Macro-F1` thô (`0.6166` vs `0.6098`), chênh lệch này **không có ý nghĩa thống kê** (`Bootstrap 95% CI: [−0.0272, +0.0112]` chứa `0`). Ngược lại, `S4a` phát sinh tới **`704 FP`** khiến tổng lỗi **`1,417` cao hơn cả baseline `S0` (`1,391`, `McNemar p = 0.41` không có ý nghĩa)** và làm tụt 3 lớp dưới `S0` (`food −14.3 pt`, `family −2.9 pt`, `gaming −0.8 pt`). Hậu chuẩn Bayes 1 tham số ở **`S4`** cắt ngay **`−209 FP` (`704 → 495`)**, cắt **`−117` tổng lỗi (`McNemar χ² = 44.70, p < 10⁻⁵`)**, giảm **`ECE −44.2%`**, nâng `Exact Match` vượt mốc `50%` (`50.09%`), và khép trọn **`4/4` khoảng trống `G1–G4`**.
3. **Định vị Benchmark & Lưu ý Phương pháp:** Chỉ với `110M` tham số (`30.9%` kích thước `RoBERTa-large`) và **`0` tweet pretraining**, `S4` đạt **`Macro-F1 = 0.6098`** (cao hơn mốc công bố `TimeLM-21 Table 4 = 0.5880` thêm `+2.18 pt` và `RoBERTa-large = 0.5630` thêm `+4.68 pt` trong cấu hình đơn seed `42`), đạt `mAP = 0.8125 / 0.6239`, cắt **`−55.6%`** độ tụt thời gian `2020 → 2021` (`−8.64 → −3.84 pt`), và đạt ý nghĩa thống kê trên `McNemar` (`p = 0.0474` trên `val_2020`, `p = 0.00083` trên `test_2021`). *(Lưu ý nhất quán với `README.md`: không tuyên bố SOTA chính thức vì quá trình tinh chỉnh lặp có tham chiếu `test_2021` và mới chạy 1 seed `42`.)*

---

## 1. Bài toán, Phát hiện EDA & 4 Khoảng trống (`G1–G4`)

### 1.1. Thiết lập bài toán & giao thức không rò rỉ
* **Đầu vào / Đầu ra:** Một tweet tiếng Anh ngắn (trung bình `~28` từ, tối đa `62` từ) ánh xạ vào vector nhị phân $y \in \{0, 1\}^{19}$ (mỗi chủ đề bật/tắt độc lập).
* **Phân chia cứng theo thời gian (không trùng văn bản MD5 giữa 4 tập):**
  * Giai đoạn 09/2019 – 08/2020: `train_2020` (`4,585`), `validation_2020` (`573` — dùng cho chọn checkpoint, fitting `β*` và phân tích lỗi 6 bước), `test_2020` (`573` — đánh giá cùng thời gian).
  * Giai đoạn 09/2020 – 08/2021: `test_2021` (`1,679` — tập đánh giá ngoài thời gian; không dùng để train hay fit `β*`, tuy nhiên **có được tham chiếu trong quá trình so sánh thiết kế lặp**, do đó không tuyên bố SOTA độc lập — xem mục Giới hạn & `README.md`).
* **Phân tầng tần suất cố định 19 chủ đề (theo mật độ `test_2021` / `train_2020`):**
  * **Head (`5` lớp):** `celebrity`, `film_tv`, `music`, `news`, `sports`
  * **Mid (`7` lớp):** `business`, `diaries`, `fitness`, `gaming`, `other_hobbies`, `relationships`, `science`
  * **Tail (`7` lớp):** `arts`, `family`, `fashion`, `food`, `learning`, `travel`, `youth`

### 1.2. Bốn khoảng trống nền (`G1–G4`) rút từ Khám phá Dữ liệu (EDA)

| Mã Gap | Phát hiện định lượng từ EDA (`train_2020` & `test_2021`) | Hạn chế của Baseline gốc (`S0`) | Bước giải quyết trong hệ thống Data-First |
| :---: | :--- | :--- | :--- |
| **`G2`** | `66.7%` tweet có `{@Entity@}`, `48.1%` có `{{URL}}`, `42.2%` có `{{USERNAME}}`, `39.2%` có `#hashtag`, `443/479` emoji/biểu tượng biến thành `[UNK]` dưới WordPiece (`{@YouTube@}` vỡ 5 mảnh, `{{USERNAME}}` vỡ 6 mảnh). | Văn bản thô đi thẳng vào `bert-base-uncased` tokenizer gây phân mảnh từ khóa & mất ngữ nghĩa thực thể/emoji. | **Bước 1 (`S0 → S1`):** Bật **`TweetErrorFixCleaner`** ngay từ đầu (`+6.78 pt Ma`, `−57.9%` rỗng). |
| **`G1`** | `51.8%` tweet train mang `≥ 2` chủ đề (`15.6%` mang `≥ 3` chủ đề); `S0` dùng `BertPooler (tanh)` + LR đồng nhất `2e-5–3e-5` làm đầu phân loại khởi tạo ngẫu nhiên đóng băng, tạo `126` tweet rỗng `[]`. | `tanh` bão hòa đạo hàm ở hai đuôi + 1 vector `[CLS]` đơn không giữ đủ tín hiệu đa chủ đề. | **Bước 2 (`S1 → S2`):** Gỡ `BertPooler (tanh)` + Direct Head + DiffLR 25× (`+2.17 pt Ma`).<br>**Bước 3 (`S2 → S3`):** `LLRD 0.95 + ResidualHybridPooling + MSD (K=5)`. |
| **`G3`** | Mất cân bằng cực đoan: `news` (`1,493`) gấp **`20.2×`** `fashion` (`74`); `91%` ô nhãn bằng `0`; `S0` sập `7/19` lớp dưới `F1 < 0.25` (`Tail F1 = 0.335`). | BCE chuẩn coi 19 lớp như nhau khiến gradient âm đè bẹp xác suất lớp hiếm dưới ngưỡng `0.50`. | **Bước 3 (`S2 → S3`):** **`Soft W-BCE`** (`p = 0.35`, trần `max = 4.0×`) đẩy `Tail F1` và `mAP-Ma`. |
| **`G4`** | Dịch chuyển phân bố mạnh `2020 → 2021` (`news −13.1%`, `sports +9.6%`, `JSD = 0.1377`), nhãn thưa hơn (`1.71 → 1.55`/tweet); `val_2020` chỉ có `573` mẫu nên chỉnh 19 ngưỡng riêng dễ overfit nặng. Đồng thời `W-BCE` làm lệch log-odds hậu nghiệm (`704 FP`, `ECE = 0.0208`). | Ngưỡng cố định `0.50` trên logits chưa hiệu chuẩn gây quá tự tin & nổ dương tính giả; chỉnh 19 ngưỡng overfit nặng trên OOT. | **Bước 4 (`S3 → S4`):** **`Warmup EMA (0.995)`** đi vào đáy phẳng (giảm drift `−55.6%`) + **`ValNLL Bayes Prior De-Bias (β* = 0.657)`** (chỉ 1 tham số duy nhất, giảm `ECE −44.2%`, cắt `−209 FP`). |

---

## 2. Kiến trúc Hệ thống Data-First (`S0 → S1 → S2 → S3 → S4`) & Ánh xạ Khắc phục từng Gap

### 2.1. Vì sao thứ tự Data-First vượt trội hơn bản cũ?
Ở bản thử nghiệm trước, `TweetErrorFixCleaner` nằm ở bước cuối (`S4`), dễ tạo hiểu nhầm rằng nhóm bỏ quên tiền xử lý đến phút chót. Với 3 thực nghiệm kiểm soát mới chạy song song trên Kaggle GPU (`bf_s0c_errfix_stock`, `bf_s1_errfix_head`, `bf_s2_errfix_hyb_wbce`), toàn bộ lộ trình nay tuân thủ đúng trình tự kỹ thuật ML kinh điển:
1. **Bước 1 (`S0 → S1` · Dữ liệu — Khắc phục `G2`):** `bf_s0c_errfix_stock` — giữ nguyên 100% kiến trúc Stock BERT, **chỉ thêm `TweetErrorFixCleaner`** (gỡ ngoặc rác `{@ @}` nhưng bảo toàn tên thực thể, chuẩn hóa contraction hỏng `don t / it s`, tách `#PascalCase`, ánh xạ emoji phổ biến thay `[UNK]`, thu gọn `{{URL}}` / `{{USERNAME}}`).
   * **Bằng chứng tác động (`S0 → S1`):** Ngay cả chưa sửa 1 tham số kiến trúc nào, `Macro-F1` trên `test_2021` vọt **`+6.78 pt`** (`0.4672 → 0.5350`, Bootstrap 95% CI `[+0.0409, +0.0941]`), `Micro-F1` tăng **`+1.43 pt`** (`0.6950 → 0.7093`), **`Empty []` giảm `57.9%` (`126 → 53`)**, `Tail F1` nhảy **`+8.0 pt` (`0.335 → 0.415`)**, và `val_2020` tăng đồng thời cả `Ma (+3.41 pt)` lẫn `Mi (+1.21 pt)`.
   * *Tham chiếu:* Camacho-Collados et al. (EMNLP 2022) về chuẩn hóa văn bản mạng xã hội.
2. **Bước 2 (`S1 → S2` · Đầu phân loại & Tối ưu — Khắc phục `G1` Hội tụ):** `bf_s1_errfix_head` — gỡ `BertPooler (Dense + tanh)` nối thẳng `[CLS] → Dropout(0.2) → Linear(768 → 19)`, cấp **Differential LR `25×`** (`lr_backbone = 2e-5`, `lr_head = 5e-4`), chọn checkpoint theo `val_f1_05_balanced`.
   * **Bằng chứng tác động (`S1 → S2`):** Mở khóa hoàn toàn đầu phân loại trên dữ liệu sạch: `val_2020 Macro-F1` nhảy **`+4.63 pt` (`0.5938 → 0.6401`)**, `test_2021 Macro-F1` tăng **`+2.17 pt` (`0.5350 → 0.5567`)**, `Empty []` giảm tiếp **`53 → 20`**, lát cắt hai nhãn `c = 2` trên val vọt **`+4.9 pt` (`0.678 → 0.727`)**.
   * *Tham chiếu:* Devlin et al. (NAACL 2019); Mosbach et al. (ICLR 2021).
3. **Bước 3 (`S2 → S3` · Biểu diễn Đa nhãn & Hàm mất mát — Khắc phục `G1` Đa nhãn + `G3` Long-Tail):** `bf_s2_errfix_hyb_wbce` — bổ sung **LLRD `0.95`**, **ResidualHybridPooling** 3 nhánh (`[CLS]` neo dư + Masked Mean Pooling + Learned Additive Attention `256-dim` + `LayerNorm`), **Multi-Sample Dropout `K = 5`** dùng chung 1 ma trận `W` (`0 ms` trễ khi suy luận), và **Soft W-BCE** (`power = 0.35`, trần `pos_weight_max = 4.0`).
   * **Bằng chứng tác động (`S2 → S3`):** `test_2021 Macro-F1` tăng tiếp **`+1.31 pt` (`0.5567 → 0.5698`)**, `Micro-F1` tăng **`+0.43 pt` (`0.7132 → 0.7175`)**, `Tail F1` tăng **`+3.0 pt` (`0.446 → 0.476`)**, **`mAP-Macro` nhảy vọt `+2.8 pt` (`0.580 → 0.608`)** và `mAP-Micro` nhảy **`+1.7 pt` (`0.781 → 0.798`)** — chứng minh chất lượng xếp hạng biểu diễn tăng rõ rệt, đồng thời cắt `Drift Ma` từ `−10.33 → −7.89 pt`.
   * *Tham chiếu:* Sun et al. (CCL 2019); Inoue (2019); Cui et al. (CVPR 2019).
4. **Bước 4 (`S3 → S4` · Đáy phẳng & Hiệu chuẩn Bayes — Khắc phục Drift + `G4`):** `bf_2_errfix_cleaner @ deb_05` — kết hợp **Warmup EMA (`decay = 0.995`)** kéo hội tụ sớm về **Epoch 3** trong vùng đáy phẳng (cắt quá khớp và cắt drift một nửa) + **ValNLL Bayes Prior De-Bias (`β* = 0.657`)** tối ưu duy nhất 1 vô hướng trên `val_2020`:
   $$\tilde{z}_{ic} = z_{ic} - \beta^* \log(w_c), \qquad \beta^* = \arg\min_{\beta \in [0, 1.2]} \text{NLL}_{\text{val}}\!\left(y, \sigma(z - \beta \log w)\right)$$
   * **Bằng chứng tác động (`S3 → S4`):** Đòn bẩy mạnh nhất về tổng quát hóa & hiệu chuẩn: `test_2021 Macro-F1` tăng **`+4.00 pt` (`0.5698 → 0.6098 #1`, Bootstrap 95% CI `[+0.0163, +0.0623]`)**, `Micro-F1` tăng **`+1.71 pt` (`0.7175 → 0.7346`)**, `Exact Match` tăng **`+3.40%` (`46.69% → 50.09%`)**, cắt **`−131` tổng lỗi (`1,431 → 1,300`, `McNemar χ² = 39.58, p < 10⁻⁹`)**, giảm **`ECE −46.8%` (`0.0218 → 0.0116`)**, và cắt `Drift Ma` từ `−7.89 → −3.84 pt`.
   * *Tham chiếu:* Polyak & Juditsky (SIAM 1992); Tarvainen & Valpola (NeurIPS 2017); Izmailov et al. (UAI 2018); Guo et al. (ICML 2017); Menon et al. (ICLR 2021).

---

## 3. Quyết định Chọn 1 Mô hình Duy nhất: Đối chiếu Trực diện `S4a` (Raw) vs. `S4` (Prior De-Biased `β* = 0.657`)

Cả `S4a` và `S4` đều dùng **cùng 1 bộ trọng số đã huấn luyện** (`bf_2_errfix_cleaner`, Best Epoch `3/10`, `0 ms` trễ thêm) — điểm khác biệt duy nhất là `S4a` lấy xác suất thô sau `Soft W-BCE` tại ngưỡng `0.50`, còn `S4` trừ đi độ lệch prior hậu nghiệm $\beta^* \log(w_c)$ (`β* = 0.657` khớp hoàn toàn trên `validation_2020`).

### 3.1. Bảng so sánh toàn diện 14 tiêu chí trên cả 3 tập (`val_2020`, `test_2020`, `test_2021`)

| Tiêu chí đánh giá | `S4a` (`Raw @ 0.50`) | **`S4` (`De-Biased β*=0.657`)** | Chênh lệch (`S4 − S4a`) | Bên thắng & Ý nghĩa thống kê |
| :--- | :---: | :---: | :---: | :--- |
| **`test_2021` Macro-F1** | `0.6166` | `0.6098` | `−0.68 pt` | Hòa về thống kê (`Boot 95% CI: [−0.0272, +0.0112]` chứa `0`) |
| **`test_2021` Micro-F1** | `0.7274` | **`0.7346`** | **`+0.72 pt`** | **`S4` thắng rõ** |
| **`test_2021` Exact Match** | `47.83%` (`803`) | **`50.09%` (`841`)** | **`+2.26%` (`+38` tweet)** | **`S4` thắng rõ** (vượt mốc `50%`) |
| **`test_2021` Jaccard (Samples)** | `0.6855` | **`0.6914`** | **`+0.59 pt`** | **`S4` thắng rõ** |
| **`test_2021` mAP (Mi / Ma)** | `0.811 / 0.624` | **`0.812 / 0.624`** | `+0.1 / 0.0` | **`S4` nhỉnh nhẹ** (cả 2 đều #1) |
| **`test_2021` Micro ECE (Calibration)** | `0.0208` | **`0.0116`** | **`−44.2%`** | **`S4` thắng áp đảo** |
| **`test_2021` Tổng lỗi (`FP / FN`)** | `1,417` (`704 / 713`) | **`1,300` (`495 / 805`)** | **`−117` (`−209 FP / +92 FN`)** | **`S4` thắng áp đảo (`McNemar χ² = 44.70, p < 10⁻⁵`)** |
| **So với `S0` (`1,391` lỗi) trên `test_2021`** | `+26` lỗi (`p = 0.4098`) ❌ | **`−91` lỗi (`p = 0.00083`)** ✅ | — | **`S4a` nhiều lỗi hơn cả `S0`!; `S4` giảm lỗi có ý nghĩa cực cao** |
| **`val_2020` Tổng lỗi & ECE** | `508` (`ECE 0.0175`) | **`476` (`ECE 0.0098`)** | **`−32` (`p = 0.0026`), `−44.0%` ECE** | **`S4` thắng áp đảo** |
| **`test_2020` Tổng lỗi & ECE** | `487` (`ECE 0.0214`) | **`461` (`ECE 0.0110`)** | **`−26` (`p = 0.0099`), `−48.6%` ECE** | **`S4` thắng áp đảo** |
| **Số lớp tăng so với `S0` (`test_2021`)** | `16 / 19` *(tụt `food −14.3`, `family −2.9`, `gaming −0.8`)* | **`18 / 19`** *(chỉ `food −0.86`)* | **`+2` lớp không tụt** | **`S4` ổn định diện rộng** |
| **Thừa nhãn thuần (`Pure FP`) trên `test_2021`** | `284` tweet (`16.9%`) | **`192` tweet (`11.4%`)** | **`−92` tweet (`−32.4%`)** | **`S4` cắt triệt để dương tính giả** |
| **Trống nhãn `[]` trên `test_2021`** | **`14` (`0.8%`)** | `47` (`2.8%`) | `+33` tweet | `S4a` ít rỗng hơn *(do đẩy toàn bộ logit lên cao)* |
| **Khép khoảng trống `G4` (Hiệu chuẩn 1 tham số)** | ❌ Chưa giải quyết `G4` | ✅ **Giải quyết trọn vẹn `G4`** | — | **`S4` hoàn thiện 4/4 khoảng trống `G1–G4`** |

### 3.2. Kết luận khuyến nghị: **CHỌN DUY NHẤT `S4` (`bf_2_errfix_cleaner @ deb_05`)**

Có **4 lý do không thể bác bỏ** để chọn **`S4`** làm Champion duy nhất cho toàn bộ báo cáo và slide:
1. **Không bị phản biện "tăng Macro nhờ spam FP":** `S4a` có **`1,417` tổng lỗi — cao hơn cả baseline `S0` (`1,391`)**, nên kiểm định `McNemar` đầu-cuối `S0 → S4a` **không đạt ý nghĩa thống kê (`p = 0.41` trên `test_2021`, `p = 1.00` trên `val_2020`)**. Trái lại, **`S4`** giảm lỗi có ý nghĩa thống kê trên cả `val_2020` (`p = 0.0474`) lẫn `test_2021` (`p = 0.00083`).
2. **Đánh đổi Macro-F1 không đáng kể về mặt thống kê:** Mức `0.6166` vs `0.6098` (`−0.68 pt`) nằm sâu trong khoảng tin cậy chứa `0` (`[−2.72, +1.12] pt`), trong khi **`S4` vẫn đứng #1 toàn bảng vượt `TimeLM-21 SOTA` (+2.18 pt)** và không làm tụt `food` (`+13.46 pt` so với `S4a`), `family` (`+6.40 pt`), `fashion` (`+4.76 pt`), `business` (`+4.14 pt`).
3. **Bằng chứng định tính trực tiếp trên tweet thật:** Trên đúng 4 mẫu tiêu biểu (`Idx 48, 105, 154, 179`), `S4a` đều bị rò rỉ 1 nhãn FP ranh giới (`hobbies 0.52`, `business 0.66`, `celebrity 0.56`, `science 0.55`), còn **`S4` gọt sạch cả 4 lỗi FP này thành Exact Match 100%**.
4. **Tính trọn vẹn của khung nghiên cứu:** `S4` khép kín cả 4 khoảng trống `G1–G4` bằng cơ sở toán học Bayes tường minh (`Menon et al. 2021`), đồng thời giữ xác suất hiệu chuẩn thực (`ECE = 0.0116`) sẵn sàng cho triển khai Selective Prediction. *(Chỉ cân nhắc `S4a` nếu hệ thống thực tế là bộ lọc sơ tuyển ưu tiên Recall tuyệt đối, chấp nhận `704 FP` để giảm rỗng xuống `14` tweet.)*

---

## 4. Kết quả Thực nghiệm Toàn diện & Định vị Benchmark (`test_2021`)

### 4.1. Tiến hóa toàn chuỗi Data-First trên cả 3 tập (`val_2020`, `test_2020`, `test_2021`)

| Mốc | Experiment | Best Ep | `val_2020` Mi / **Ma** / EM (`Err`) | `test_2020` Mi / **Ma** | `test_2021` Mi / **Ma** / EM / JI | `test_2021` mAP (Mi/Ma) | `ECE` | `Err` (`FP/FN`) | Rỗng `[]` | H / M / T F1 | Drift Ma / Mi (`20→21`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S0`** | `b_s0_stock_bce` | `5/9` | `.7085` / **`.5597`** / `46.1%` (`507`) | `.7238` / `.5536` | `.6950` / **`.4672`** / `47.59%` / `.6470` | `.778 / .585` | `.0056` | `1,391` (`372/1,019`) | `126` | `.721/.418/.335` | `−8.64 / −2.88` |
| **`S1`** | `bf_s0c_errfix_stock` | `6/10` | `.7206` / **`.5938`** / `46.9%` (`501`) | `.7323` / `.5981` | `.7093` / **`.5350`** / `47.83%` / `.6664` | `.771 / .581` | `.0093` | `1,403` (`511/892`) | `53` | `.732/.514/.415` | `−6.31 / −2.30` |
| **`S2`** | `bf_s1_errfix_head` | `10/10` | `.7376` / **`.6401`** / `47.5%` (`493`) | `.7632` / `.6600` | `.7132` / **`.5567`** / `46.58%` / `.6699` | `.781 / .580` | `.0284` | `1,443` (`633/810`) | `20` | `.742/.536/.446` | `−10.33 / −5.00` |
| **`S3`** | `bf_s2_errfix_hyb_wbce` | `5/10` | `.7289` / **`.6251`** / `45.7%` (`514`) | `.7477` / `.6487` | `.7175` / **`.5698`** / `46.69%` / `.6756` | `.798 / .608` | `.0218` | `1,431` (`644/787`) | `20` | `.747/.537/.476` | `−7.89 / −3.02` |
| *`S4a`* | *`bf_2_errfix_cleaner` (Raw)* | *`3/10`* | *`.7376` / `.6520` / `48.0%` (`508`)* | *`.7452` / `.6509`* | *`.7274` / `.6166` / `47.83%` / `.6855`* | *`.811 / .624`* | *`.0208`* | *`1,417` (`704/713`)* | *`14`* | *`.755/.575/.559`* | *`−3.43 / −1.78`* |
| **`S4`** | **`bf_2_errfix_cleaner` (`deb_05`)** | **`3/10`** | **`.7399` / `.6404` / `49.4%` (`476`)** | **`.7463` / `.6482`** | **`.7346` / `.6098` / `50.09%` / `.6914`** | **`.812 / .624`** | **`.0116`** | **`1,300` (`495/805`)** | **`47`** | **`.749/.566/.555`** | **`−3.84 / −1.17`** |

### 4.2. Định vị Benchmark Toàn Ngành trên `test_2021` (giao thức `train_2020`)

| Mô hình | Nguồn đối chiếu | Tham số · Pre-train | Micro-F1 | **Macro-F1** | Exact Match | Jaccard | mAP (Mi / Ma) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S4` Pure BERT (Đề xuất)** | **Thực nghiệm (`test_2021 @ deb_05`)** | **`110M · 0 tweet`** | `0.7346` | **`0.6098 (#1)`** | `50.09%` | `0.6914` | **`0.8125 / 0.6239 (#1)`** |
| `TimeLM-21` (SOTA gốc) | COLING 2022 Table 4 (Antypas et al.) | `125M · 124M tweet` | — | `0.5880 (#2)` | `47.10%` | `0.6760` | — |
| `TimeLM-19` | COLING 2022 Table 4 | `125M · 90M tweet` | — | `0.5720 (#3)` | `47.70%` | `0.6750` | — |
| `Twitter-RoBERTa-19-90M` | CardiffNLP HF (Đo trực tiếp) | `125M · 90M tweet` | **`0.7367`** | `0.5656 (#4)` | **`51.34%`** | **`0.6996`** | `0.8074 / 0.6110` |
| `RoBERTa-large` | COLING 2022 Table 4 *(HF card: `0.580`)* | `355M · 0 tweet` | — | `0.5630 (#5)` | `47.90%` | `0.6770` | — |
| `BERT-base` (Paper) | COLING 2022 Table 4 | `110M · 0 tweet` | — | `0.5010 (#6)` | `45.50%` | `0.6390` | — |
| `S0` Baseline (`bert-base`) | Thực nghiệm (`test_2021 @ 0.50`) | `110M · 0 tweet` | `0.6950` | `0.4672 (#7)` | `47.59%` | `0.6470` | `0.7775 / 0.5853` |

> **Minh bạch nguồn số liệu:** Trên HuggingFace model card của CardiffNLP (phần bối cảnh ban đầu), `RoBERTa-large` được ghi `0.580 Macro-F1`, còn trong bài báo gốc COLING 2022 Table 4 là `0.5630` (với `TimeLM-21` dẫn đầu `0.5880`). Champion **`S4` (`0.6098`) vượt rõ rệt cả hai nguồn công bố**. Ở chiều ngược lại, chúng tôi ghi nhận công bằng rằng `Twitter-RoBERTa-19-90M` (đo trực tiếp trên cùng `test_2021`) vẫn nhỉnh nhẹ ở `Micro-F1 (+0.21 pt)` và `Exact Match (+1.25%)` nhờ vốn từ lóng tiền huấn luyện trên `90M` tweets.

### 4.3. Kiểm toán chi tiết toàn bộ 19 chủ đề trên `test_2021` (`S0` vs `S4a` vs `S4`)

| Chủ đề | Tầng | `S0` F1 | `S4a` F1 (`FP/FN`) | **`S4` F1 (`FP/FN`)** | `Δ(S4 − S4a)` | **`Δ(S4 − S0)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sports` | Head | `0.9461` | `0.9586` (`22/26`) | **`0.9584`** (`19/29`) | `−0.02 pt` | `+1.23 pt` |
| `music` | Head | `0.8752` | `0.8827` (`39/49`) | **`0.8841`** (`34/52`) | `+0.14 pt` | `+0.89 pt` |
| `news` | Head | `0.7073` | `0.7150` (`63/110`) | **`0.7215`** (`54/112`) | `+0.65 pt` | `+1.42 pt` |
| `film_tv` | Head | `0.6728` | `0.7227` (`82/83`) | **`0.7140`** (`73/92`) | `−0.87 pt` | `+4.12 pt` |
| `celebrity` | Head | `0.4019` | `0.4954` (`165/110`) | **`0.4657`** (`124/133`) | `−2.97 pt` | `+6.38 pt` |
| `business` | Mid | `0.3960` | `0.6748` (`30/23`) | **`0.7162`** (`17/25`) | **`+4.14 pt`** | **`+32.02 pt`** |
| `gaming` | Mid | `0.6452` | `0.6377` (`17/33`) | **`0.6667`** (`11/33`) | **`+2.90 pt`** | `+2.15 pt` |
| `fitness` | Mid | `0.5684` | `0.6261` (`23/20`) | **`0.6214`** (`15/24`) | `−0.47 pt` | `+5.30 pt` |
| `diaries` | Mid | `0.5405` | `0.5886` (`86/51`) | **`0.5953`** (`61/60`) | `+0.67 pt` | `+5.48 pt` |
| `relations` | Mid | `0.2535` | `0.6406` (`26/20`) | **`0.5849`** (`14/30`) | `−5.57 pt` | **`+33.14 pt`** |
| `science` | Mid | `0.4138` | `0.5526` (`22/46`) | **`0.5429`** (`14/50`) | `−0.97 pt` | `+12.91 pt` |
| `hobbies` | Mid | `0.1111` | `0.3043` (`36/60`) | **`0.2321`** (`18/68`) | `−7.22 pt` | `+12.10 pt` |
| `food` | Tail | `0.7586` | `0.6154` (`12/3`) | **`0.7500`** (`5/3`) | **`+13.46 pt`** | `−0.86 pt` |
| `fashion` | Tail | `0.3810` | `0.6667` (`8/12`) | **`0.7143`** (`4/12`) | **`+4.76 pt`** | **`+33.33 pt`** |
| `family` | Tail | `0.6316` | `0.6027` (`19/10`) | **`0.6667`** (`10/11`) | **`+6.40 pt`** | `+3.51 pt` |
| `youth` | Tail | `0.1667` | `0.6667` (`1/5`) | **`0.5882`** (`1/6`) | `−7.85 pt` | **`+42.15 pt`** |
| `learning` | Tail | `0.0625` | `0.5085` (`15/14`) | **`0.4091`** (`6/20`) | `−9.94 pt` | **`+34.66 pt`** |
| `travel` | Tail | `0.2353` | `0.4800` (`4/9`) | **`0.3810`** (`2/11`) | `−9.90 pt` | `+14.57 pt` |
| `arts` | Tail | `0.1091` | `0.3762` (`34/29`) | **`0.3733`** (`13/34`) | `−0.29 pt` | **`+26.42 pt`** |

### 4.4. Kỷ luật thực nghiệm: Các nhánh đối chứng & bị loại bỏ

| Nhánh đối chứng / Loại bỏ | Best Ep | `val_2020` Mi / Ma | `test_2021` Mi / Ma / EM (`Err`) | Lý do loại bỏ (so với `S4 = 0.6098 Ma`) |
| :--- | :---: | :---: | :---: | :--- |
| `F1_cleanv1` (`bf_1_10ep_valf1`) | `3` | `.7354 / .6322` | `.7284 / .5855 / 49.37%` (`1,329`) | Đối chứng Cleaner v1 vs ErrorFixCleaner: kém `−2.43 pt Ma`. |
| `B6_last4` (`bc_s6_last4_ema`) | `3` | `.7408 / .6458` | `.7220 / .5802 / 48.36%` (`1,374`) | Tầng giữa nhạy từ khóa bề mặt, tăng FP (`McNemar p = 0.0335`). |
| `F3_zlpr` (`bf_3_zlpr`) | `9` | `.7292 / .6241` | `.7208 / .5782 / 47.65%` (`1,385`) | Kém `−3.16 pt Ma` (`p = 0.0001`), `ECE` xấu `0.0275`. |
| `F5_fgm` (`bf_5_wbce_fgm`) | `4` | `.7337 / .6263` | `.7282 / .5797 / 49.55%` (`1,315`) | Nhiễu đối kháng làm mòn tín hiệu lớp hiếm (`−3.01 pt Ma`). |
| `F7_cased` (`bf_7_cased_wbce_fgm`) | `4` | `.7300 / .6503` | `.7154 / .5714 / 48.36%` (`1,366`) | `bert-base-cased` giảm `−3.84 pt Ma` do viết hoa thất thường trên Twitter. |
| `TAPT20` (`bc_s7_tapt20`) | `3` | `.7382 / .6400` | `.7290 / .5815 / 48.60%` (`1,335`) | MLM trên `4.5K` tweet quá nhỏ gây quên nhẹ kiến thức tổng quát. |
| `B15_1` (`b15_1_errfix_15ep`) | `3` | `.7371 / .6320` | `.7339 / .6020 / 50.21%` (`1,291`) | Chạy 15ep/pat=5 dừng sớm ở Ep 8, vẫn chọn Best Ep 3 (`−0.78 pt Ma`). |
| `B15_6_bce` (`Pure BCE 15ep`) | `6` | `.7405 / .6340` | `.7252 / .5715 / 48.18%` (`1,349`) | Thiếu `Soft W-BCE` khiến lớp Tail suy giảm mạnh (`−3.83 pt Ma`). |

---

## 5. Phân tích Lỗi Khoa học 6 Bước (`validation_2020` Zero Leakage → `test_2021`)

Tuân thủ nghiêm ngặt kỷ luật tách bạch 4 tầng nhận thức: **`Observed Error` (Biểu hiện lỗi) → `Error Pattern` (Mẫu hình lỗi) → `Root Cause Hypothesis` (Giả thuyết nguyên nhân) → `Verified Cause` (Nguyên nhân được kiểm chứng)**. Toàn bộ phân tích chi tiết kèm 11 biểu đồ đơn tiêu điểm 300 DPI lưu tại [`docs/error_analysis_report.md`](error_analysis_report.md).

### 5.1. Bước 1 — Prediction Diagnostics & 6 Trạng thái Dự đoán Cấp Tweet

* **Hiệu chuẩn & Selective Prediction (`val_2020`):** `S4` giảm `ECE` từ `0.0175 → 0.0098` (`−44.0%`). Khi chỉ chuyển `20%` tweet có biên quyết định `min |p − 0.50|` thấp nhất sang kiểm duyệt người/LLM, `80%` luồng tự động đạt **`Micro-F1 = 0.7690` (`+2.91 pt`)**, **`Exact Match = 55.02%` (`+5.63%`)**, cắt **`31.7%`** tổng lỗi (`476 → 325`).
* **Phân rã 6 trạng thái dự đoán loại trừ lẫn nhau cấp tweet (Thiếu nhãn · Thừa nhãn · Trống nhãn `[]`):**

| Tập & Mốc | Đúng hoàn toàn (`Exact`) | Thiếu nhãn (`Pure FN`) | Thừa nhãn (`Pure FP`) | Vừa thiếu vừa thừa | **Trống nhãn `[]`** | Lệch hoàn toàn (`TP=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val_2020` · `S0`** | `264` (`46.1%`) | `170` (`29.7%`) | `45` (`7.8%`) | `25` (`4.4%`) | **`27` (`4.7%`)** | `42` (`7.3%`) |
| **`val_2020` · `S4a` (Raw)** | `275` (`48.0%`) | `114` (`19.9%`) | **`91` (`15.9%`)** | `51` (`8.9%`) | `4` (`0.7%`) | `38` (`6.6%`) |
| **`val_2020` · `S4` (Champion)** | **`283` (`49.4%`)** | `145` (`25.3%`) | **`62` (`10.8%`)** | `34` (`5.9%`) | **`9` (`1.6%`, `−66.7%`)** | `40` (`7.0%`) |
| **`test_2021` · `S0`** | `799` (`47.6%`) | `430` (`25.6%`) | `115` (`6.8%`) | `62` (`3.7%`) | **`126` (`7.5%`)** | `147` (`8.8%`) |
| **`test_2021` · `S1` (+ErrorFix)** | `803` (`47.8%`) | `381` (`22.7%`) | `204` (`12.2%`) | `86` (`5.1%`) | **`53` (`3.2%`, `−57.9%`)** | `152` (`9.1%`) |
| **`test_2021` · `S4a` (Raw)** | `803` (`47.8%`) | `318` (`18.9%`) | **`284` (`16.9%`)** | `133` (`7.9%`) | `14` (`0.8%`) | `127` (`7.6%`) |
| **`test_2021` · `S4` (Champion)** | **`841` (`50.1%`, `+42`)** | **`379` (`22.6%`, `−51`)** | **`192` (`11.4%`, `−92` vs Raw)** | `92` (`5.5%`) | **`47` (`2.8%`, `−62.7%`)** | `128` (`7.6%`) |

### 5.2. Bước 2 — Error Taxonomy (`E1–E6`) & Đồng thuận 6 Mô hình trên `validation_2020`

* **6-Model Consensus (`476` lỗi của `S4` trên `val_2020`):**
  * **Stratum A (`6/6` đồng thuận cực đoan, `std6 = 0.0215`):** **`210` lỗi (`44.1%`**, `41 FP / 169 FN`) — kiểm toán nguyên văn (`ValIdx 447, 494, 24, 298, 112, 114, 523, 369`) chứng minh đây chủ yếu là **nhiễu gán nhãn crowdsourced & thiếu nhãn phụ trong ground truth** (trần Bayes, cảnh báo tuyệt đối không overfit 19 ngưỡng).
  * **Stratum B (`6/6` đồng thuận vừa, `std6 = 0.0678`):** `159` lỗi (`33.4%`, `57 FP / 102 FN`) — lệch cấu trúc (nén `c ≥ 2`, thiếu thực thể `{@Entity@}`, đè nhãn phụ).
  * **Stratum C (`3–5/6` ranh giới):** `80` lỗi (`16.8%`, `43 FP / 37 FN`) — biên kiến trúc & hiệu chuẩn.
  * **Stratum D (`1–2/6` biến thiên):** `27` lỗi (`5.7%`, `18 FP / 9 FN`, `66.7%` là FP) — dao động tối ưu/seed.
* **Dịch chuyển 6 họ lỗi loại trừ lẫn nhau (`S0: 507 → S4: 476` trên `val_2020`):** `E1` Sập Tail/Rỗng giảm **`72 → 34` (`−52.8%`)**, `E2` Đè nhãn phụ giảm **`128 → 104` (`−18.8%`)**, `E3` Halo đồng xuất hiện `41 → 59` (chủ yếu Tam giác Giải trí chiếm `39.8%` FP trên `test_2021`: `music→celebrity 72`, `film_tv→celebrity 49`, `music→film_tv 42`), `E4` Shortcut từ khóa giữ nguyên `36 → 36`, `E5` Nhiễu bề mặt/URL `30 → 33`, `E6` Trần nhiễu đồng thuận `6/6` `200 → 210` (`44.1%`).

### 5.3. Bước 3 — Slice-Based Analysis trên Chuỗi Data-First (`validation_2020`)

| Lát cắt (`validation_2020`) | `n` | `S0` Mi | **`S1` (+Clean)** | `S2` (+Head) | `S3` (+Hyb/WBCE) | `S4a` (Raw) | **`S4` (Champion)** | `Δ(S1−S0)` | **`Δ(S4−S0)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Card · `c = 1`** | `269` | `.847` | `.839` | `.813` | `.801` | `.789` | `.829` | `−0.8` | `−1.8 pt` |
| **Card · `c = 2`** *(tăng mạnh nhất)* | `209` | `.648` | **`.678`** | `.727` | `.713` | `.736` | **`.725`** | **`+2.9`** | **`+7.7 pt`** |
| **Card · `c ≥ 3`** ⚠️ *(lát cắt yếu)* | `95` | `.627` | `.642` | `.663` | `.664` | `.677` | `.654` | `+1.4` | `+2.7 pt` |
| **Entity · Không có `{@Entity@}`** ⚠️ | `190` | `.646` | `.659` | `.703` | `.659` | `.668` | **`.682`** | `+1.3` | **`+3.5 pt`** |
| **Entity · Nhiều `{@Entity@}` (`≥ 2`)** | `81` | `.760` | `.767` | `.784` | `.779` | `.790` | **`.797`** | `+0.7` | **`+3.7 pt`** |
| **Surface · `{{URL}}`** | `284` | `.714` | `.728` | `.745` | `.740` | `.753` | `.749` | `+1.4` | `+3.5 pt` |
| **Surface · `URL + Ngắn ≤12w`** ⚠️ | `23` | `.667` | **`.694`** | `.730` | `.700` | `.691` | `.658` | **`+2.8`** | `−0.9 pt` |
| **Surface · `{{USERNAME}}`** ⚠️ | `247` | `.649` | **`.667`** | `.694` | `.663` | `.672` | `.679` | **`+1.8`** | `+3.0 pt` |
| **Noise · Emoji / Non-ASCII** | `207` | `.695` | `.696` | `.728` | `.714` | `.725` | **`.735`** | `+0.1` | **`+4.0 pt`** |
| **Novelty · High OOV (`> 30%`)** | `75` | `.696` | `.697` | `.688` | `.690` | `.718` | **`.735`** | `+0.1` | **`+4.0 pt`** |
| **Ling · Phủ định (`not/never/n't`)** ⚠️ | `72` | `.710` | `.720` | `.706` | `.721` | `.723` | `.717` | `+1.0` | `+0.7 pt` |
| **Ling · Biểu cảm / ALLCAPS / `!!!`** | `336` | `.661` | **`.678`** | `.701` | `.681` | `.686` | **`.693`** | **`+1.6`** | **`+3.2 pt`** |

### 5.4. Bước 4 — Linguistic & Behavioral Testing (`validation_2020`)
* **Bẫy từ đa nghĩa (Risk Ratio `RR` của FPR trên mẫu âm tính dưới `S4`):** `"game" → gaming` (**`RR = 31.7×`**, `12.0%` vs `0.4%`), `"covid/mask" → fitness` (**`RR = 30.0×`**, `28.6%` vs `1.0%`), `"school/article" → learning` (**`RR = 15.4×`**, `8.7%` vs `0.6%`), `"video/youtube" → film_tv` (**`RR = 10.3×`**, `30.3%` vs `3.0%`), `{@Entity@} → celebrity` (**`RR = 1.39×`**).
* **Câu phủ định (`n = 72`):** Thấp hơn nhóm đối chứng `−2.63 pt Micro-F1` (`0.7168` vs `0.7431`) và `−8.83% EM` (`41.7%` vs `50.5%`), với mất cân đối `FN:FP = 51:13 (3.9×)` do phủ định hay đi kèm bình luận cá nhân không thực thể.

### 5.5. Bước 5 — Kiểm định Thống kê Từng Bước trên Chuỗi Data-First (`test_2021`)

| Bước chuyển | Gap nhắm tới | `val_2020` Net (`McNemar p`) | `test_2021` Net (`χ²`, `McNemar p`) | `test_2021` Bootstrap `ΔMacro-F1` (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| **`S0 → S1`** (`+TweetErrorFixCleaner`) | **`G2`** | `+6` (`0.700`) | `−12` (`0.20`, `0.653`) | **`+0.0673` `[+0.0409, +0.0941]`** ✅ |
| **`S1 → S2`** (`+Direct Head + DiffLR 25×`) | **`G1`** | `+8` (`0.631`) | `−40` (`2.38`, `0.123`) | `+0.0226` `[−0.0078, +0.0563]` |
| **`S2 → S3`** (`+LLRD + Hyb + MSD + Soft W-BCE`) | **`G1, G3`** | `−21` (`0.152`) | `+12` (`0.23`, `0.633`) | `+0.0127` `[−0.0082, +0.0356]` |
| **`S3 → S4a`** (`+Warmup EMA 0.995` Raw) | **Đáy phẳng / Drift** | `+6` (`0.698`) | `+14` (`0.35`, `0.555`) | **`+0.0471` `[+0.0234, +0.0708]`** ✅ |
| **`S4a → S4`** (`+ValNLL Prior De-Bias β*=0.657`) | **`G4` Hiệu chuẩn** | **`+32` (`0.0026`)** ✅ | **`+117` (`44.70`, `< 0.00001`)** ✅ | `−0.0075` `[−0.0272, +0.0112]` *(hòa)* |
| **`S3 → S4`** *(Gộp EMA + Prior De-Bias)* | **Drift + `G4`** | **`+38` (`0.0025`)** ✅ | **`+131` (`39.58`, `< 0.00001`)** ✅ | **`+0.0396` `[+0.0163, +0.0623]`** ✅ |
| **Đầu–Cuối `S0 → S4` (Champion)** | **`G1 + G2 + G3 + G4`** | **`+31` (`0.0474`)** ✅ | **`+91` (`11.17`, `0.00083`)** ✅ | **`+0.1422` `[+0.1094, +0.1739]`** ✅ |

### 5.6. Bước 6 — Bằng chứng Định tính trên 9 Tweet Thật (`test_2021`: `S0 → S1 → S3 → S4a → S4`)

| `Idx` | Nhãn thật (`GT`) | `S0` (Thô) | `S1` (+Clean) | `S3` (+Hyb/WBCE) | `S4a` (+EMA Raw) | **`S4` (+De-Bias Champion)** | Cơ chế minh họa |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **46** | `business, news` | `[]` *(rỗng)* | `news(0.80)` | `business(0.79), news(0.96)` | `business(0.91), news(0.93)` | **`business(0.84), news(0.92)`** ✅ | `S1` phá rỗng, `S3` bắt đủ `$TSLA` |
| **51** | `fashion, sports` | `fashion(0.57)` | **`fashion(0.57), sports(0.86)`** | `fashion(0.85), sports(0.92)` | `fashion(0.96), sports(0.91)` | **`fashion(0.92), sports(0.89)`** ✅ | **`S1` tách `#JanSport` sửa ngay từ Bước 1!** |
| **212** | `sports` | `celeb, news, sports` | **`sports(0.99)`** | `news(0.64), sports(1.00)` | `sports(1.00)` | **`sports(1.00)`** ✅ | `S1` làm sạch `{@Teofimo Lopez@}` |
| **48** | `diaries, travel` | `diaries(0.51)` | `diaries(0.76)` | `diaries(0.91), travel(0.91)` | `diaries, hobbies(0.52), travel` ❌ | **`diaries(0.65), travel(0.92)`** ✅ | **`S4` cắt FP `hobbies(0.52)` của `S4a`!** |
| **105** | `science` | `science(0.62)` | `science(0.79)` | `business(0.53), science(1.00)` | `business(0.66), science(0.99)` ❌ | **`science(0.97)`** ✅ | **`S4` cắt FP `business(0.66)` của `S4a`!** |
| **154** | `film_tv, music` | `film_tv, music(0.55)` | `film_tv, music(0.97)` | `film_tv, music(1.00)` | `celeb(0.56), film_tv, music` ❌ | **`film_tv(0.91), music(0.98)`** ✅ | **`S4` cắt FP `celeb(0.56)` của `S4a`!** |
| **179** | `business, news` | `news(0.97)` | `business, news, sci(0.50)` | `business(0.95), news(1.00)` | `business, news, sci(0.55)` ❌ | **`business(0.77), news(0.98)`** ✅ | **`S4` cắt FP `science(0.55)` của `S4a`!** |
| **8** | `news, hobbies` | `gaming(0.81)` | `gaming(0.87)` | `gaming(1.00)` | `diaries(0.52), gaming(0.97)` | `gaming(0.94)` *(giới hạn URL)* | Tweet chỉ còn `"Level 7 badge"`, thiếu nội dung link |
| **13** | `business, learning` | `[]` | `[]` | `business(0.67)` | `business(0.90)` | `business(0.82)` *(sót nhãn phụ)* | Sót nhãn phụ `learning (0.21)` trên `"10 Side Hustle Skills"` |

---

## 6. Giới hạn Khách quan, Lộ trình Mở rộng & Dọn dẹp Kho Dự án

### 6.1. Ba giới hạn khách quan
1. **Thực nghiệm đơn seed (`seed = 42`):** Chuỗi chính cố định 1 seed để kiểm soát tuyệt đối biến thiên; giai đoạn tiếp theo nên lặp `F2` trên `3–5` seeds (trên Kaggle GPU) để đo độ lệch chuẩn và ghép **Homogeneous Multi-Seed Ensemble**.
2. **SOTA miền Twitter trên Micro-F1 / Exact Match:** `CardiffNLP HF (90M tweets)` vẫn nhỉnh `+0.21 pt Micro-F1` và `+1.25% EM` nhờ tiếp xúc sẵn từ lóng Twitter; có thể ghép trực tiếp công thức `S1–S4` lên backbone `TimeLM` nếu không bị giới hạn Pure BERT.
3. **Trần dữ liệu & ngữ cảnh ngoài văn bản:** `44.1%` lỗi `val_2020` là đồng thuận cực đoan `6/6` (nhiễu gán nhãn đám đông) và nhóm tweet `URL + Ngắn (≤12w)` thiếu ngữ cảnh sau liên kết.

### 6.2. Lộ trình cải thiện xếp hạng theo ROI
1. **Triển khai ngay (0 train lại):** **Selective Prediction** theo `min |p − 0.50|` (`80%` độ phủ tự động → `0.7690 Mi / 55.02% EM`, cắt `31.7%` lỗi trên `val_2020`).
2. **Ngắn hạn (Kaggle GPU):** **Homogeneous Multi-Seed Ensemble** (3–5 seeds cùng cấu hình `S4`, triệt tiêu Stratum D vốn `66.7%` là FP mà không pha loãng lớp Tail).
3. **Trung–Dài hạn:** **Label-Graph / Asymmetric Pairwise Loss** xử lý riêng Tam giác Giải trí (`39.8%` FP) và đè nhãn phụ `sports + celeb/film_tv`; **URL Title Enrichment** cho lát cắt `URL + Ngắn`; **Confident Learning** rà lọc nhãn nhiễu `Stratum A` trên `train_2020`.

### 6.3. Phụ lục Dọn dẹp File Thừa (lưu cục bộ ngoài git trong `temp/`)
* Các bản báo cáo trung gian cũ (`bert_report.md`, `bert_slide_content_plan.md`, `roberta_report.md`, `technical_report.md`, `validation_error_analysis.md`) và các bản slide nháp trung gian đã được lưu trữ cục bộ trong thư mục `temp/` (bỏ qua bởi `.gitignore`). Kho git chính chỉ giữ lại 2 báo cáo chuẩn: [`results/bert_datafirst_master_report.md`](bert_datafirst_master_report.md) và [`results/error_analysis_report.md`](error_analysis_report.md).
* *Ghi chú mã Gap:* Trong `README.md` và `results/README.md`, 4 khoảng trống được đánh số theo đúng trình tự xử lý Data-First (`G1`: nhiễu bề mặt/tokenization ở `S1`, `G2`: đầu phân loại & DiffLR ở `S2`, `G3`: mất cân bằng/đa nhãn ở `S3`, `G4`: drift & hiệu chuẩn ở `S4`). Một số bảng lịch sử trong báo cáo này giữ nguyên mã gốc `G2` (bề mặt) / `G1` (đầu phân loại) từ đợt phân tích đầu tiên; nội dung kỹ thuật và số liệu hoàn toàn đồng nhất.
* *Ghi chú chế độ `S3`:* Dòng `S3` (`0.5698 Macro-F1 / 0.7175 Micro-F1`) áp dụng hậu chuẩn prior `β* = 0.3235` khớp trên `val_2020`; bản thô chưa hậu chuẩn `S3a (raw, β = 0)` đạt `0.5683 / 0.7142` (cả hai đều có mặt trong [`results/ladder_s0_s4_summary.csv`](ladder_s0_s4_summary.csv)).
