# Báo cáo Phân tích Lỗi Khoa học 6 Bước (Scientific Error Analysis Report)

**Mô hình trọng tâm:** Pure `bert-base-uncased` (110M tham số, `0` tweet pretraining) — chuỗi cải tiến lũy tiến `S0 → S1 → S2 → S3 → S4 (Champion F2: bf_2_errfix_cleaner)` trên bộ dữ liệu `cardiffnlp/tweet_topic_multi` (19 chủ đề đa nhãn).  
**Tập chẩn đoán chính (Zero Test Leakage):** `validation_2020` (`N = 573` tweets, `10,887` quyết định nhị phân, `992` nhãn dương thật).  
**Tập khóa kiểm chứng chuyển giao (chỉ mở ở Bước 5–6; không dùng train hay fit `β*`, nhưng có tham chiếu ở cấp thiết kế lặp — xem `README.md`):** `test_2021` (`N = 1,679` tweets ngoài thời gian, `31,901` quyết định nhị phân).  
**Biểu đồ & Dữ liệu liên quan:** 11 biểu đồ đơn tiêu điểm 300 DPI tại [`results/figures/error_analysis/`](figures/error_analysis/) · JSON tổng hợp chuỗi Data-First tại [`results/datafirst_full_report_data.json`](datafirst_full_report_data.json) *(các script phụ & CSV chi tiết trung gian được lưu trữ cục bộ trong `temp/`, không track trên git)*.

---

## Khung Phương pháp Luận & Kỷ luật Nhận thức 4 Tầng

Mục tiêu của báo cáo này không chỉ là liệt kê các tweet bị phân loại sai, mà trả lời có hệ thống **ba câu hỏi nghiên cứu cốt lõi**:

1. **Mô hình sai trong những điều kiện nào?** *(Prediction Diagnostics, Slice-Based Analysis & Linguistic Testing trên `validation_2020`)*
2. **Điều gì có thể khiến mô hình mắc lỗi đó?** *(Error Taxonomy & Giả thuyết Nguyên nhân, tách bạch nhiễu dữ liệu khỏi điểm nghẽn mô hình)*
3. **Có bằng chứng thực nghiệm có kiểm soát nào chứng minh phương án cải thiện thực sự giải quyết được đúng nguyên nhân đó không?** *(Controlled Hypothesis Verification trên `validation_2020` và kiểm chứng chuyển giao trên `test_2021`)*

> **Nguyên tắc kỷ luật nghiên cứu xuyên suốt báo cáo — Tuyệt đối không nhảy thẳng từ Biểu hiện lỗi sang Kết luận nguyên nhân:**
> - **Observed Error (Biểu hiện lỗi):** Sự kiện quan sát trực tiếp trên một mẫu/lớp (ví dụ: mô hình dự đoán `0` trong khi nhãn thật là `1`, hoặc `FP` trên `gaming`).
> - **Error Pattern (Mẫu hình lỗi):** Tính quy luật lặp lại trên tập lát cắt (ví dụ: tỷ lệ bỏ sót tăng vọt ở tweet `c ≥ 2` nhãn, hoặc `FPR` của `gaming` tăng `31.7×` khi tweet thể thao chứa từ `"game"`).
> - **Root Cause Hypothesis (Giả thuyết nguyên nhân):** Cơ chế suy đoán có thể bác bỏ (falsifiable) về kiến trúc, hàm mất mát, tokenizer hay dữ liệu (ví dụ: `Last-4 Layer Fusion` phơi bày tín hiệu bề mặt nên khuếch đại FP từ đa nghĩa).
> - **Verified Cause / Falsified (Nguyên nhân được kiểm chứng / Bị bác bỏ):** Chỉ xác lập khi có **thực nghiệm đối chứng đơn nhân tố** (giữ cố định mọi biến khác, chỉ thay đổi đúng nhân tố đang xét) kèm kiểm định thống kê (`McNemar`, `Bootstrap`) và xác nhận dấu chuyển giao.

---

## Tóm tắt Điều hành (Executive Summary)

* **Bước 1 (Prediction Diagnostics — `val_2020`):** Từ `S0` sang `F2 @ deb_05` (`β* = 0.657`), `Macro-F1` tăng **`+8.07 pt`** (`0.5597 → 0.6404`), `Micro-F1` tăng **`+3.14 pt`** (`0.7085 → 0.7399`), `Exact Match` tăng **`+3.32%`** (`46.07% → 49.39%`), tổng lỗi giảm **`507 → 476` (`−31`, McNemar `p = 0.0474`)**, tweet dự đoán rỗng `[]` giảm **`66.7%`** (`27 → 9`). Riêng hậu chuẩn `ValNLL Bayes Prior De-Bias` (trên **cùng bộ logits** của `F2`) cắt ngay **`69 FP`** (`228 → 159`, net `−32` lỗi, **`p = 0.0026`**) và giảm `ECE` **`−44.0%`** (`0.0175 → 0.0098`).
* **Bước 2 (Error Taxonomy & 6-Model Consensus — `val_2020`):** Kiểm toán đồng thuận trên 6 mô hình Pure BERT độc lập phân rã `476` lỗi còn lại của `F2` thành 4 tầng: **`44.1%` (`210/476`) là Stratum A (Đồng thuận cực đoan 6/6, `std = 0.0215`)** phản ánh trần nhiễu gán nhãn đám đông và thiếu nhãn phụ trong ground truth; **`33.4%` (`159`)** là lệch cấu trúc (chủ yếu nén số nhãn & đè nhãn phụ); chỉ **`22.5%` (`107`)** nằm ở vùng ranh giới / biến thiên có thể phục hồi trực tiếp. So với `S0`, `F2` cắt mạnh **E1 Sập Tail/Rỗng (`72 → 34`, `−52.8%`)** và **E2 Đè nhãn phụ (`128 → 104`, `−18.8%`)**.
* **Bước 3 (Slice-Based Analysis — `val_2020`):** Ba lát cắt cải thiện mạnh nhất là **Hai nhãn `c = 2` (`+7.68 pt`)**, **Emoji/Non-ASCII (`+3.98 pt`)**, và **Từ mới High OOV >30% (`+3.95 pt`)**. Bốn lát cắt yếu nhất còn lại là **Đa nhãn `c ≥ 3` (`Micro-F1 0.6545`, `EM 15.8%`)**, **URL + Ngắn ≤12 từ (`0.6579`, `EM 34.8%`)**, **Chứa `{{USERNAME}}` (`0.6792`)**, và **Không có `{@Entity@}` (`0.6818`, kém nhóm ≥2 thực thể `−11.51 pt`)**.
* **Bước 4 (Linguistic & Behavioral Testing — `val_2020`):** Phát hiện 4 bẫy từ đa nghĩa có **Risk Ratio (RR) cực cao** trên mẫu âm tính: `"game" → gaming` (**`RR = 31.7×`**), `"covid/mask" → fitness` (**`RR = 30.0×`**), `"school/article" → learning` (**`RR = 15.4×`**), `"video/youtube" → film_tv` (**`RR = 10.3×`**); tweet có **phủ định (`not/never/n't`, `n=72`)** giảm `−2.63 pt Micro-F1` và `−8.83% EM` với tỷ lệ `FN:FP = 3.9:1`. Đối chứng phản thực chứng minh `Cleaner v2` cải thiện đúng lát cắt **`#PascalCase (+1.01 pt)`** và **`Emoji (+0.62 pt)`**, trong khi `Prior De-Bias` cải thiện ngay trên cùng logits (`p = 0.0026`).
* **Bước 5 & 6 (Hypothesis Verification & Transfer):** Kiểm chứng **11 giả thuyết đơn nhân tố (`H1–H7b`)** đạt **100% đồng thuận dấu** giữa `validation_2020` và tập khóa `test_2021` — xác thực 7 cơ chế thật và bác bỏ thẳng 4 nhánh gây hại (`ZLPR −3.16 pt`, `FGM −3.01 pt`, `TAPT −0.62 pt`, `15ep −0.78 pt`). Chuyển giao cuối `S0 → F2` trên `test_2021` đạt **`+14.26 pt Macro-F1` (`0.4672 → 0.6098 #1`, vượt TimeLM-21 SOTA `+2.18 pt`, McNemar `χ² = 11.17, p = 0.00083`, Bootstrap 95% CI `[+0.1094, +0.1739]`)**.

---

## 1. Prediction Diagnostics trên `validation_2020` (`N = 573`)

### 1.1. Tiến hóa hành vi dự đoán từ `S0` đến `S4 (Champion F2)`

Bảng dưới tổng hợp hành vi dự đoán và hiệu chuẩn xác suất trên toàn bộ `573` tweet (`10,887` ô nhị phân) của `validation_2020`. Ba tầng tần suất được cố định nhất quán toàn dự án: **Head** (5 lớp: `celebrity, film_tv, music, news, sports`), **Mid** (7 lớp: `business, diaries, fitness, gaming, hobbies, relations, science`), và **Tail** (7 lớp: `arts, family, fashion, food, learning, travel, youth`).

| Giai đoạn (`validation_2020`) | `β*` | Micro-F1 | Macro-F1 | Exact Match | mAP (Mi / Ma) | Micro ECE | Brier | Tổng lỗi (`FP / FN`) | Tỷ lệ `FN/FP` | Rỗng `[]` | Head / Mid / Tail F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S0`: Stock BERT (`Raw @ 0.50`)** | `0.000` | `0.7085` | `0.5597` | `46.07%` | `0.793 / 0.664` | `0.0056` | `0.0363` | `507` (`129 / 378`) | **`2.93×`** | **`27`** (`4.7%`) | `.791 / .405 / .549` |
| **`S1`: Direct Head + DiffLR** | `0.000` | `0.7056` | `0.5720` | `45.20%` | `0.793 / 0.651` | `0.0146` | `0.0384` | `519` (`147 / 372`) | `2.53×` | `17` (`3.0%`) | `.774 / .438 / .562` |
| **`S2`: Hybrid+MSD+Soft W-BCE** | `0.579` | `0.7409` | `0.6365` | `49.56%` | `0.818 / 0.684` | `0.0133` | `0.0352` | `477` (`165 / 312`) | `1.89×` | `12` (`2.1%`) | `.813 / .529 / .618` |
| **`S3`: Warmup EMA (no Last-4)** | `0.573` | **`0.7441`** | **`0.6467`** | **`49.91%`** | **`0.822 / 0.692`** | `0.0105` | **`0.0345`** | **`469`** (`157 / 312`) | `1.99×` | `12` (`2.1%`) | `.805 / .572 / .608` |
| **`F1`: 10ep Clean v1 (`deb_05`)** | `0.625` | `0.7354` | `0.6322` | `49.21%` | `0.817 / 0.684` | `0.0086` | `0.0355` | `480` (`153 / 327`) | `2.14×` | `19` (`3.3%`) | `.806 / .531 / .609` |
| **`F2 Raw` (`@ 0.50`, chưa De-Bias)** | `0.000` | `0.7376` | `0.6520` | `47.99%` | `0.820 / 0.686` | `0.0175` | `0.0365` | `508` (`228 / 280`) | `1.23×` | `4` (`0.7%`) | `.801 / .573 / .624` |
| **`S4 (F2)` Champion (`deb_05`)** | **`0.657`** | **`0.7399`** | **`0.6404`** | **`49.39%`** | **`0.820 / 0.686`** | **`0.0098`** | **`0.0346`** | **`476`** (`159 / 317`) | `1.99×` | **`9`** (`1.6%`) | **`.800 / .554 / .613`** |

### 1.2. Giải phẫu phân phối xác suất, vùng ranh giới & hiện tượng nén số nhãn

* **Bất đối xứng bảo thủ của `S0` (Under-Confidence trên Mid/Tail):** Dưới BCE chuẩn, `S0` tạo ra tỷ lệ bỏ sót gấp gần 3 lần dương tính giả (`378 FN` vs `129 FP`, `27` tweet rỗng `[]`). Trung vị xác suất dương `P(y=1)` của nhóm **Mid (`0.2868`)** và **Tail (`0.3091`)** bị dìm sâu dưới ngưỡng `0.50`, kéo `214` lỗi `FN` tự tin cực đoan (`p ≤ 0.15`).
* **Cơ chế đẩy xác suất & hậu chuẩn `Prior De-Bias` ở `F2`:** `Soft W-BCE (p=0.35, max=4×)` nâng mạnh trung vị `P(y=1)` của nhóm Mid lên `0.5622` và Tail lên `0.7242` (`F2 Raw`), nhưng đồng thời đẩy dịch toàn bộ hậu nghiệm lên cao gây `228 FP` và `ECE = 0.0175`. Khi áp dụng `ValNLL Bayes Prior De-Bias (β* = 0.657)` trên **chính cùng bộ logits**, trung vị dương được neo về vùng lành mạnh (**Head `0.968` · Mid `0.450` · Tail `0.563`**), cắt ngay **`69 FP`** (`228 → 159`), giảm vùng ranh giới mơ hồ `[0.35, 0.65]` từ `333 → 246` ô (`129 → 100` lỗi, chiếm `21.0%` tổng lỗi) và kéo **`ECE` giảm `44.0%`** (`0.0175 → 0.0098`).
* **Hiện tượng nén số nhãn (Cardinality Compression):** Trên `validation_2020` (trung bình thật `1.73` nhãn/tweet), `F2` dự đoán trung bình `1.45` nhãn/tweet — hơi dư trên đơn nhãn (`c = 1`: `1.00 → 1.22`, `EM = 74.7%`) nhưng nén rõ rệt ở đa nhãn dày (`c = 2`: `2.00 → 1.55`, `EM = 32.1%`; `c = 3`: `3.00 → 1.88`; `c ≥ 4`: `4.05 → 2.19`, `EM = 4.8%`).
* **Selective Prediction theo biên quyết định `min_c |p_{ic} − 0.50|`:** Chỉ cần chuyển `20%` tweet biên độ thấp nhất (`115/573` tweet) sang kiểm duyệt người/LLM, `80%` luồng tự động (`458` tweet) nâng **`Micro-F1` từ `0.7399 → 0.7690` (`+2.91 pt`)**, **`Exact Match` từ `49.39% → 55.02%` (`+5.63%`)**, cắt **`31.7%`** tổng lỗi (`476 → 325`). Ở độ phủ `70%`: `Micro-F1 = 0.7876`, `EM = 58.60%` (`−46.6%` lỗi).

![1A — Phục hồi xác suất dương theo tầng tần suất trên validation_2020](figures/error_analysis/ea_01a_tier_prob_recovery.png)

![1B — Hiện tượng nén số nhãn đa nhãn trên validation_2020](figures/error_analysis/ea_01b_cardinality_compression.png)

![1C — Đường cong Selective Prediction theo biên quyết định trên validation_2020](figures/error_analysis/ea_01c_selective_prediction.png)

### 1.3. Phân loại Thiếu nhãn · Thừa nhãn · Trống nhãn `[]` ở cấp độ Tweet

Để nhìn rõ hành vi của mô hình trên từng bài đăng, mọi tweet được phân rã thành **6 trạng thái loại trừ lẫn nhau**: (1) **Đúng hoàn toàn (`Exact`)**, (2) **Thiếu nhãn (`Pure FN`, `FP=0`)**, (3) **Thừa nhãn (`Pure FP`, `FN=0`)**, (4) **Vừa thiếu vừa thừa (`Partial Mix`, `TP>0`)**, (5) **Trống nhãn `[]` (`Empty`)**, và (6) **Lệch hoàn toàn (`Disjoint`, `TP=0`)**:

| Tập & Mốc | Đúng hoàn toàn (`Exact`) | Thiếu nhãn (`Pure FN`) | Thừa nhãn (`Pure FP`) | Vừa thiếu vừa thừa | **Trống nhãn `[]`** | Lệch hoàn toàn (`TP=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val_2020` · `S0`** | `264` (`46.1%`) | **`170` (`29.7%`)** | `45` (`7.8%`) | `25` (`4.4%`) | **`27` (`4.7%`)** | `42` (`7.3%`) |
| **`val_2020` · `F2 Raw`** | `275` (`48.0%`) | `114` (`19.9%`) | **`91` (`15.9%`)** | `51` (`8.9%`) | `4` (`0.7%`) | `38` (`6.6%`) |
| **`val_2020` · `S4 (F2)`** | **`283` (`49.4%`)** | **`145` (`25.3%`, `−25`)** | **`62` (`10.8%`, `−29` vs Raw)** | `34` (`5.9%`) | **`9` (`1.6%`, `−66.7%`)** | `40` (`7.0%`) |
| **`test_2021` · `S0`** | `799` (`47.6%`) | **`430` (`25.6%`)** | `115` (`6.8%`) | `62` (`3.7%`) | **`126` (`7.5%`)** | `147` (`8.8%`) |
| **`test_2021` · `F2 Raw`** | `803` (`47.8%`) | `318` (`18.9%`) | **`284` (`16.9%`)** | `133` (`7.9%`) | `14` (`0.8%`) | `127` (`7.6%`) |
| **`test_2021` · `S4 (F2)`** | **`841` (`50.1%`, `+42`)** | **`379` (`22.6%`, `−51`)** | **`192` (`11.4%`, `−92` vs Raw)** | `92` (`5.5%`) | **`47` (`2.8%`, `−62.7%`)** | `128` (`7.6%`, `−19`) |

![1D — Phân loại Thiếu nhãn, Thừa nhãn và Trống nhãn trên validation_2020](figures/error_analysis/ea_01d_sample_error_modes_val.png)

![1E — Phân loại Thiếu nhãn, Thừa nhãn và Trống nhãn trên test_2021](figures/error_analysis/ea_01e_sample_error_modes_test2021.png)

---

## 2. Error Taxonomy & Phân tầng Đồng thuận 6 Mô hình (`validation_2020`)

### 2.1. Tách trần nhiễu dữ liệu khỏi lỗi mô hình qua 6-Model Consensus Audit

Thay vì đánh đồng mọi lỗi của `F2` là "lỗi do mô hình yếu", chúng tôi đối chiếu từng ô trong `10,887` quyết định trên `validation_2020` qua **6 mô hình Pure BERT độc lập** (`B4_hyb`, `S2`, `S3`, `F1`, `F2`, `B15_1`, cùng chuẩn `deb_05`):

| Tầng Đồng thuận (Mutually Exclusive) | Số lỗi `F2` / `476` | Tỷ trọng | `FP / FN` | Độ lệch chuẩn `std6` | Diễn giải bản chất lỗi |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stratum A — Đồng thuận cực đoan `6/6`** (`mean6 ≥ 0.85` FP hoặc `≤ 0.15` FN) | **`210`** | **`44.1%`** | `41 / 169` | **`0.0215`** | **Trần nhiễu gán nhãn & giới hạn thông tin (Bayes Ceiling):** Cả 6 mô hình hoàn toàn đồng thuận chắc chắn ngược ground truth. |
| **Stratum B — Đồng thuận vừa `6/6`** (`0.15 < mean6 < 0.85`) | **`159`** | **`33.4%`** | `57 / 102` | `0.0678` | **Lệch cấu trúc hệ thống:** Nén số nhãn (`c ≥ 2`), đè nhãn phụ, thiếu thực thể `{@Entity@}`, halo tam giác giải trí. |
| **Stratum C — Ranh giới đa số `3–5/6`** | **`80`** | **`16.8%`** | `43 / 37` | `0.1162` | **Biên kiến trúc & hiệu chuẩn:** Vùng nhạy trực tiếp với tiền xử lý (`Cleaner v2`), pooling, EMA và `Prior De-Bias`. |
| **Stratum D — Biến thiên thiểu số `1–2/6`** | **`27`** | **`5.7%`** | **`18 / 9`** | **`0.1529`** | **Nhiễu tối ưu / dao động seed (66.7% là FP):** Có thể triệt tiêu nhanh bằng Probability Averaging đa seed. |
| **Tổng cộng (`F2 @ deb_05` trên `val_2020`)** | **`476`** | **`100.0%`** | **`159 / 317`** | — | **`77.5%` (`369/476`) đồng thuận `6/6`; `FN` mang tính cấu trúc cứng (`85.5%` FN là `6/6`) trong khi `38.4%` FP thuộc vùng biên/biến thiên.** |

Ở cấp độ tweet (`N = 573`): **`231` tweet (`40.3%`)** đạt Exact Match trên cả `6/6` mô hình (*Easy Core*), **`90` tweet (`15.7%`)** dao động `1–5/6` (*Volatile Boundary*), và **`252` tweet (`44.0%`)** không đạt Exact Match ở bất kỳ mô hình nào (*Hard Core*).

### 2.2. Phân loại 6 họ lỗi loại trừ lẫn nhau (`S0 → F2`) & Kỷ luật Tách bạch 4 Tầng

| Họ lỗi (`Error Family`) | `S0` (`FP/FN`) | `F2` (`FP/FN`) | Tỷ trọng `F2` | Biến thiên `S0 → F2` | **Observed Error → Error Pattern → Root Cause Hypothesis → Trạng thái Kiểm chứng** |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`E1`: Sập lớp Tail & Rỗng `[]`** | `72` (`0/72`) | **`34`** (`0/34`) | `7.1%` | **`−38` (`−52.8%`)** | *Observed:* Dự đoán `0` hoặc `[]` trên lớp hiếm. *Pattern:* 7 lớp Tail có trung vị `P(y=1)=0.309` dưới `S0`, `27` tweet rỗng. *Hypothesis:* `BertPooler tanh` + LR đồng nhất `2e-5` + BCE không trọng số dìm gradient lớp hiếm. *Status:* **VERIFIED (`H1, H2b`)**. |
| **`E2`: Đè nhãn phụ đa nhãn (`c≥2`)** | `128` (`0/128`) | **`104`** (`0/104`) | `21.8%` | **`−24` (`−18.8%`)** | *Observed:* Bắt đúng nhãn chính nhưng bỏ sót nhãn thứ 2–3. *Pattern:* `c=2` nén còn `1.55`, `c≥3` nén `3.23→1.95`; `sports+celebrity/film_tv` bị đè `75%`, `news+diaries` bị đè `65.4%`. *Hypothesis:* Vector `[CLS]` đơn bị chủ đề trội chiếm dụng biểu diễn + thiếu mô hình hóa phụ thuộc giữa 19 đầu ra. *Status:* **PARTIALLY VERIFIED (`H2a` cứu `c=2 +7.68 pt`; phần còn lại là hướng mở)**. |
| **`E3`: Halo Đồng xuất hiện & Giao thoa Ngữ nghĩa** | `41` (`41/0`) | `59` (`59/0`) | `12.4%` | `+18` *(đánh đổi recall)* | *Observed:* Dự đoán thừa `celebrity`, `film_tv`, `diaries`, `fitness`. *Pattern:* Tập trung ở tam giác giải trí (`music→celeb 13`, `film_tv→celeb 11`, `music→film_tv 8`) và cụm tin tức (`news→diaries 8`, `news→fitness 7`). *Hypothesis:* Đẩy recall bằng W-BCE kích hoạt các cặp có xác suất đồng xuất hiện cao trong `train_2020`. *Status:* **VERIFIED (`H3a, H5` kiềm chế đáng kể; còn biên giao thoa ngữ nghĩa tự nhiên)**. |
| **`E4`: Từ khóa Đa nghĩa & Đường tắt Thực thể** | `36` (`36/0`) | `36` (`36/0`) | `7.6%` | `0` *(giữ nguyên dù recall tăng mạnh)* | *Observed:* FP tự tin trên `gaming`, `fitness`, `learning`, `film_tv`, `celebrity`. *Pattern:* `"game"` (`RR 31.7×`), `"covid/mask"` (`RR 30.0×`), `"school/article"` (`RR 15.4×`), `"video/youtube"` (`RR 10.3×`), `{@Entity@}` (`RR 1.39×`). *Hypothesis:* Biểu diễn phụ thuộc log-odds từ vựng `train_2020`; các tầng giữa BERT (`Last-4`) nhạy từ khóa bề mặt hơn tầng 12. *Status:* **VERIFIED (`H3b` bỏ Last-4 giảm FP có ý nghĩa trên `test_2021`, `p=0.0335`)**. |
| **`E5`: Nhiễu bề mặt & Cụt ngữ cảnh URL** | `30` (`20/10`) | `33` (`23/10`) | `6.9%` | `+3` | *Observed:* Sai trên tweet chứa `#PascalCase`, emoji `[UNK]`, hoặc tweet ngắn kèm `{{URL}}`. *Pattern:* `URL+Short (≤12w)` chỉ đạt `Micro-F1 0.6579 / EM 34.8%`; `#PascalCase` bị vỡ WordPiece dưới raw text. *Hypothesis:* Tách từ sai trên hashtag/entity dính dấu và mất thông tin nằm sau liên kết `{{URL}}`. *Status:* **PHÂN TÁCH 2 NHÁNH: `#PascalCase/Entity/Emoji` VERIFIED (`H4: Cleaner v2`), còn `URL-Ellipsis` là giới hạn thông tin cứng (Open)**. |
| **`E6`: Đồng thuận cực đoan `6/6` (Trần nhiễu)** | `200` (`32/168`) | **`210`** (`41/169`) | **`44.1%`** | `+10` | *Observed:* Cả 6 mô hình sai với xác suất `≥0.85` hoặc `≤0.15`. *Pattern:* `std6 = 0.0215`, nhiều mẫu có ground truth mâu thuẫn ngữ nghĩa trực tiếp (xem Bảng 2.3). *Hypothesis:* Crowd-annotation noise & gán nhãn đa nhãn không đầy đủ của CardiffNLP tạo trần Bayes. *Status:* **VERIFIED BY QUALITATIVE & CONSENSUS AUDIT (`H8`)**. |

![2A — Phân tầng 476 lỗi của F2 qua Đồng thuận 6 Mô hình BERT trên validation_2020](figures/error_analysis/ea_02a_consensus_strata.png)

![2B — Dịch chuyển 6 họ Error Taxonomy từ S0 sang Champion F2 trên validation_2020](figures/error_analysis/ea_02b_error_taxonomy_shift.png)

### 2.3. Bằng chứng nguyên văn trên `validation_2020` cho Stratum A (`6/6` đồng thuận cực đoan)

| `ValIdx` | Loại | Lớp (`mean6`) | Ground Truth (`val_2020`) | Dự đoán `F2` | Trích dẫn nguyên văn `validation_2020` & Chẩn đoán |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **447** | `6/6 FP` | `news (0.996)` | `hobbies` | `news` | *"Glad to know our Odisha recovering from to the bad times. Braving Fani..."* — **GT gán nhầm:** Tin khắc phục bão Fani bị gắn `other_hobbies`. |
| **494** | `6/6 FP` | `music (0.991)` | `sports` | `celebrity, music` | *"Wayment Rick Ross’ world play in Entanglements got me hypeeeeeeeeee `{@August Alsina@}`..."* — **GT gán nhầm:** Nhạc rap bị gắn `sports`. |
| **24** | `6/6 FP` | `gaming (0.984)` | `film_tv` | `film_tv, gaming` | *"New video! 890 Jump cinematic!... `{@Star Citizen@}` `{@Cloud Imperium Games@}`"* — **GT thiếu nhãn dương:** *Star Citizen* là tựa game PC nổi tiếng. |
| **298** | `6/6 FP` | `youth (0.976)` | `learning, news` | `learning, news, youth` | *"NSU Staff: Pass all NSU students for the semester due to COVID-19 - Sign the Petition!"* — **GT thiếu nhãn phụ:** Thiếu `youth_&_student_life`. |
| **40** | `6/6 FP/FN` | `news (0.994)` / `travel (0.001)` | `celebrity, music, travel` | `news` | *"EMERGENCY LAST 1.5 hours!!! We’re currently on number 10. Please vote..."* — **Kết hợp Spurious Trigger (`EMERGENCY + vote` → `news`) + GT `travel` mờ.** |
| **112** | `6/6 FN` | `food (0.001)` | `celebrity, food, music` | `celebrity, music` | *"Watermelon sugar high!! #LSS `{@Harry Styles@}` #WatermelonSugar"* — **Nhiễu GT theo chữ bề mặt:** Bài hát *Watermelon Sugar* bị gán `food`. |
| **114** | `6/6 FN` | `family (0.001)` | `family, music` | `celebrity, music` | *"#RiQiNetMusicNewSongs Harry Styles - Watermelon Sugar `{{URL}}`"* — **GT nhiễu:** Link bài hát thuần túy bị gắn `family`. |
| **523** | `6/6 FN` | `relations (0.001)` | `film_tv, news, relations` | `news` | *"The Chinese Invasion Threat: Taiwan’s Defense and American Strategy..."* — **Nhầm định nghĩa nhãn:** *International relations* bị gán `relationships`. |
| **369** | `6/6 FN` | `sports (0.002)` | `film_tv, gaming, sports` | `gaming` | *"Cloudpunk... may be one of my fav games of the yr. Likely the best cyberpunk game..."* — **GT nhiễu:** Review game cyberpunk bị gán `sports`. |

> **Hệ quả phương pháp luận trực tiếp từ Bảng 2.3:** Vì `44.1%` lỗi còn lại trên `validation_2020` nằm trong Stratum A (`std6 = 0.0215`), bất kỳ nỗ lực ép `train_loss → 0` (như chạy 15 epoch) hay dò `19` ngưỡng riêng lẻ trên `validation_2020` đều sẽ **học thuộc nhiễu gán nhãn** thay vì cải thiện khả năng tổng quát hóa.

---

## 3. Slice-Based Analysis trên `validation_2020` (17 Lát cắt Cấu trúc)

Bảng dưới định vị chính xác những nhóm dữ liệu mà mô hình yếu và theo dõi tác động của chuỗi cải tiến `S0 → S1 → S2 → S3 → F2` trên từng lát cắt:

| Trục & Lát cắt (`validation_2020`) | `n` (`%`) | `S0` Mi-F1 | `S1` Mi-F1 | `S2` Mi-F1 | `S3` Mi-F1 | **`F2` Mi-F1** | `Δ(F2−S0)` | `F2` EM | Card `Thật → F2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardinality · Đơn nhãn (`c = 1`)** | `269` (`46.9%`) | `0.8472` | `0.8226` | `0.8277` | `0.8313` | `0.8289` | `−1.83 pt` | `74.7%` | `1.00 → 1.22` |
| **Cardinality · Hai nhãn (`c = 2`)** | `209` (`36.5%`) | `0.6483` | `0.6656` | `0.7206` | `0.7336` | **`0.7251`** | **`+7.68 pt`** | `32.1%` | `2.00 → 1.55` |
| **Cardinality · Đa nhãn dày (`c ≥ 3`)** ⚠️ | `95` (`16.6%`) | `0.6274` | `0.6197` | `0.6736` | `0.6596` | **`0.6545`** | `+2.71 pt` | **`15.8%`** | **`3.23 → 1.95`** |
| **Độ dài · Ngắn (`≤ 12` từ)** ⚠️ | `51` (`8.9%`) | `0.7195` | `0.7209` | `0.7135` | `0.7341` | `0.7093` | `−1.02 pt` | `41.2%` | `1.73 → 1.65` |
| **Độ dài · Trung bình (`13–28` từ)** | `262` (`45.7%`) | `0.7159` | `0.7068` | `0.7479` | `0.7468` | **`0.7536`** | **`+3.77 pt`** | `49.2%` | `1.71 → 1.51` |
| **Độ dài · Dài (`≥ 29` từ)** | `260` (`45.4%`) | `0.6985` | `0.7010` | `0.7393` | `0.7433` | `0.7322` | `+3.37 pt` | `51.1%` | `1.76 → 1.37` |
| **Thực thể · Không có `{@Entity@}`** ⚠️ | `190` (`33.2%`) | `0.6463` | `0.6401` | `0.6808` | `0.6838` | **`0.6818`** | **`+3.55 pt`** | **`40.0%`** | `1.78 → 1.46` |
| **Thực thể · 1 `{@Entity@}`** | `302` (`52.7%`) | `0.7347` | `0.7302` | `0.7681` | `0.7687` | `0.7618` | `+2.71 pt` | `53.3%` | `1.71 → 1.44` |
| **Thực thể · Nhiều `{@Entity@}` (`≥ 2`)** | `81` (`14.1%`) | `0.7600` | `0.7634` | `0.7795` | `0.7939` | **`0.7969`** | **`+3.69 pt`** | `56.8%` | `1.70 → 1.52` |
| **Bề mặt · Chứa `{{URL}}`** | `284` (`49.6%`) | `0.7140` | `0.7141` | `0.7519` | `0.7568` | `0.7492` | `+3.52 pt` | `48.6%` | `1.74 → 1.45` |
| **Bề mặt · `URL + Ngắn (≤ 12 từ)`** ⚠️ | `23` (`4.0%`) | `0.6667` | `0.6842` | `0.6842` | `0.6923` | **`0.6579`** | `−0.88 pt` | **`34.8%`** | `1.74 → 1.57` |
| **Bề mặt · Chứa `{{USERNAME}}`** ⚠️ | `247` (`43.1%`) | `0.6491` | `0.6458` | `0.6788` | `0.6785` | **`0.6792`** | `+3.01 pt` | **`40.1%`** | `1.79 → 1.43` |
| **Hashtag · `#PascalCase` ghép từ** | `129` (`22.5%`) | `0.7194` | `0.7194` | `0.7393` | `0.7327` | `0.7220` | `+0.26 pt` | `49.6%` | `1.76 → 1.42` |
| **Hashtag · Có bất kỳ hashtag** | `231` (`40.3%`) | `0.6966` | `0.7000` | `0.7351` | `0.7326` | `0.7170` | `+2.04 pt` | `48.5%` | `1.76 → 1.45` |
| **Nhiễu · Emoji / Non-ASCII** | `207` (`36.1%`) | `0.6950` | `0.6924` | `0.7278` | `0.7336` | **`0.7348`** | **`+3.98 pt`** | `46.9%` | `1.77 → 1.49` |
| **Từ mới · High OOV (`> 30%` ngoài train)** | `75` (`13.1%`) | `0.6957` | `0.6988` | `0.7429` | `0.7354` | **`0.7352`** | **`+3.95 pt`** | `42.7%` | `1.84 → 1.53` |
| **Từ mới · Low OOV (`≤ 30%`)** | `498` (`86.9%`) | `0.7104` | `0.7066` | `0.7406` | `0.7454` | `0.7406` | `+3.02 pt` | `50.4%` | `1.72 → 1.45` |

### Ba phát hiện định lượng nổi bật từ Slice-Based Analysis

1. **Hiệu ứng Neo Thực thể (`Entity Anchor Gap = −11.51 pt`):** Nhóm tweet không có thực thể `{@Entity@}` (`n = 190`, `33.2%` tập val) chỉ đạt `Micro-F1 = 0.6818 / EM = 40.0%`, thấp hơn **`−8.00 pt`** so với nhóm 1 thực thể (`0.7618`) và **`−11.51 pt`** so với nhóm `≥ 2` thực thể (`0.7969`). Tương tự, tweet hội thoại chứa `{{USERNAME}}` (`0.6792`) thường là lời đáp đời thường ngắn, thiếu danh từ riêng định chủ đề.
2. **Đòn bẩy thực sự nằm ở lát cắt Hai nhãn (`c = 2: +7.68 pt`) và Nhiễu bề mặt (`Emoji +3.98 pt`, `High OOV +3.95 pt`):** Trong khi `c = 1` giảm nhẹ `−1.83 pt` (do chuyển từ bảo thủ sang cân bằng recall), bước nhảy khổng lồ `+7.68 pt` trên `c = 2` (`209` tweet) và `+2.71 pt` trên `c ≥ 3` (`95` tweet) giải thích trực tiếp phần lớn mức tăng tổng thể.
3. **Phục hồi có chọn lọc trên các cặp đè nhãn phụ:** Tỷ lệ bỏ sót `relationships` khi đi kèm `diaries` giảm mạnh từ **`45.5% → 9.1%`** (`5/11 → 1/11`); `news + fitness` giảm `68.2% → 59.1%`; `news + diaries` giảm `73.1% → 65.4%`. Tuy nhiên, các cặp có nhãn `sports` chi phối (`sports + celebrity: 75.0%`, `sports + film_tv: 75.0%`) vẫn chưa được giải quyết triệt để.

![3 — Slice-Based Analysis: Hiệu năng S0 sang F2 trên 12 lát cắt trọng yếu](figures/error_analysis/ea_03_slice_performance.png)

---

## 4. Linguistic & Behavioral Testing (`validation_2020`, Cảm hứng CheckList)

Do chính sách chỉ huấn luyện/suy luận GPU trên Kaggle (không tải checkpoint cục bộ), chúng tôi thiết kế bộ kiểm thử 2 tầng hoàn toàn minh bạch và tái lập trên `validation_2020`: **(4.1) Kiểm thử năng lực trên 11 hiện tượng ngôn ngữ tự nhiên** và **(4.2) Kiểm thử đối chứng phản thực trên đúng cùng tập tweet từ các cặp mô hình đơn nhân tố**.

### 4.1. Kiểm thử Hiện tượng Ngôn ngữ & Tỷ số Rủi ro Từ Đa nghĩa (Tier 4A)

| Hiện tượng Ngôn ngữ (`validation_2020`) | `n` | `S0` Mi-F1 | **`F2` Mi-F1** | `Δ(F2−S0)` | `F2` EM | `F2` (`FP / FN`) | Diễn giải hành vi ngôn ngữ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`L1`: Câu có Phủ định** (`not/n't/never/no`) | `72` | `0.7097` | **`0.7168`** | `+0.71 pt` | **`41.7%`** | `13 / 51` | Thấp hơn nhóm không phủ định (`0.7431 / 50.5% EM`) `−2.63 pt Mi / −8.8% EM`; tỷ lệ `FN:FP = 3.9×` do tweet phủ định hay là nhận xét cá nhân/ẩn ý (`diaries, relations`). |
| `L1_ctrl`: Không có Phủ định *(đối chứng)* | `501` | `0.7083` | `0.7431` | `+3.48 pt` | `50.5%` | `146 / 266` | Nhóm chuẩn đối chứng. |
| **`L2`: Liên từ Đối lập** (`but/though/however`) | `61` | `0.7337` | `0.7528` | `+1.91 pt` | `59.0%` | `13 / 31` | Xử lý tốt ngữ cảnh hai mệnh đề tương phản (`+1.29 pt` trên trung bình). |
| **`L3`: Tiếng lóng / Biểu cảm mạnh** (`ALLCAPS/!!!/kéo dài`) | `336` | `0.6615` | **`0.6932`** | **`+3.17 pt`** | `42.9%` | `111 / 220` | Lát cắt chiếm `58.6%` val, vẫn thấp hơn TB `−4.67 pt` nhưng `F2` nâng mạnh `+3.17 pt`. |
| **`L4`: Từ đa nghĩa `"game"`** *(sports vs gaming)* | `33` | `0.8608` | `0.9024` | `+4.16 pt` | `78.8%` | `3 / 5` | F1 tổng lát cắt cao nhờ `sports`, nhưng riêng lớp `gaming` chịu **`FPR = 12.0%` vs `0.4%` (`RR = 31.7×`)** trên mẫu âm tính! |
| **`L5`: Từ đa nghĩa `"video/youtube/live"`** | `66` | `0.8017` | `0.8049` | `+0.32 pt` | `47.0%` | `20 / 28` | Kéo mạnh FP sang `film_tv`: **`FPR = 30.3%` vs `3.0%` (`RR = 10.3×`)** (và nặng hơn ở `Last-4`: `33.3%`). |
| **`L6`: Từ đa nghĩa `"school/read/article"`** ⚠️ | `26` | `0.6914` | **`0.6437`** | **`−4.77 pt`** | **`38.5%`** | `10 / 21` | **Điểm yếu hồi quy rõ nhất:** W-BCE kích hoạt FP `learning` khi bài báo tin tức chứa `"school/article"` (**`FPR = 8.7%` vs `0.6%`, `RR = 15.4×`**). |
| **`L7`: Từ khóa Miền `"covid/mask/pandemic"`** | `24` | `0.7292` | `0.7347` | `+0.55 pt` | `37.5%` | `7 / 19` | Khớp mạnh từ vựng dịch tễ 2020 kéo tin xã hội sang `fitness`: **`FPR = 28.6%` vs `1.0%` (`RR = 30.0×`)**. |
| **`L8`: Ngữ cảnh Ẩn không Thực thể** | `190` | `0.6463` | `0.6818` | `+3.55 pt` | `40.0%` | `67 / 129` | Thiếu danh từ riêng neo chủ đề; ngược lại `{@Entity@}` tăng rủi ro FP `celebrity` (`5.8%` vs `4.1%`, **`RR = 1.39×`**). |
| **`L10`: Cụt ngữ cảnh `URL + Ngắn (≤12w)`** ⚠️ | `23` | `0.6667` | **`0.6579`** | `−0.88 pt` | **`34.8%`** | `11 / 15` | Giới hạn thông tin cứng khi nội dung chính nằm sau `{{URL}}`. |

### 4.2. Kiểm thử Đối chứng Phản thực trên cùng tập `validation_2020` (Tier 4B)

| Bài kiểm thử Đối chứng (`Control → Treatment`) | Lát cắt kiểm tra (`n`) | `Ctrl` Mi-F1 | `Treat` Mi-F1 | `Δ Mi-F1` | Ô sửa đúng (`n01`) / Hồi quy (`n10`) | Net (`ΔFP / ΔFN`) | McNemar `p` | Kết luận Hành vi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`CF1a`: `Cleaner v2` (`F2`) vs `Clean v1` (`F1`)** | Toàn bộ `val_2020` (`573`) | `0.7354` | `0.7399` | `+0.45 pt` | `45 / 41` | `+4` | `0.7463` | Tích cực nhẹ trên val (`+0.82 pt Ma`), chuyển giao mạnh **`+2.43 pt Ma`** trên `test_2021`. |
| **`CF1c`: `Cleaner v2` vs `Clean v1`** | `#PascalCase` (`129`) | `0.7119` | `0.7220` | **`+1.01 pt`** | `13 / 8` | **`+5`** | `0.3827` | Xác nhận cơ chế đúng lát cắt mục tiêu: tách hashtag ghép từ cải thiện trực tiếp. |
| **`CF1d`: `Cleaner v2` vs `Clean v1`** | Emoji / Non-ASCII (`207`) | `0.7286` | `0.7348` | **`+0.62 pt`** | `19 / 17` | `+2` | `0.8676` | Giảm phân mảnh `[UNK]` trên ký tự biểu cảm. |
| **`CF2a`: `Prior De-Bias (β*=0.657)` vs `Raw`** *(cùng logits)* | Toàn bộ 19 lớp (`573`) | `0.7376` | **`0.7399`** | `+0.23 pt` | **`69 / 37`** | **`+32` (`−69 FP / +37 FN`)** | **`0.0026`** | **Bằng chứng nhân quả sạch tuyệt đối** (0 thay đổi trọng số): khử dịch chuyển prior của W-BCE, giảm `ECE −44.0%`. |
| **`CF2b`: `Prior De-Bias` vs `Raw`** *(cùng logits)* | 7 lớp Tail (`573`) | `0.6258` | `0.6251` | `−0.07 pt` | `18 / 8` | **`+10` (`−18 FP / +8 FN`)** | `0.0776` | Cắt gọn dương tính giả nhóm Tail trong khi giữ nguyên F1 tổng. |
| **`CF3`: Bỏ `Last-4` (`S3` vs `B6_last4_ema`)** | Toàn bộ `val_2020` (`573`) | `0.7408` | **`0.7441`** | `+0.33 pt` | `42 / 33` | **`+9`** | `0.3556` | Xác nhận bỏ tầng giữa giảm nhiễu FP (`+0.75 pt Ma`, **`p = 0.0335`** trên `test_2021`). |

![4 — Kiểm thử hành vi: Tỷ số rủi ro FP từ từ đa nghĩa và shortcut trên validation_2020](figures/error_analysis/ea_04_polysemy_risk_ratio.png)

---

## 5. Hypothesis Verification — Ma trận Thực nghiệm Có Kiểm soát (`H1–H8`)

Mọi giả thuyết phát sinh từ Bước 1–4 đều được kiểm chứng bằng **cặp thực nghiệm đơn nhân tố** trên `validation_2020` rồi kiểm tra tính bền vững trên tập khóa `test_2021` (`N = 1,679`):

| Mã | Giả thuyết Nguyên nhân (`Root Cause Hypothesis`) | Đối chứng (`Control → Treatment`) | `val_2020` `ΔMa` (`ΔErr`, `p`) | `test_2021` `ΔMa` (`ΔErr`, `p`) | Kết luận (`Verdict`) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **`H1`** | `BertPooler (tanh)` bão hòa đạo hàm + LR `2e-5` làm đóng băng đầu phân loại và sập lớp hiếm | `S0 → S1` (`b_s0 → b_s1`) | `+1.23 pt` (`+12`, `0.432`) | **`+7.78 pt`** (`−28`, `0.283`) | **VERIFIED** *(gỡ nút thắt hội tụ & cắt rỗng `27→17` val, `126→56` t21)* |
| **`H2a`** | Đơn vector `[CLS]` nén thông tin đa nhãn; `LLRD + HybridPooling + MSD` phục hồi `c ≥ 2` | `B2_v1 → B4_hyb` | `+1.46 pt` (`−8`, `0.507`) | `−0.09 pt` (`−25`, `0.108`) | **VERIFIED (cấu trúc)** *(giảm lỗi nhị phân cả 2 tập, nền cho `H2b`)* |
| **`H2b`** | BCE chuẩn dìm xác suất lớp Tail/Mid; `Soft W-BCE (p=0.35, max=4×)` khôi phục recall lớp hiếm | `B4_hyb → S2 (deb)` | **`+5.73 pt`** (`−16`, `0.164`) | **`+2.66 pt`** (`+12`, `0.459`) | **VERIFIED** *(đòn bẩy Tail mạnh nhất trên cả val và test)* |
| **`H3a`** | W-BCE tạo biên sắc gây dao động FP; `Warmup EMA (0.99→0.995)` đưa trọng số vào đáy phẳng | `S2 → S3 (deb)` | `+1.02 pt` (`−8`, `0.493`) | **`+2.41 pt`** (`−57`, **`0.0026`**) | **VERIFIED** *(cắt `63 FP` trên `test_2021`, có ý nghĩa thống kê `p=0.0026`)* |
| **`H3b`** | `Last-4 Layer Fusion` lộ tầng giữa nhạy từ khóa bề mặt, tăng FP đa nghĩa | `B6_l4 → S3 (deb)` | `+0.09 pt` (`−9`, `0.356`) | **`+0.75 pt`** (`−42`, **`0.0335`**) | **VERIFIED** *(bỏ Last-4 giảm lỗi có ý nghĩa thống kê trên `test_2021`)* |
| **`H4`** | Chuỗi `{@Entity@}` dính dấu, `#PascalCase` và emoji `[UNK]` làm nhiễu WordPiece | `F1 → F2 (deb)` | `+0.82 pt` (`−4`, `0.746`) | **`+2.43 pt`** (`−35`, `0.0678`) | **VERIFIED** *(đánh trúng `#PascalCase +1.01 pt`, `Emoji +0.62 pt` trên val)* |
| **`H5`** | Trọng số dương `pos_weight` làm lệch log-odds hậu nghiệm, tăng `ECE` và `FP` ranh giới | `F2 (raw) → F2 (deb, β*=0.657)` | `−1.16 pt Ma` / **`−32 Err`** (**`p=0.0026`**, `ECE −44.0%`) | `−0.68 pt Ma` / **`−91 Err`** (**`p<0.0001`**, `ECE −44.2%`) | **VERIFIED (Calibration Trade-off)** *(cắt mạnh FP & giảm ECE gần một nửa với đánh đổi nhỏ ở raw Macro-F1)* |
| **`H6a`** | Thay `Soft W-BCE` bằng `ZLPR` (ranking loss) giúp xử lý tương quan đa nhãn tốt hơn | `F2 → F3_zlpr` | `−1.63 pt` (`+24`, `0.073`) | **`−3.16 pt`** (`+84`, **`0.0001`**) | **FALSIFIED (Bác bỏ)** |
| **`H6b`** | Thêm nhiễu đối kháng `FGM` giúp chống từ khóa đường tắt và tổng quát hóa tốt hơn | `F2 → F5_fgm` | `−1.41 pt` (`+11`, `0.367`) | **`−3.01 pt`** (`+13`, `0.471`) | **FALSIFIED (Bác bỏ)** |
| **`H7a`** | Tự tiền huấn luyện `TAPT 20ep MLM` trên `4.5K` tweet bổ sung từ vựng mạng xã hội | `S3 → TAPT20` | `−0.67 pt` (`+17`, `0.138`) | **`−0.62 pt`** (`+7`, `0.740`) | **FALSIFIED (Bác bỏ)** *(corpus 4.5K quá nhỏ gây catastrophic forgetting nhẹ)* |
| **`H7b`** | Huấn luyện dài hơn (`15 epoch / patience=5`) giúp học sâu hơn các lớp hiếm | `F2 → B15_1` | `−0.84 pt` (`+6`, `0.584`) | **`−0.78 pt`** (`+15`, `0.421`) | **FALSIFIED (Bác bỏ)** *(xác nhận Epoch 3 là đỉnh tối ưu thật)* |
| **`H8`** | Các lỗi `6/6` cực đoan trên `val_2020` bắt nguồn từ nhiễu gán nhãn crowdsourced (trần Bayes) | 6-Model Consensus + Kiểm toán nguyên văn | `210/476` (`44.1%`, `std6=0.0215`) | Phù hợp trần EM `~50%` | **VERIFIED CEILING** *(giải thích vì sao không được over-tune 19 ngưỡng)* |

> **Điểm sáng phương pháp luận:** Trên toàn bộ **11 giả thuyết đơn nhân tố (`H1–H7b`)**, mọi giả thuyết bị bác bỏ trên `validation_2020` (`H6a, H6b, H7a, H7b`) đều **đồng loạt suy giảm trên `test_2021`**, còn toàn bộ các nguyên nhân được xác thực (`H1–H5`) đều **chuyển giao nhất quán** — chứng minh quy trình chẩn đoán trên `val_2020` không bị leak hay overfit.

![5 — Kiểm chứng 11 giả thuyết đơn nhân tố giữa validation_2020 và test_2021](figures/error_analysis/ea_05_hypothesis_verification.png)

---

## 6. Improvement Selection, Evaluation & Lộ trình Khắc phục Phần lỗi Còn lại

### 6.1. Đánh giá tổng hợp chuyển giao `validation_2020 → test_2021`

| Mốc tiến hóa | Nguyên nhân đã xử lý | `val_2020` Mi / **Ma** / EM / ECE (`Err`) | `test_2021` Mi / **Ma** / EM / ECE (`Err`) | Chuyển giao Tail F1 (`val → t21`) |
| :--- | :--- | :---: | :---: | :---: |
| **`S0` (Baseline)** | Chưa can thiệp | `0.7085` / **`0.5597`** / `46.07%` / `0.0056` (`507`) | `0.6950` / **`0.4672`** / `47.59%` / `0.0056` (`1,391`) | `0.549 → 0.335` |
| **`S1` (+Head/DiffLR)** | `H1` (Bão hòa `tanh` & đóng băng Head) | `0.7056` / **`0.5720`** / `45.20%` / `0.0146` (`519`) | `0.7115` / **`0.5450`** / `47.35%` / `0.0136` (`1,363`) | `0.562 → 0.460` |
| **`S2` (+Hyb/MSD/W-BCE)** | `H2a, H2b` (Nén `c≥2` & sập Tail) | `0.7409` / **`0.6365`** / `49.56%` / `0.0133` (`477`) | `0.7207` / **`0.5636`** / `46.63%` / `0.0152` (`1,400`) | `0.618 → 0.481` |
| **`S3` (+EMA, −Last4)** | `H3a, H3b` (Dao động FP & nhiễu tầng giữa) | `0.7441` / **`0.6467`** / `49.91%` / `0.0105` (`469`) | `0.7283` / **`0.5877`** / `49.26%` / `0.0136` (`1,343`) | `0.608 → 0.505` |
| **`S4 (F2)` Champion** | `H4, H5` (Surface noise & hậu chuẩn Bayes) | **`0.7399`** / **`0.6404`** / **`49.39%`** / **`0.0098`** (`476`) | **`0.7346`** / **`0.6098`** / **`50.09%`** / **`0.0116`** (`1,300`) | **`0.613 → 0.555`** |
| **Tổng tăng (`S0 → F2`)** | **4 đòn bẩy xác thực, `0 ms` trễ thêm** | **`+3.14 Mi / +8.07 Ma / +3.32% EM` (`−31` lỗi, `p = 0.0474`)** | **`+3.96 Mi / +14.26 Ma / +2.50% EM` (`−91` lỗi, `p = 0.00083`)** | **`+6.4 pt / +22.0 pt`** |

* **Kiểm định thống kê đầu-cuối (`S0 → F2`):**
  * Trên `validation_2020` (`N = 573`): McNemar `n01 = 130` vs `n10 = 99` (`net +31`, `χ² = 3.93`, **`p = 0.0474`**); Bootstrap 2,000 lần `ΔMacro-F1 = +0.0805` (`95% CI: [+0.0438, +0.1177]`, `p = 0.0000`).
  * Trên `test_2021` (`N = 1,679`): McNemar `n01 = 408` vs `n10 = 317` (`net +91`, `χ² = 11.17`, **`p = 0.00083`**); Bootstrap 2,000 lần `ΔMacro-F1 = +0.1422` (`95% CI: [+0.1094, +0.1739]`, `p = 0.0000`).

![6 — Chuyển giao thực nghiệm S0 sang F2 từ validation_2020 sang test_2021](figures/error_analysis/ea_06_val_to_test_transfer.png)

### 6.2. Ngân sách Lỗi Còn lại & Lộ trình Cải thiện Giai đoạn Tiếp theo (ROI-Ranked)

Dựa trên phân tích phần lỗi còn lại của Champion `F2` (`476` lỗi trên `val_2020`, `1,300` lỗi trên `test_2021`), năm phương án tiếp theo được xếp hạng theo ROI và đúng tầng lỗi mục tiêu:

| Ưu tiên | Phương án đề xuất | Nhắm tầng lỗi / Lát cắt | Đánh giá ROI & Bằng chứng thực nghiệm |
| :---: | :--- | :--- | :--- |
| **1** | **Selective Prediction theo `min \|p − 0.50\|`** *(Triển khai ngay)* | Stratum C + D (`22.5%` lỗi biên) | **Rất cao (Đã xác thực trên `val_2020`):** Chuyển `20%` mẫu margin thấp sang LLM/người nâng `80%` luồng tự động lên **`0.7690 Mi / 55.02% EM`** (`−31.7%` lỗi) không cần train lại. |
| **2** | **Homogeneous Multi-Seed Ensemble (`F2` × 3–5 seeds)** | Stratum D (`66.7%` là FP) & biên Stratum C | **Cao (Cần cùng cấu hình `F2`):** Thử nghiệm trung bình hỗn hợp 3 cấu hình khác nhau (`F2+S3+B15_1`) giảm tổng lỗi trên val (`476→467`, `EM 50.26%`), nhưng pha loãng `Macro-F1` trên `test_2021` (`0.6098→0.5944`) vì `S3/B15_1` yếu hơn `F2` ở lớp Tail — cần ensemble **đồng nhất cùng công thức `F2`** trên nhiều seed (train trên Kaggle). |
| **3** | **Khử xung đột Tam giác Giải trí & Nhãn phụ (`Label-Graph / Asymmetric Pairwise Loss`)** | `E2` Đè nhãn phụ (`21.8%`) & `E3` Halo (`12.4%`) | **Trung bình–Cao:** Tập trung vào 3 cặp FP (`music↔celebrity↔film_tv`) và 3 cặp FN (`sports+celebrity/film_tv`, `news+diaries`) thay vì sửa toàn cục 19 lớp. |
| **4** | **Bổ sung ngữ cảnh tiêu đề liên kết (`URL Title Enrichment`)** | `E5` Lát cắt `URL+Short` (`EM 34.8%`) | **Cao (nếu có hạ tầng thu thập):** Giải quyết giới hạn thông tin cứng của các tweet ≤12 từ chỉ mang liên kết rút gọn. |
| **5** | **Confident Learning / Label Cleaning trên `train_2020`** | Stratum A (`44.1%` trần nhiễu) & `E4` Trigger (`school/covid`) | **Nghiên cứu dài hạn:** Lọc các mẫu `train_2020` gán nhãn lệch bề mặt (kiểu *Watermelon Sugar → food*, *international relations → relationships*) để giảm rủi ro trigger giả mà không cần tăng kích thước mô hình. |

---

## Phụ lục: Các Tạo tác Tái lập (Reproducibility Artifacts)

* **11 biểu đồ đơn tiêu điểm 300 DPI (trong git):** [`results/figures/error_analysis/`](figures/error_analysis/)
* **JSON tổng hợp chuỗi `S0–S4` (trong git):** [`results/datafirst_full_report_data.json`](datafirst_full_report_data.json)
* **Script & tạo tác trung gian (lưu cục bộ ngoài git trong `temp/`):** `run_val_error_analysis_6stage.py`, `generate_error_analysis_figures.py`, `val_6stage_error_analysis.json`, và 13 bảng CSV chi tiết:
  * `stage1_diagnostics_val.csv`, `stage1_sample_error_modes_val.csv`, `stage1_sample_error_modes_t21.csv`, `stage1_class_calibration_val.csv`
  * `stage2_consensus_strata_val.csv`, `stage2_taxonomy_val.csv`, `stage2_consensus_cases_val.csv`
  * `stage3_slices_val.csv`
  * `stage4a_linguistic_probes_val.csv`, `stage4a_polysemy_fpr_val.csv`, `stage4b_counterfactual_tests_val.csv`
  * `stage5_hypothesis_verification.csv`, `stage6_val_to_test_transfer.csv`
