# Bài nói hoàn chỉnh: Multi-label Topic Classification trên Twitter với BERT (slide 1–39)

Dùng với `presentation/BERT_Twitter_Topic_Modeling_final.pptx` (bản `final_scale100` cùng số slide). Phụ lục không nói.

- **Thời lượng ước tính:** bản đầy đủ khoảng 32–36 phút; bỏ các đoạn *(có thể bỏ)* còn khoảng 29–33 phút (tính theo 190–220 tiếng/phút; nên bấm giờ thử). Thời gian ghi ở từng slide là mức chậm.
- **Quy ước:** `[...]` là thao tác, không đọc. `(có thể bỏ)` là đoạn cắt khi thiếu giờ. Câu sau `→ Nối sang slide` đọc to để chuyển trang.
- **Mạch câu chuyện:** một BERT-base nhỏ đi được bao xa → dữ liệu khó ở bốn chỗ (G1–G4) → mỗi chỗ một bước (S1–S4) → đo từng bước → còn sai ở đâu → kết luận.

## Slide 1 · Bìa  [~55s · cộng dồn 00:55]

```text
Em chào thầy cô, anh mentor và các bạn. Em là Nguyễn Văn Sơn. Hôm nay em trình bày đề tài Multi-label Topic Classification trên Twitter với BERT.

[Chỉ tweet ở góc phải]
Em xin bắt đầu bằng một tweet thật trong tập train: “Brady v Roethlisberger, The Movie”, kèm câu đùa rằng Chris Pratt vào vai Tom. Chỉ vài dòng, nhưng tweet này mang cùng lúc ba trong số 19 chủ đề: sports, celebrity, và film & TV.

[Chỉ ba con số phía dưới]
Bài toán gồm 19 chủ đề, 7,410 tweet trong giai đoạn 2019–2021, và mô hình bert-base-uncased khoảng 110 triệu tham số.

Câu hỏi xuyên suốt bài nói là: nếu giữ nguyên một BERT-base nhỏ, không pretrain thêm trên tweet, nhưng đọc kỹ dữ liệu và sửa đúng chỗ, thì mô hình đi được bao xa?

→ Nối sang slide 2: Để trả lời câu hỏi đó, bài nói đi theo sáu phần.
```

## Slide 2 · Nội dung  [~25s · cộng dồn 01:21]

```text
[Chỉ lần lượt sáu mục]
Sáu phần gồm: phát biểu bài toán, khám phá dữ liệu, các công trình liên quan, phương pháp đề xuất, kết quả thực nghiệm cùng error analysis, và cuối cùng là kết luận.

(có thể bỏ) Sợi chỉ của cả bài là bốn vấn đề rút ra từ dữ liệu, mỗi vấn đề nhận một bước cải tiến, và cuối cùng em đo xem mỗi bước đóng góp bao nhiêu.

→ Nối sang slide 3: Em bắt đầu với phần một.
```

## Slide 3 · Phần 1 (trang chuyển)  [~10s · cộng dồn 01:30]

```text
→ Nối sang slide 4: Phần thứ nhất là phát biểu bài toán: đầu vào là gì, đầu ra là gì, và chấm điểm thế nào.
```

## Slide 4 · Một tweet có thể thuộc nhiều chủ đề  [~60s · cộng dồn 02:29]

```text
[Chỉ khung DATASET]
Dữ liệu em dùng là tweet_topic_multi của CardiffNLP, được Antypas và cộng sự giới thiệu tại COLING 2022.

[Chỉ INPUT]
Đầu vào là một tweet tiếng Anh ngắn, tối đa 62 từ. Trong tweet có thể có tên thực thể viết dạng {@…@}, các placeholder {{USERNAME}}, {{URL}}, và hashtag.

[Chỉ OUTPUT]
Đầu ra là một vector 19 chiều, mỗi chiều là 0 hoặc 1. Mỗi chủ đề là một quyết định có hoặc không, độc lập với nhau. Đây là điểm khác multi-class: multi-class chỉ chọn một nhãn, còn ở đây một tweet có thể nhận nhiều nhãn cùng lúc.

[Chỉ tweet ví dụ bên phải, rồi ba tín hiệu]
Quay lại tweet ở trang bìa: “Chris Pratt” gợi celebrity, “The Movie” gợi film & TV, còn Brady và Roethlisberger gợi sports.

[Chỉ vector y]
Vậy vector đầu ra có 3 vị trí bằng 1 và 16 vị trí bằng 0.

→ Nối sang slide 5: Khi một tweet có nhiều nhãn, thế nào là đúng không còn đơn giản, nên em nói rõ thước đo trước.
```

## Slide 5 · Precision, Recall, F1 và Exact Match  [~80s · cộng dồn 03:51]

```text
[Chỉ khung Precision]
Precision trả lời câu hỏi: trong các nhãn mô hình đã dự đoán, bao nhiêu phần là đúng. Công thức là TP chia cho TP cộng FP.

[Chỉ khung Recall]
Recall hỏi theo chiều ngược lại: trong các nhãn ground truth, mô hình tìm được bao nhiêu. Công thức là TP chia cho TP cộng FN.

[Chỉ hai hình tròn giao nhau]
Phần giao là TP, tức dự đoán đúng. Phần chỉ nằm trong dự đoán là FP, dự đoán thừa. Phần chỉ nằm trong ground truth là FN, bỏ sót.

[Chỉ F1 và Exact Match]
F1 là harmonic mean của hai chỉ số, nên chỉ cao khi cả Precision và Recall cùng cao. Exact Match khắt khe nhất: một tweet chỉ được tính khi đúng đủ 19 trên 19 nhãn.

[Chỉ Micro F1 và Macro F1]
Về cách lấy trung bình: Micro-F1 gộp mọi ô tweet nhân label rồi tính một lần, nên các nhãn lớn chi phối kết quả. Macro-F1 tính riêng từng label rồi trung bình đều 19 label, nên chủ đề hiếm có tiếng nói ngang chủ đề phổ biến. Vì vậy chỉ số chính em theo dõi là Macro-F1, đo ở threshold 0.5.

(có thể bỏ) Em không dùng accuracy theo từng ô, vì hơn 90% số ô là 0: chỉ cần đoán toàn 0 đã “đúng” phần lớn.

→ Nối sang slide 6: Để thấy các cách lấy trung bình khác nhau đến mức nào, em dùng một ví dụ rất nhỏ.
```

## Slide 6 · Precision và Recall: theo tweet và theo class  [~100s · cộng dồn 05:29]

```text
[Chỉ bảng]
Trong bảng này, hàng là tweet, cột là chủ đề. Mô hình chỉ đoán đúng news; còn sports và music không đúng lần nào.

[Chỉ cột xanh dương “Theo tweet”]
Cách thứ nhất là theo tweet: chấm từng hàng. Tweet 1 đoán một nhãn và đúng, nên Precision là 100; nhưng có ba nhãn thật mà chỉ tìm được một, nên Recall là 33. Tweet 3 đoán hai nhãn, đúng một, nên Precision là 50. Trung bình ba tweet: Precision 83, Recall 78.

[Chỉ hàng vàng “Theo class”]
Cách thứ hai là theo class: chấm từng cột. news được 100, sports 0, music 0. Trung bình ba class: Precision 33, Recall 33.

(có thể bỏ) Riêng sports không được dự đoán lần nào, nên Precision là 0 trên 0, quy ước tính bằng 0.

[Chỉ khung Micro]
Cách thứ ba, Micro, gộp mọi ô lại: 3 ô TP xanh lá, 1 ô FP đỏ và 2 ô FN cam. Precision là 3 trên 4, tức 75; Recall là 3 trên 5, tức 60.

Nhớ nhanh thế này: theo tweet, mỗi tweet một phiếu; Macro, mỗi class một phiếu; Micro, mỗi lượt nhãn một phiếu.

[Chỉ lại hai khung đầu bên phải]
Cùng một mô hình: tính theo tweet trông khá ổn, 83 và 78, nhưng tính theo class thì lộ ngay việc bỏ quên cả chủ đề. Đó là lý do Macro-F1 là chỉ số chính, và ở phần kết quả em đọc cả hai góc nhìn.

(có thể bỏ) Công thức phía dưới chia cho 19 là cho dataset thật; ví dụ này có 3 class nên chia cho 3.

→ Nối sang slide 7: Chốt xong cách đo, em đi vào dữ liệu.
```

## Slide 7 · Phần 2 (trang chuyển)  [~10s · cộng dồn 05:38]

```text
→ Nối sang slide 8: Phần thứ hai là khám phá dữ liệu: trước khi sửa mô hình, em tìm xem dữ liệu khó ở đâu.
```

## Slide 8 · Tổng quan dataset  [~70s · cộng dồn 06:50]

```text
[Chỉ thanh A, từ trái sang phải]
Dữ liệu có 7,410 tweet, chia theo thời gian. Từ 09/2019 đến 08/2020 là 5,731 tweet, gồm train_2020 với 4,585 tweet, còn validation và test_2020 mỗi tập 573 tweet.

[Chỉ phần màu cam]
Từ 09/2020 đến 08/2021 là test_2021 với 1,679 tweet. Đây là tập out-of-time: dữ liệu của năm sau, đúng tình huống thực tế khi mô hình học dữ liệu cũ rồi gặp dữ liệu mới.

[Chỉ biểu đồ B và khung đỏ]
Dữ liệu năm sau có nhãn thưa hơn: trung bình mỗi tweet ở train_2020 có 1.71 nhãn, còn ở test_2021 là 1.55, giảm 9.2%. Trong khi đó độ dài tweet gần như không đổi, vẫn khoảng 28 từ.

→ Nối sang slide 9: Em đi sâu vào ba đặc điểm của dữ liệu; đặc điểm đầu tiên là đa nhãn.
```

## Slide 9 · Hơn nửa số tweet có từ 2 chủ đề trở lên  [~55s · cộng dồn 07:46]

```text
[Chỉ biểu đồ A]
Trong train_2020, 48.2% tweet chỉ có một nhãn, còn 51.8% có từ hai nhãn trở lên, và 15.6% có từ ba nhãn.

[Chỉ biểu đồ B, thanh trên cùng]
Các nhãn cũng không đi một mình. Biểu đồ bên phải cho biết khi tweet đã có nhãn A thì khả năng có thêm nhãn B là bao nhiêu. Ví dụ, 72.7% tweet fitness cũng mang nhãn news.

[Chỉ hai thanh đỏ]
Còn cặp music và celebrity đi cùng nhau nhiều nhất, với 334 tweet. Mọi người nhớ giúp em cặp này, vì nó sẽ quay lại ở phần phân tích lỗi.

Như vậy đa nhãn là trường hợp phổ biến chứ không phải ngoại lệ: biểu diễn của một tweet phải đủ thông tin cho nhiều chủ đề cùng lúc.

→ Nối sang slide 10: Đặc điểm thứ hai là các nhãn rất không đều nhau.
```

## Slide 10 · Class imbalance: news gấp 20 lần fashion  [~55s · cộng dồn 08:40]

```text
[Chỉ cột news và khung xanh]
news là nhãn phổ biến nhất, 32.56% tweet train, tức 1,493 tweet.

[Chỉ cột fashion và khung đỏ]
Ngược lại, fashion chỉ chiếm 1.61%, tức 74 tweet. Hai đầu chênh nhau 20.18 lần. Vài lớp khác cũng rất ít: youth 83 tweet, travel 94 tweet. Và nếu xét từng ô tweet nhân nhãn, 91.01% là số 0.

(có thể bỏ) Cột xanh nhạt là test_2021; có thể thấy phân bố đã khác, em nói kỹ ở slide sau.

Đây là một long tail rất rõ. Với BCE thông thường, 19 lớp được coi như nhau, nên lớp hiếm dễ bị mô hình bỏ qua; đó cũng là nơi còn nhiều dư địa nhất.

→ Nối sang slide 11: Đặc điểm thứ ba là dữ liệu thay đổi theo thời gian.
```

## Slide 11 · Temporal shift (2020 → 2021) và input length  [~50s · cộng dồn 09:32]

```text
[Chỉ biểu đồ A]
Từ train_2020 sang test_2021, tỷ lệ chủ đề thay đổi rõ: news giảm 13.1 điểm phần trăm, diaries giảm 7.1; ngược lại sports tăng 9.6 và music tăng 5.9.

[Chỉ biểu đồ B, hai đường]
Trong khi đó, phân bố độ dài tweet gần như trùng nhau: trung bình 28.3 từ ở train_2020 và 27.9 từ ở test_2021.

Vậy cái thay đổi là người ta nói về chuyện gì, chứ không phải viết dài hay ngắn. Thêm vào đó, tập train chỉ có 4,585 tweet, nên khi fine-tune, mô hình dễ khớp quá vào phân bố của năm 2020.

→ Nối sang slide 12: Hiểu dữ liệu rồi, em xem các công bố trước đã làm đến đâu.
```

## Slide 12 · Phần 3 (trang chuyển)  [~5s · cộng dồn 09:39]

```text
→ Nối sang slide 13: Phần thứ ba là các công trình liên quan, và những chỗ còn bỏ ngỏ.
```

## Slide 13 · Kết quả đánh giá trên test 2021 của các công bố  [~55s · cộng dồn 10:33]

```text
[Chỉ nửa trái]
Bên trái là Macro-F1 trên test 2021 từ các nghiên cứu, thuộc sáu họ mô hình: SVM đạt 30.5, Flan-T5 37.4, BERT-base 50.1, BERTweet 52.7, ChatGPT 54.8 và TimeLM-large 58.8.

[Chỉ nửa phải]
Bên phải là số CardiffNLP công bố trên Hugging Face, gồm Micro-F1 màu xanh dương và Macro-F1 màu xanh lá. Micro-F1 nằm trong khoảng 72.5 đến 73.7, còn Macro-F1 từ 53.5 đến 58.0.

Nhìn chung, những mô hình đạt Macro-F1 cao thường lớn hơn BERT-base, hoặc được pretrain thêm trên tweet. Nhóm vẫn chọn bert-base-uncased, khoảng 110 triệu tham số và không pretrain trên tweet, làm điểm xuất phát.

→ Nối sang slide 14: Vậy với BERT-base, tokenizer đang đọc một tweet như thế nào?
```

## Slide 14 · Subword fragmentation và emoji thành [UNK]  [~95s · cộng dồn 12:07]

```text
[Chỉ hàng số phía trên]
Trước hết, những thành phần gây nhiễu này rất phổ biến. Khoảng hai phần ba số tweet, tức 66.7%, có mention dạng {@…@}, tổng cộng 4,171 lượt. Gần một nửa có {{URL}}, hơn 40% có {{USERNAME}}, và gần 40% có hashtag. Nghĩa là đây không phải vài trường hợp lẻ.

[Chỉ bảng]
Vấn đề nằm ở cách BERT cắt chữ. Tokenizer của BERT tách riêng từng dấu câu, rồi WordPiece cắt từ không có trong vocab thành mảnh nhỏ, mảnh nối tiếp có dấu ##. Ví dụ {{URL}} chỉ cần báo là “ở đây có một đường link”, nhưng lại thành 6 mảnh: bốn dấu ngoặc, cộng “ur” và “##l”.

(có thể bỏ) {{USERNAME}} cũng 6 mảnh. {@YouTube@} thành 5 mảnh mà chỉ một mảnh là chữ youtube. Còn hashtag #NowPlaying thành 4 mảnh.

[Chỉ dòng trái tim, rồi số 460/527]
Với emoji thì nặng hơn: không chỉ bị cắt mà mất hẳn nội dung. Trái tim mang cảm xúc rất rõ, nhưng qua tokenizer chỉ còn [UNK], tức là “không biết”. Có tới 460 trên 527 lượt emoji và biểu tượng rơi vào trường hợp này.

[Chỉ khung kết luận]
Tóm lại, nhiều token bị tốn cho ký hiệu, còn phần lớn emoji thì mất thông tin. Đây là bằng chứng nhiễu có tồn tại; còn làm sạch xong được thêm bao nhiêu, em trình bày ở phần kết quả.

→ Nối sang slide 15: Đó là vấn đề thứ nhất. Ghép với ba điều đã thấy ở phần dữ liệu, là tweet mang nhiều nhãn, các lớp mất cân bằng và phân bố đổi giữa hai năm, nhóm gom lại thành bốn Gap.
```

## Slide 15 · 4 Gap chính của các công bố  [~70s · cộng dồn 13:16]

```text
[Chỉ hàng G1]
G1 là nhiễu văn bản: 66.7% tweet chứa {@…@}, và 460 trên 527 lượt emoji, ký tự đặc biệt thành [UNK]. Đưa văn bản thô thẳng vào tokenizer vừa gây nhiễu, vừa mất ngữ nghĩa.

[Chỉ hàng G2]
G2 là đa nhãn: 51.8% tweet train có từ hai nhãn trở lên, trong khi classification head mặc định còn hạn chế khi phải biểu diễn nhiều chủ đề cùng lúc.

[Chỉ hàng G3]
G3 là mất cân bằng lớp: news gấp 20 lần fashion, mà BCE chuẩn lại gán trọng số như nhau cho cả 19 lớp.

[Chỉ hàng G4]
G4 là thay đổi theo thời gian: news giảm 13.1, sports tăng 9.6, trong khi fine-tune trên tập nhỏ khoảng 4.5K tweet rất dễ overfitting.

Bốn Gap nằm ở bốn chỗ khác nhau: đầu vào, classification head, loss, và độ ổn định khi train. Vì vậy mỗi Gap nhận một bước riêng, và em đo từng bước một.

→ Nối sang slide 16: Trước khi vào phương pháp, em đối chiếu xem các mô hình đã công bố đi đến đâu với bốn Gap này.
```

## Slide 16 · Các mô hình công bố hiện nay  [~60s · cộng dồn 14:18]

```text
[Chỉ chú thích ký hiệu phía dưới]
Bảng này là đánh giá của nhóm: dấu chéo là còn hạn chế, tam giác là khắc phục một phần, dấu tích là đã xử lý.

[Chỉ lần lượt từng hàng]
BERT-base còn hạn chế ở cả bốn Gap. RoBERTa-large khắc phục một phần G1. BERTweet, pretrain trên 850 triệu tweet, xử lý được G1.

TimeLM khắc phục một phần G1 và xử lý G4. Các bản Twitter-RoBERTa của CardiffNLP khắc phục một phần G1 và G4. Các LLM zero-shot xử lý được G1, G2 và G4, nhưng cần từ 7 tỷ đến hơn 100 tỷ tham số.

[Chỉ cột G3]
Đáng chú ý là cột G3: trong bảng này chưa công bố nào xử lý mất cân bằng lớp. Còn G2 thì chỉ nhóm LLM zero-shot làm được.

[Chỉ hàng PA]
Phương án đề xuất nhắm vào cả bốn Gap, trong khi vẫn giữ 110 triệu tham số và không pretrain trên tweet. Mức đạt được đến đâu, em trình bày ở phần kết quả.

→ Nối sang slide 17: Bây giờ là phần phương pháp.
```

## Slide 17 · Phần 4 (trang chuyển)  [~10s · cộng dồn 14:27]

```text
→ Nối sang slide 18: Phần thứ tư là phương pháp đề xuất: đầu tiên là cách train và chấm, sau đó là bốn bước cải tiến.
```

## Slide 18 · Quy trình training và evaluation  [~60s · cộng dồn 15:28]

```text
[Chỉ cột Data và Training]
Mọi cấu hình đều đi qua cùng một quy trình. Mô hình BERT multi-label học trên train_2020, gồm 4,585 tweet.

[Chỉ validation_2020 và khung Select on validation]
Trong quá trình train, các checkpoint được chấm trên validation_2020 với 573 tweet, và nhóm chọn epoch tốt nhất.

[Chỉ test_2021 và test_2020]
Sau đó mô hình được chấm trên hai tập test: test_2020, cùng giai đoạn với train, và test_2021 của năm sau.

[Chỉ khung Evaluation]
Chỉ số gồm Micro và Macro Precision, Recall, F1 ở threshold 0.5, cùng với mAP macro, là chỉ số không phụ thuộc threshold.

Em nói rõ một giới hạn: mỗi cấu hình chỉ chạy một seed, và việc giữ hay bỏ cải tiến có tham khảo kết quả test_2021, nên đây không phải một tập kiểm chứng hoàn toàn độc lập.

→ Nối sang slide 19: Trên khung quy trình này, em bắt đầu từ mốc gốc rồi thêm từng bước.
```

## Slide 19 · Các hướng đề xuất: mốc S0 và bước S1  [~25s · cộng dồn 15:54]

```text
[Chỉ khối S0]
Mốc so sánh là S0: BERT-base với BCE, threshold 0.5, chưa xử lý Gap nào.

[Click]
Bước đầu tiên, S1, nhắm vào G1, nhiễu văn bản: thêm một tweet cleaner chạy trước tokenizer.

(có thể bỏ) Ở mỗi bước em nói cùng một nhịp: Gap nào, làm gì, lưu ý gì. Con số em gom lại ở phần kết quả để dễ so sánh.

→ Nối sang slide 20: Cleaner làm cụ thể như sau.
```

## Slide 20 · S1: Preprocessing: Tweet cleaner  [~50s · cộng dồn 16:42]

```text
[Chỉ Raw tweet]
Đây là một tweet thật trong train_2020, còn nguyên {@Aly Fila@}, chữ “It s” bị tách, hình trái tim, các hashtag và {{URL}}.

[Chỉ lần lượt bảy khối]
Cleaner xử lý theo bảy bước: chuẩn hóa Unicode; bỏ markup quanh tên thực thể; đổi username và URL thành token quen thuộc; sửa dấu nháy và dạng rút gọn; tách hashtag thành từ; đổi emoji thành chữ; cuối cùng gộp ký tự lặp và khoảng trắng thừa.

[Chỉ Cleaned tweet, so từng cặp]
Kết quả là: {@Aly Fila@} còn Aly Fila; “It s” thành “It's”; trái tim thành “love relationship”; #TranceFamily thành “Trance Family”; và {{URL}} thành “http”.

Điểm quan trọng là cleaner chỉ thay đổi đầu vào; mô hình phía sau vẫn là BERT-base như cũ.

→ Nối sang slide 21: S1 xử lý đầu vào; bước tiếp theo đi vào đầu ra của mô hình, tức classification head.
```

## Slide 21 · Các hướng đề xuất: thêm bước S2  [~30s · cộng dồn 17:11]

```text
[Chỉ S0 và S1 đã có]
Đến đây ta đã có mốc S0 và bước S1.

[Click]
G2 liên quan đến classification head và learning rate. Ở bước S2, em thay head mặc định bằng direct [CLS] head, và cho head một learning rate riêng.

[Chỉ dòng kỹ thuật bổ trợ phía dưới]
Cũng trong bước này, cách chọn checkpoint và weight decay được đổi theo, nên mức thay đổi của S2 là của cả gói.

→ Nối sang slide 22: Hai loại head khác nhau thế nào, em đặt cạnh nhau.
```

## Slide 22 · S2: Stock head và direct [CLS] head  [~65s · cộng dồn 18:18]

```text
[Chỉ hàng trên S0, S1, từ trái sang phải]
Hàng trên là head mặc định, dùng ở S0 và S1: vector [CLS] đi qua pooler gồm một lớp Dense và hàm tanh, rồi dropout, rồi lớp Linear từ 768 xuống 19, và sigmoid cho từng nhãn. Toàn bộ mô hình dùng chung một learning rate 3e-5.

[Chỉ hàng dưới S2 và ô “Pooler removed”]
Hàng dưới là S2: bỏ pooler, đưa thẳng vector [CLS] qua dropout 0.2 vào lớp Linear. Pooler vốn được huấn luyện cùng tác vụ next sentence prediction khi pretrain BERT, nên nhóm để đầu phân loại học trực tiếp trên [CLS].

[Chỉ hai learning rate]
Learning rate cũng được tách đôi. Encoder đã pretrain học chậm, 2e-5, để giữ kiến thức nền. Head mới khởi tạo ngẫu nhiên thì học nhanh hơn, 5e-4, tức gấp 25 lần. Ý tưởng này dựa trên discriminative learning rate trong ULMFiT và nghiên cứu fine-tune BERT của Sun và cộng sự.

(có thể bỏ) Số tham số của mô hình không đổi; cái thay đổi là đường đi từ [CLS] đến 19 nhãn và tốc độ học của phần head.

→ Nối sang slide 23: Xong head, vấn đề tiếp theo là mất cân bằng lớp.
```

## Slide 23 · Các hướng đề xuất: thêm bước S3  [~40s · cộng dồn 18:58]

```text
[Click]
G3 là mất cân bằng lớp: news gấp khoảng 20 lần fashion. Bước S3 thay BCE chuẩn bằng class-weighted BCE.

[Chỉ dòng kỹ thuật bổ trợ]
Trong cùng bước S3, em thêm ba kỹ thuật nữa: layer-wise learning rate decay, hybrid pooling và multi-sample dropout. Vì vậy kết quả của S3 là của cả gói, không tách riêng cho weighted BCE.

(có thể bỏ) Nói ngắn gọn: layer-wise learning rate decay cho các layer thấp học chậm hơn; hybrid pooling kết hợp vector [CLS], trung bình các token và attention; còn multi-sample dropout dùng 5 mặt nạ dropout rồi lấy trung bình loss.

→ Nối sang slide 24: Cơ chế chính của S3 là trọng số lớp, em giải thích trên slide sau.
```

## Slide 24 · S3: BCE có trọng số và logit de-bias  [~80s · cộng dồn 20:20]

```text
[Chỉ khung Training, từ trái sang phải]
Nửa trên là lúc train. Từ tần suất nhãn trong train_2020, mỗi lớp nhận một trọng số: lớp càng hiếm, trọng số càng lớn.

[Chỉ cột Class weights]
Trọng số được làm mềm và chặn trần ở 4: ví dụ news khoảng 1.29, còn fashion bằng 4. Weighted BCE dùng các trọng số này, nên khi đoán sai một nhãn hiếm, mô hình bị phạt nặng hơn.

[Chỉ khung Inference]
Nhưng phạt nặng như vậy cũng đẩy xác suất của lớp hiếm lên cao hơn thực tế. Vì thế lúc dự đoán có thêm logit de-bias: lấy logit của mỗi lớp trừ đi β nhân log của trọng số, rồi mới qua sigmoid và threshold 0.5.

[Chỉ ô “β fitted on validation”]
β chỉ là một con số chung cho cả 19 lớp, được chọn trên validation sao cho negative log-likelihood nhỏ nhất.

[Chỉ công thức bên trái]
Phép trừ này tương đương với việc mỗi lớp có một ngưỡng riêng trên xác suất thô: lớp hiếm có ngưỡng cao hơn, tức phải tự tin hơn mới được dự đoán.

(có thể bỏ) Chẳng hạn với β khoảng 0.657, ngưỡng của news khoảng 54%, còn fashion khoảng 71%.

Một lưu ý về thứ tự: S3 mới dùng nửa training; nửa inference, tức logit de-bias, được áp dụng ở mô hình cuối, bước S4.

→ Nối sang slide 25: Bước cuối cùng nhắm vào độ ổn định.
```

## Slide 25 · Các hướng đề xuất: thêm bước S4  [~15s · cộng dồn 20:35]

```text
[Click]
G4 là temporal shift và overfitting: tập train nhỏ, trong khi năm sau phân bố đã đổi. Bước S4 thêm EMA của model weights, và áp dụng logit de-bias lúc dự đoán.

→ Nối sang slide 26: EMA hoạt động như sau.
```

## Slide 26 · S4: Exponential Moving Average (EMA) of Model Weights  [~75s · cộng dồn 21:50]

```text
[Chỉ vòng lặp bên trái]
Bên trái là vòng train quen thuộc: lấy mini-batch 16 tweet, forward và tính loss, backward với gradient clipping 1.0, rồi AdamW cập nhật trọng số. Bộ trọng số đang học này gọi là online weights θ.

[Chỉ mũi tên “moving average” và công thức]
Song song, em giữ thêm một bản sao gọi là EMA weights m. Sau mỗi step, m mới bằng d nhân m cũ, cộng (1 − d) nhân θ. Nói đơn giản, m là trung bình trượt của θ, nên ít bị giật theo vài batch nhiễu.

(có thể bỏ) Ví dụ một trọng số của m đang là 0.50, một batch nhiễu kéo θ lên 0.70; với d bằng 0.995, m chỉ nhích lên 0.501.

[Chỉ đồ thị EMA decay]
Hệ số d không cố định: nó bắt đầu từ khoảng 0.18 để lúc đầu m bám nhanh theo θ, rồi tăng dần đến trần 0.995.

[Chỉ “Score on validation” và “Save best checkpoint”]
Cuối mỗi epoch, bản m được chấm trên validation, và nếu tốt hơn thì được lưu làm checkpoint. Khi dự đoán chỉ dùng một bộ trọng số này, nên EMA không làm mô hình to hơn hay chậm hơn.

→ Nối sang slide 27: Đó là đủ bốn bước. Giờ đến câu hỏi quan trọng nhất: kết quả ra sao?
```

## Slide 27 · Phần 5 (trang chuyển)  [~10s · cộng dồn 22:00]

```text
→ Nối sang slide 28: Phần thứ năm là kết quả thực nghiệm và error analysis. Em bắt đầu bằng bức tranh chung so với các mốc đã công bố.
```

## Slide 28 · Đối chiếu S4 với các mốc đã công bố  [~95s · cộng dồn 23:35]

```text
[Chỉ hàng S4 đầu bảng]
Mô hình cuối S4, BERT-base 110 triệu tham số, không pretrain trên tweet, đạt trên test_2021: Micro-F1 73.46, Macro-F1 60.98 và Exact Match 50.09%.

[Chỉ cột Macro-F1, từ trên xuống]
Về Macro-F1, S4 cao nhất trong bảng này: TimeLM-large 58.84, OPT-350M 58.78, RoBERTa-large 58.71, RoBERTa-large bản của CardiffNLP 57.95, và Twitter-RoBERTa-19-90M 56.56.

So với RoBERTa-large 354 triệu tham số, S4 chỉ dùng khoảng 31% số tham số mà Macro-F1 cao hơn 2.27 điểm.

[Chỉ Micro-F1 và Exact Match của Twitter-RoBERTa-19-90M]
Em cũng nói rõ: ở Micro-F1 và Exact Match, Twitter-RoBERTa-19-90M vẫn cao hơn, 73.67 so với 73.46, và 51.34% so với 50.09%.

[Chỉ hàng S0 cuối bảng]
Còn điểm xuất phát S0 là Macro-F1 46.72, Micro-F1 69.50 và Exact Match 47.59%.

Một lưu ý để so sánh cho đúng mức: S4 chạy một seed và cấu hình có tham khảo test_2021, nên em không khẳng định đây là state-of-the-art.

→ Nối sang slide 29: Vậy từ 46.72 lên 60.98 đến từ đâu? Em tách theo từng bước.
```

## Slide 29 · Phân tích theo cải tiến đề xuất trên test_2021  [~105s · cộng dồn 25:20]

```text
[Chỉ tiêu đề các cột]
Mỗi hàng là một bước, so với bước ngay trước, đo ở threshold 0.5. Ba cột là Macro-F1, Micro-F1 và Rare-class F1, tức F1 trung bình của 5 chủ đề hiếm có dưới 150 tweet train.

[Chỉ hàng S0 → S1]
S1, tweet cleaner: Macro-F1 tăng 6.8 điểm, từ 46.7 lên 53.5, và Rare-class F1 tăng 9.7 điểm.

[Chỉ hàng S1 → S2]
S2, direct [CLS] head cùng learning rate cho head: Macro-F1 tăng thêm 2.2, lên 55.7; Rare-class F1 gần như giữ nguyên.

[Chỉ hàng S2 → S3]
S3, class-weighted BCE cùng các kỹ thuật đi kèm: Macro-F1 thêm 1.2, lên 56.8, còn Rare-class F1 tăng 4.5 điểm, đúng chỗ S3 nhắm vào.

[Chỉ hàng S3 → S4]
S4 tăng 4.1 điểm Macro-F1, lên 61.0, và Rare-class F1 tăng mạnh nhất, 10.5 điểm.

[Các số tách riêng trong đoạn này không in trên slide]
Hàng này ghi EMA, nhưng bước S4 gồm cả logit de-bias. Tách ra thì EMA đóng góp cộng 4.8 điểm Macro-F1, còn de-bias làm Macro-F1 giảm 0.7 điểm. Đổi lại, cái được của de-bias là Micro-F1 thêm 0.7 điểm, Exact Match thêm 2.3 điểm, và xác suất sát thực tế hơn.

[Chỉ hàng S0 → S4]
Cộng cả lộ trình: Macro-F1 tăng 14.3 điểm, từ 46.7 lên 61.0; Micro-F1 tăng 4.0; và Rare-class F1 tăng 24.8 điểm, từ 32.1 lên 56.9. Phần được lợi nhiều nhất chính là các chủ đề hiếm.

→ Nối sang slide 30: F1 tăng như vậy là do tìm thêm được nhãn, hay do đoán chính xác hơn? Em tách Precision và Recall.
```

## Slide 30 · S0 → S4: Recall tăng cả theo label lẫn theo tweet  [~70s · cộng dồn 26:29]

```text
[Chỉ panel A]
Bên trái là góc nhìn theo label, trung bình đều 19 chủ đề. Recall tăng từ 39.5 lên 55.5, tức thêm 16.0 điểm.

[Chỉ các cột Precision màu cam, từ S0 đến S4]
Precision giảm dần từ S0 đến S3, từ 74.9 xuống 60.6, rồi tăng trở lại ở S4, lên 70.5. Tính cả lộ trình, Precision giảm 4.4 điểm, nhưng F1 tăng 14.3 điểm.

[Chỉ panel B]
Bên phải là góc nhìn theo tweet. Recall tăng từ 68.8 lên 75.7, thêm 6.9 điểm. Precision đi từ 78.4 lên 81.2, chủ yếu vì có ít tweet bị bỏ trống nhãn hơn. F1 tăng từ 70.6 lên 75.5, thêm 4.9 điểm.

[Chỉ hộp tóm tắt phía dưới]
Tóm lại, mô hình cuối tìm được nhiều nhãn hơn ở cả hai góc nhìn; theo label phải đổi một phần Precision, và bước S4 đã lấy lại phần lớn.

→ Nối sang slide 31: Nhóm chủ đề nào được lợi nhiều nhất? Em mở cả 19 chủ đề.
```

## Slide 31 · Per-class: Recall tăng ở 19/19  [~80s · cộng dồn 27:49]

```text
[Chỉ chú thích màu phía dưới]
Bảng này so S0 với S4 trên từng chủ đề. Ô xanh là tăng từ 5 điểm trở lên, ô vàng là giảm từ 5 điểm trở lên.

[Chỉ cột Recall, quét từ trên xuống]
Điều đầu tiên: Recall tăng ở cả 19 trên 19 chủ đề.

[Chỉ nhóm Head]
Chia theo tần suất: nhóm Head, trên 500 tweet train, F1 tăng 3.3 điểm, vì ở đây baseline đã cao.

[Chỉ nhóm Mid]
Nhóm Mid, từ 150 đến 500 tweet, tăng 15.9 điểm; ví dụ relationships tăng 33.1 và business tăng 32.0 điểm F1.

[Chỉ nhóm Tail]
Nhóm Tail, dưới 150 tweet, tăng nhiều nhất, 24.8 điểm: youth tăng 42.2, learning 34.7, fashion 33.3; bốn trên năm lớp tăng hơn 14 điểm.

[Chỉ các ô vàng ở cột Precision]
Cái giá là Precision giảm ở một số lớp, ví dụ relationships từ 90.0 xuống 68.9, đổi lại Recall từ 14.8 lên 50.8.

(có thể bỏ) Chỉ có food giảm F1, và giảm rất nhẹ, 0.9 điểm.

Nói gọn: chủ đề càng ít dữ liệu thì càng được lợi.

→ Nối sang slide 32: Mức tăng này có giữ được khi sang năm sau không?
```

## Slide 32 · S0 → S4: Hiệu suất cải thiện liên tục trên test_2021  [~55s · cộng dồn 28:46]

```text
[Chỉ chú giải phía dưới biểu đồ]
Nét đứt là test_2020, cùng giai đoạn với train; nét liền là test_2021, của năm sau.

[Chỉ biểu đồ A, đường liền]
Trên test_2021, Micro-F1 tăng qua từng bước, từ 69.5 lên 73.5.

[Chỉ biểu đồ B, đường liền]
Macro-F1 cũng tăng qua từng bước, từ 46.7 lên 61.0.

[Chỉ khoảng cách giữa hai đường tại S4]
So hai năm ở Macro-F1, S4 là bước mất ít nhất: từ 64.8 trên test_2020 xuống 61.0 trên test_2021, tức giảm 3.8 điểm.

(có thể bỏ) Em lưu ý là trên test_2020, S2 vẫn cao hơn S4; vì vậy em chỉ nói S4 giữ hiệu năng tốt khi sang năm sau, chưa kết luận đã xử lý xong temporal shift.

→ Nối sang slide 33: Mô hình đã tốt lên, nhưng còn sai ở đâu?
```

## Slide 33 · Lỗi của S4: tập trung tại nhóm Giải trí  [~75s · cộng dồn 30:02]

```text
[Chỉ hộp “1,300 lỗi”]
Trên test_2021, S4 còn 1,300 lỗi, gồm 495 lần dự đoán thừa và 805 lần bỏ sót. So với S0 là giảm 91 lỗi, và số tweet không được dự đoán nhãn nào giảm từ 126 xuống 47, tức giảm 62.7%.

[Chỉ hộp “Nhóm Giải trí”]
Lỗi dự đoán thừa tập trung ở nhóm giải trí: celebrity với 124 FP và film & TV với 73 FP chiếm 39.8% tổng số FP.

[Chỉ ô đậm nhất trên heatmap]
Hàng là nhãn thật, cột là nhãn bị thêm thừa. Ô đậm nhất là tweet music bị thêm celebrity, 72 lần, đúng cặp đi cùng nhau nhiều nhất em đã nhắc ở phần dữ liệu. Tiếp theo là film & TV bị thêm celebrity, 49 lần, và music bị thêm film & TV, 42 lần.

[Chỉ hộp “79.1%”]
Dù vậy, phần lớn tweet sai chỉ sai một phần: trong 838 tweet chưa đạt Exact Match, 79.1% vẫn đúng ít nhất một nhãn, và 60.3% chỉ lệch đúng một nhãn.

→ Nối sang slide 34: Em nhìn kỹ hơn vào lỗi qua ba biểu đồ.
```

## Slide 34 · Error Analysis: nhãn phụ và xác suất  [~75s · cộng dồn 31:18]

```text
[Chỉ biểu đồ trái]
Biểu đồ thứ nhất là các lỗi dự đoán thừa phổ biến nhất, dẫn đầu là music bị thêm celebrity. celebrity cũng là lớp khó nhất nhóm Head, với Precision 47.5 và Recall 45.7; riêng lớp này chịu 124 trên 495 FP và 133 trên 805 FN.

[Chỉ biểu đồ giữa]
Biểu đồ thứ hai là các nhãn phụ bị bỏ sót, nhiều nhất là đoán đúng news nhưng bỏ science, 40 lần. Tổng cộng 541 trên 805 lỗi bỏ sót, tức 67%, nằm trên những tweet mà mô hình đã đúng ít nhất một nhãn.

[Chỉ biểu đồ phải]
Biểu đồ thứ ba là xác suất mô hình gán cho các nhãn bị bỏ sót: 383 trường hợp dưới 0.1, tức 48%; 239 trường hợp từ 0.1 đến 0.3; chỉ 183, khoảng 23%, nằm gần threshold.

Vì vậy hạ threshold chỉ khắc phục được một phần nhỏ: gần một nửa là những nhãn mô hình gán xác suất rất thấp.

→ Nối sang slide 35: Hệ quả rõ nhất là tweet càng nhiều nhãn thì càng khó.
```

## Slide 35 · Tweet càng nhiều nhãn, Recall theo tweet càng thấp  [~80s · cộng dồn 32:38]

```text
[Chỉ biểu đồ A]
Chia tweet theo số nhãn thật: tweet một nhãn có Recall theo tweet 89.6; tweet hai nhãn còn 59.0; từ ba nhãn là 54.5. Trong khi đó Precision vẫn cao, tới 89.8 ở nhóm từ ba nhãn: mô hình đoán khá chắc, nhưng đoán thiếu. Với tweet từ hai nhãn trở lên, trung bình S4 chỉ dự đoán 1.49 đến 1.83 nhãn.

[Chỉ bảng B, hàng Exact Match]
Bảng bên phải chia 1,679 tweet theo kiểu đúng sai. Từ S0 sang S4, số tweet đạt Exact Match tăng từ 799 lên 841.

[Chỉ các hàng giảm]
Tweet chỉ thiếu nhãn giảm 51, tweet sai hoàn toàn giảm 19, và tweet bị bỏ trống giảm mạnh nhất, 79.

[Chỉ hai hàng tăng]
Đổi lại, tweet chỉ thừa nhãn tăng 77, và tweet vừa thừa vừa thiếu tăng 30. Nói cách khác, S4 mạnh dạn hơn: bớt bỏ trống, bớt thiếu, nhưng thêm thừa nhiều hơn.

(có thể bỏ) Ví dụ nhãn thật là music và celebrity: đoán đủ cả hai là Exact Match; chỉ đoán music là thiếu; đoán thêm film & TV là thừa; chỉ đoán sports là sai hoàn toàn; không đoán gì là empty prediction.

→ Nối sang slide 36: Con số nói vậy, còn trên tweet thật thì trông ra sao?
```

## Slide 36 · Error Analysis: bốn ví dụ thật  [~80s · cộng dồn 33:59]

```text
[Chỉ dòng 1]
Ví dụ đầu là một tweet về sáng kiến tăng khả năng tiếp cận vaccine COVID ở Monroe County. Nhãn thật là news và science. Mô hình rất chắc về news, 0.99, nhưng chỉ cho science 0.10, nên bỏ sót. Kiểu đúng news, bỏ science này xảy ra 40 lần.

[Chỉ dòng 2]
Ví dụ hai là một người xin phát bài #Wonder của Shawn Mendes. Nhãn thật chỉ là music, nhưng thấy tên nghệ sĩ, mô hình thêm celebrity với xác suất 0.61. music bị thêm celebrity xảy ra 72 lần.

(có thể bỏ) [Chỉ dòng 3] Ví dụ ba là bức ảnh đám mây hình chim tui trên núi Aoraki, nhãn thật là arts & culture. Không nhãn nào đạt 0.5, vì thông tin nằm trong bức ảnh mà mô hình chỉ đọc được chữ. Riêng arts & culture bị bỏ sót 34 trên 48.

(có thể bỏ) [Chỉ dòng 4] Ví dụ bốn là lời cổ vũ tay đua F1 Mick Schumacher. Mô hình dự đoán sports với 0.97, nghe rất hợp lý, nhưng nhãn được gán là other hobbies. Đây nghiêng về nhập nhằng khi gán nhãn; other hobbies bị bỏ sót tới 68 trên 81.

(có thể bỏ) Tức là ngoài mô hình, còn có giới hạn từ thông tin hình ảnh và từ chính cách gán nhãn.

→ Nối sang slide 37: Em xin tổng kết.
```

## Slide 37 · Phần 6 (trang chuyển)  [~5s · cộng dồn 34:03]

```text
→ Nối sang slide 38: Phần cuối cùng là kết luận.
```

## Slide 38 · S4 đạt Macro-F1 cao nhất trong nhóm baselines  [~115s · cộng dồn 36:00]

```text
[Chỉ ba ô trên cùng]
Mô hình cuối đạt Macro-F1 60.98 trên test_2021, tăng 14.3 điểm so với S0 và cao hơn TimeLM-large 2.14 điểm. Nó chỉ dùng 31% số tham số của RoBERTa-large mà Macro-F1 cao hơn 2.27 điểm. Thời gian dự đoán là 1.83 ms mỗi tweet, cùng mức với S0 là 2.06 ms, và mô hình hội tụ sớm ở epoch 3.

[Chỉ cột G1]
Bốn Gap tương ứng bốn bước, mỗi con số đều so với bước ngay trước. S1 làm sạch văn bản, thêm 6.8 điểm Macro-F1, và số tweet bị bỏ trống giảm từ 126 xuống 53.

[Chỉ cột G2]
S2 thay head và learning rate, thêm 2.2 điểm; Recall Macro tăng từ 46.1 lên 51.6.

[Chỉ cột G3]
S3 nhắm vào mất cân bằng lớp, thêm 1.2 điểm; Rare-class F1 tăng từ 41.9 lên 46.4.

[Chỉ cột G4]
S4 dùng EMA và logit de-bias, thêm 4.1 điểm; Exact Match tăng từ 46.1 lên 50.1.

[Chỉ khung Giới hạn]
Giới hạn còn lại: Twitter-RoBERTa 90M vẫn cao hơn ở Micro-F1, hơn 0.21 điểm, và ở Exact Match, hơn 1.25 điểm. Tweet từ hai nhãn trở lên vẫn khó, và 48% lỗi bỏ sót có xác suất dưới 0.1.

(có thể bỏ) Hướng tiếp theo là chạy nhiều seed, chọn cấu hình độc lập hoàn toàn với tập test, và khai thác quan hệ giữa các nhãn.

[Dừng một nhịp, nhìn khán giả]
Nếu chỉ nhớ một câu: bốn vấn đề của dữ liệu, bốn bước nhỏ, và một BERT-base 110 triệu tham số đi từ 46.7 lên 61.0 Macro-F1.

→ Nối sang slide 39: Bài trình bày của em đến đây là hết.
```

## Slide 39 · Cảm ơn  [~10s · cộng dồn 36:10]

```text
Em xin cảm ơn thầy cô, anh mentor và các bạn đã lắng nghe. Em rất mong nhận được câu hỏi và góp ý.

[Dừng, chờ câu hỏi]
```
