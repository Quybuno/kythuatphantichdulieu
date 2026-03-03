# KẾ HOẠCH BÀI TẬP LỚN – PHÂN TÍCH DỮ LIỆU

## Đề tài: Phân tích Phân bố xác suất và Xây dựng mô hình Đa hồi quy dự báo giá trị khách hàng

**Dataset:** Online Retail (UCI ML Repository)  
**Nguồn:** https://archive.ics.uci.edu/ml/datasets/Online+Retail  
**Định dạng:** Online Retail.xlsx (22.6 MB)

---

## 1. TỔNG QUAN DATASET ONLINE RETAIL

| Biến        | Kiểu      | Mô tả |
|------------|-----------|--------|
| InvoiceNo  | Categorical | Mã hóa đơn (bắt đầu bằng 'c' = hủy) |
| StockCode  | Categorical | Mã sản phẩm |
| Description| Categorical | Tên sản phẩm |
| Quantity   | Integer   | Số lượng mỗi dòng đơn |
| InvoiceDate| Datetime  | Ngày giờ giao dịch |
| UnitPrice  | Continuous| Đơn giá (GBP) |
| CustomerID | Categorical | Mã khách hàng |
| Country    | Categorical | Quốc gia khách hàng |

- **Số dòng:** ~541,909 giao dịch  
- **Thời gian:** 01/12/2010 – 09/12/2011  
- **Đơn vị tiền:** Sterling (GBP)

---

## 2. CẤU TRÚC THỰC HIỆN

### Giai đoạn 1: Chuẩn bị dữ liệu (Data Preparation)

1. **Tải và đọc dữ liệu**
   - Tải file từ UCI (zip) hoặc dùng link trực tiếp.
   - Đọc bằng `pandas` (ví dụ `pd.read_excel` hoặc CSV nếu đã chuyển).

2. **Làm sạch (Cleaning)**
   - Loại bỏ hoặc đánh dấu đơn hủy: `InvoiceNo` bắt đầu bằng `'c'`.
   - Xử lý missing: kiểm tra `CustomerID` (nếu dùng Retail II có missing).
   - Loại bỏ/kiểm tra bất thường: `Quantity <= 0`, `UnitPrice <= 0`.
   - Tạo biến phái sinh: **Revenue** = `Quantity * UnitPrice` cho mỗi dòng.

3. **Tạo dữ liệu mức khách hàng (Customer-level)**
   - Gộp theo `CustomerID` để có bảng 1 dòng/khách với các biến:
     - **Recency:** số ngày từ lần mua cuối đến ngày cuối trong dataset (hoặc đến “hiện tại”).
     - **Frequency:** số đơn hàng (số InvoiceNo duy nhất).
     - **Monetary:** tổng Revenue (giá trị khách hàng – biến mục tiêu cho hồi quy).
     - **AvgOrderValue:** Revenue trung bình mỗi đơn.
     - **TotalQuantity:** tổng Quantity.
   - Có thể thêm: số sản phẩm khác nhau (số StockCode), quốc gia (nếu giữ 1 country/khách).

---

### Giai đoạn 2: Phân tích phân bố xác suất (Probability Distribution Analysis)

**Mục tiêu:** Mô tả phân bố của các biến quan trọng và kiểm tra/ước lượng phân bố xác suất (normal, log-normal, exponential, v.v.).

#### 2.1 Biến cần phân tích phân bố

- **Mức giao dịch (transaction-level):**
  - **Quantity** – phân bố số lượng mua mỗi dòng.
  - **UnitPrice** – phân bố đơn giá.
  - **Revenue** (Quantity × UnitPrice) – phân bố doanh thu mỗi dòng.

- **Mức khách hàng (customer-level):**
  - **Monetary** (tổng doanh thu/khách) – biến mục tiêu cho hồi quy.
  - **Frequency** (số đơn/khách).
  - **Recency** (số ngày).

#### 2.2 Công việc cụ thể

1. **Thống kê mô tả**
   - Mean, median, std, min, max, skewness, kurtosis.
   - So sánh mean vs median để nhận diện lệch phải/trái.

2. **Trực quan hóa**
   - Histogram + đường mật độ (KDE).
   - Boxplot để thấy outlier và độ lệch.
   - Q-Q plot (Quantile-Quantile) so với phân bố chuẩn.

3. **Kiểm định phân bố**
   - **Normality:** Shapiro-Wilk hoặc D’Agostino-Pearson (cỡ mẫu nhỏ); với mẫu lớn có thể dùng Anderson-Darling hoặc chỉ dựa vào Q-Q plot và skewness/kurtosis.
   - **So sánh với phân bố khác:** Log-normal, Exponential (cho biến dương, lệch phải). Có thể dùng:
     - Ước lượng tham số (MLE) rồi vẽ PDF lý thuyết chồng lên histogram.
     - Goodness-of-fit: Kolmogorov-Smirnov hoặc Chi-square (nếu chia khoảng).

4. **Kết luận phân bố**
   - Biến nào gần chuẩn, biến nào nên log-transform để gần chuẩn (phục vụ hồi quy).
   - Ghi chú: Monetary, Frequency, Revenue thường lệch phải → có thể xét log(1+x) hoặc sqrt.

---

### Giai đoạn 3: Xây dựng mô hình Đa hồi quy dự báo giá trị khách hàng

**Biến mục tiêu (Y):** Giá trị khách hàng – khuyến nghị **Monetary** (tổng doanh thu theo CustomerID) hoặc **log(Monetary)** nếu phân bố lệch phải.

**Biến độc lập (X) gợi ý:**

- **Recency** – số ngày từ lần mua cuối.
- **Frequency** – số đơn hàng.
- **AvgOrderValue** – doanh thu trung bình mỗi đơn.
- **TotalQuantity** – tổng số lượng mua.
- **NumProducts** – số sản phẩm khác nhau đã mua (nếu tạo được).
- **Country** – biến categorical (one-hot hoặc gom nhóm quốc gia nếu quá nhiều).

#### 3.1 Chuẩn bị cho hồi quy

- Chia train/validation (hoặc train/test) theo tỷ lệ cố định (e.g. 80-20), có thể phân tầng theo khoảng Monetary nếu cần.
- Chuẩn hóa (scale) biến số nếu dùng hệ số để so sánh độ mạnh (StandardScaler).
- One-hot encoding cho biến categorical (e.g. Country).

#### 3.2 Mô hình Đa hồi quy tuyến tính

- Dạng: \( Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \ldots + \varepsilon \)
- Fit bằng OLS (statsmodels hoặc sklearn).
- Đánh giá:
  - R², R² điều chỉnh.
  - F-test ý nghĩa tổng thể mô hình.
  - t-test và p-value cho từng hệ số.
  - Khoảng tin cậy cho hệ số.

#### 3.3 Kiểm định giả định

1. **Tuyến tính:** Scatter Y vs từng X; residual vs fitted.
2. **Phần dư chuẩn:** Q-Q plot phần dư; Shapiro-Wilk trên residual (mẫu không quá lớn).
3. **Phương sai sai số đồng đều (homoscedasticity):** Residual vs fitted; Breusch-Pagan hoặc White test.
4. **Đa cộng tuyến:** VIF (Variance Inflation Factor) – VIF > 5 hoặc 10 cần xem xét loại bỏ hoặc gộp biến.
5. **Outlier/ảnh hưởng:** Cook’s distance, leverage; quyết định giữ/xóa hoặc robust regression nếu cần.

#### 3.4 Diễn giải và báo cáo

- Giải thích ý nghĩa hệ số (khi X tăng 1 đơn vị thì Y thay đổi trung bình bao nhiêu).
- Chọn mô hình cuối (có thể so sánh vài mô hình: chỉ Recency/Frequency/Monetary cơ bản vs thêm biến).
- Đánh giá dự báo: MAE, RMSE, MAPE trên tập test/validation.

---

## 3. KẾ HOẠCH FILE VÀ CÔNG CỤ

### Gợi ý cấu trúc thư mục

```
PhanTichDuLieu/
├── data/
│   └── Online Retail.xlsx   (hoặc .csv sau khi chuyển)
├── notebooks/ hoặc src/
│   ├── 01_data_loading_cleaning.py hoặc .ipynb
│   ├── 02_customer_aggregation.py
│   ├── 03_distribution_analysis.py
│   └── 04_regression_model.py
├── output/                  (hình, bảng, model)
├── PLAN_BAI_TAP_LON.md      (file này)
└── README.md
```

### Công cụ đề xuất

- **Python:** pandas, numpy, scipy.stats, matplotlib/seaborn, statsmodels, scikit-learn.
- **Phân bố & kiểm định:** `scipy.stats` (shapiro, normaltest, kstest, etc.).
- **Hồi quy:** `statsmodels.api.OLS` hoặc `sklearn.linear_model.LinearRegression` + `statsmodels` cho bảng t-test/VIF.

---

## 4. TIMELINE GỢI Ý

| Tuần / Giai đoạn | Nội dung |
|-------------------|----------|
| 1 | Tải data, làm sạch, tạo Revenue và bảng customer-level (Recency, Frequency, Monetary, AvgOrderValue, …). |
| 2 | Phân tích phân bố: mô tả, đồ thị, kiểm định chuẩn và phân bố khác; viết báo cáo phần phân bố. |
| 3 | Xây dựng mô hình đa hồi quy: chọn biến, fit, kiểm định giả định, đánh giá và diễn giải. |
| 4 | Hoàn thiện báo cáo, slide (nếu có thuyết trình), nộp bài và code. |

---

## 5. LƯU Ý KHI LÀM BÀI

- **Đơn hủy:** Nhất quán: loại bỏ hay giữ (nếu giữ thì có biến “cancelled”). Trong hầu hết bài giá trị khách hàng nên **loại** đơn hủy.
- **CustomerID trống:** Dataset gốc có thể có dòng không có CustomerID; với phân tích theo khách hàng cần **bỏ** các dòng này.
- **Monetary = 0:** Một số khách chỉ có đơn hủy hoặc trả hàng → có thể Monetary ≤ 0; quyết định có loại hay coi là “khách giá trị thấp”.
- **Log transform:** Nếu dùng `log(Monetary)` làm Y, khi giải thích hệ số cần nhớ là thay đổi % (xấp xỉ).

Bạn có thể bắt đầu bằng bước 1 (tải data + làm sạch + tạo bảng customer) rồi lần lượt làm phân bố và hồi quy theo plan trên. Nếu bạn gửi thêm yêu cầu của giáo viên (ví dụ bắt buộc kiểm định gì, form báo cáo), có thể điều chỉnh plan cho sát đề bài hơn.
