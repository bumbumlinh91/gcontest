# 📊 Báo Cáo Phân Tích Dữ Liệu Khách Hàng Non-IB (Y-Shape Pipeline)

Báo cáo này tổng hợp các kết quả tự động từ hệ thống Pipeline 5 bước (Data Prep → EDA → GMM Clustering → Profiling → Anomaly Detection), sau khi đã tích hợp thành công cấu trúc phân nhánh Y-Shape với dòng tiền nội bộ/ngoại bộ.

---

## 1. Kết Quả Phân Cụm (GMM Clustering)

Mô hình **Gaussian Mixture Model (GMM)** đã được chạy trên không gian 15 chiều (đã khử Outlier và Log-transform). 

- **Số cụm tối ưu (K):** `8` (Được lựa chọn dựa trên Silhouette Score cao nhất)
- **Silhouette Score:** `0.6920` (Mức độ phân tách cụm khá tốt)
- **Độ ổn định (Bootstrap ARI):** `0.992` (Cụm cực kỳ ổn định)
- **Các biến phân cụm chính:** Bao gồm các biến về nhân khẩu học, số dư, dư nợ, số lượng giao dịch, và đặc biệt là **External_Outflow_Amount**, **Internal_Engagement_Amount**.

### Danh Sách Chân Dung Khách Hàng (Personas)

> [!TIP]
> Thuật toán GMM phân tách thành đúng 8 Cụm (Cluster) đánh số từ **Cụm 0 đến Cụm 7**. Nhóm Khách hàng Ngủ đông không được đưa vào GMM mà tách riêng từ bước Data Prep. Việc đưa biến External Outflow vào đã giúp GMM phân tách cực kỳ sắc bén nhóm Khách hàng gửi tiền lớn thành 2 tệp: "Trung thành" và "Rủi ro chảy máu".

**A. TẬP KHÁCH HÀNG KHÔNG HOẠT ĐỘNG (LOẠI KHỎI GMM)**

1. **Tập Khách Hàng Ngủ Đông (Dormant)**
   - **Đặc điểm:** Không có số dư, không có giao dịch. Giá trị vòng đời (CLV) hiện tại bằng 0.
   - **Kênh tiếp cận:** Sử dụng luồng tự động (Auto-flow) chi phí cực thấp: Zalo ZNS hoặc Email Marketing. (Tuyệt đối không dùng Telesale để tránh lãng phí chi phí nhân sự đắt đỏ).
   - **Đề xuất / Hành động:** Nếu khách hàng không tương tác sau 3 tháng, tiến hành khóa tài khoản (Offboard) để tiết kiệm chi phí bảo trì Core Banking (Maintenance cost).

**B. 8 CỤM KHÁCH HÀNG ACTIVE (K=8, TỪ CỤM 0 ĐẾN CỤM 7)**

2. **Cụm 2 & Cụm 5 — Trung thành tuyệt đối (Loyal High-Value Saver)**
   - **Đặc điểm:** Độ tuổi cao (> 45), số dư tiền gửi cực kỳ lớn, và đặc biệt là dòng tiền chuyển ra ngoài (External Outflow) **rất thấp**. Chứng tỏ mức độ trung thành cực kỳ cao.
   - **Đề xuất:** Bán chéo (Cross-sell) các sản phẩm dài hạn mang lại CASA/Fee cao như Bảo hiểm liên kết đầu tư (Bancassurance), Chứng chỉ tiền gửi (CD).
   - **Chiến lược số:** Đánh vào tâm lý bảo mật ("Quản lý sổ tiết kiệm trên điện thoại, bảo mật sinh trắc học").

3. **Cụm 3 & Cụm 6 — Rủi ro chảy máu (Flight-Risk High-Value Saver)**
   - **Đặc điểm:** Tuổi cao, tiền gửi cao, nhưng **đang chuyển tiền đi ngân hàng khác** (External Outflow rất cao). Họ có dấu hiệu rút vốn dần sang đối thủ cạnh tranh để hưởng lãi suất/ưu đãi tốt hơn.
   - **Hành động ngay:** Đây là trạng thái báo động đỏ. Giám đốc quan hệ khách hàng (RM) phải gọi điện chăm sóc ngay lập tức thay vì nhắn tin tự động.
   - **Đề xuất:** Tặng gói lãi suất ưu đãi đặc quyền, nâng cấp thẻ tín dụng hoặc tặng voucher phòng chờ sân bay hạng thương gia để giữ chân.

4. **Cụm 0 & Cụm 7 — Khách Vay Giá Trị Cao (High-Value Heavy Borrower)**
   - **Đặc điểm:** Dư nợ cực lớn (trung bình > 200 - 300 triệu VND), giao dịch luân chuyển tiền mặt ra ngoài nhiều (nhằm mục đích kinh doanh hoặc thanh toán).
   - **Đề xuất:** Thẻ tín dụng hạn mức cao, Nâng hạng khách hàng VIP.
   - **Rủi ro:** Cần giám sát thu nhập trả nợ định kỳ để tránh rủi ro nợ xấu.

5. **Cụm 1 — Khách Hàng Truyền Thống (Basic Traditional)**
   - **Đặc điểm:** Chỉ sử dụng dịch vụ cơ bản, số dư duy trì ở mức trung bình - thấp, có độ tuổi đa dạng.
   - **Đề xuất:** Thẻ tín dụng hạn mức cơ bản, Tiết kiệm tích lũy định kỳ.
   - **Chiến lược số:** Chương trình Referral (Giới thiệu bạn bè), Gamification, Miễn phí chuyển tiền.

6. **Cụm 4 — Khách Tiết Kiệm Trẻ (Young High-Value Saver)**
   - **Đặc điểm:** Dư Tiền gửi cao nhưng độ tuổi trẻ hơn nhóm Senior (Cụm 2,3,5,6).

---

## 2. Phát Hiện Bất Thường (Anomaly Detection)

Mô hình **Isolation Forest** kết hợp với **Local Outlier Factor (LOF)** và **Rule-based Flags** đã quét toàn bộ tệp khách hàng Active để tìm ra các hành vi tài chính rủi ro.

### Tổng Quan Rủi Ro
- **High Risk Anomalies (Rủi ro cao):** `411` khách hàng (bị đánh dấu bởi nhiều tiêu chí/model cùng lúc).
- **Medium Risk Anomalies (Rủi ro vừa):** `1,921` khách hàng.
- **Low Risk Anomalies (Rủi ro thấp):** `14,880` khách hàng.

### Cảnh Báo Đỏ: Top Khách Hàng Rủi Risk Nhất

> [!WARNING]
> Dưới đây là các khách hàng có **Risk Score cực đại (= 3)**, bị phát hiện bởi cả AI và các quy tắc cứng. Khối Quản trị Rủi ro (Risk Management) cần review ngay lập tức.

* **Khách hàng `#531711`**: 
  - **Lý do:** Số dư TKTT giảm mạnh (-14.6 triệu/tháng) nhưng dư nợ vay lại tăng đột biến (+52.6 triệu/tháng). Dư nợ hiện tại (1.27 tỷ) vượt xa tổng tiền gửi (Net Worth âm 1.18 tỷ). Biến động dòng tiền cực lớn.
* **Khách hàng `#827599`**: 
  - **Lý do:** Tương tự, dư nợ rất khủng (2.58 tỷ) với 4 khoản vay đồng thời. Trong khi đó tài khoản thanh toán sụt giảm số dư liên tục (-6.9 triệu/tháng). Nguy cơ vỡ nợ cao.
* **Khách hàng `#832013`**: 
  - **Lý do:** Độ biến động (Standard Deviation) trên tài khoản thanh toán lên tới 439 triệu VND. Dấu hiệu của việc sử dụng tài khoản cá nhân để luân chuyển dòng tiền lớn (Pass-through account / Rửa tiền).

---

## 3. Tổng Kết Kiến Trúc Dữ Liệu (Y-Shape Pipeline)

> [!IMPORTANT]
> **Đánh giá tính đồng nhất:** 
> 1. Tính trọn vẹn: Master Prep (Capping 1-99% & Median Imputation) đã được áp dụng thống nhất từ Notebook 1 đến Notebook 5.
> 2. Tính đặc thù: Việc bóc tách dòng tiền **External Outflow** và **Internal Engagement** đã hoạt động chính xác. Nhờ đó, GMM đã phân tách thành công Cụm "Trung thành" (Dòng tiền ra thấp) và Cụm "Chảy máu" (Dòng tiền ra cao) — một Insight mang tính chiến lược cho ngân hàng.
> 3. Pipeline đã hoàn toàn tự động hóa. Khi có Data mới, chỉ cần ấn "Run All" từ Notebook 1 tới 5 là ra được bảng Insight này.
