# Logistic regression từ số 0, huấn luyện bằng Newton's method

*Logistic regression from scratch with Newton's method, NumPy only.*

Đây là code mình tự viết khi tự học bài logistic regression, đi từ công thức tới code. Mình không dùng thư viện học máy nào. Mọi thứ trong `fit` (Hessian, gradient, bước Newton, điều kiện dừng) đều viết thẳng từ công thức toán, công thức được ghi lại trong chú thích ngay trên từng dòng code.

## Mô hình

$$p(y = 1 \mid x) = \sigma(\theta^\top x), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

Loss (negative log-likelihood trung bình):

$$J(\theta) = -\frac{1}{n} \sum_{i=1}^{n} \Big[ y^{(i)} \log \sigma(\theta^\top x^{(i)}) + (1 - y^{(i)}) \log\big(1 - \sigma(\theta^\top x^{(i)})\big) \Big]$$

Gradient và Hessian:

$$\nabla J(\theta) = -\frac{1}{n} X^\top \big(y - \sigma(X\theta)\big), \qquad H = \frac{1}{n} \sum_{i=1}^{n} \sigma(\theta^\top x^{(i)})\big(1 - \sigma(\theta^\top x^{(i)})\big)\, x^{(i)} x^{(i)\top}$$

Bước Newton: $\theta \leftarrow \theta - H^{-1} \nabla J(\theta)$. Bắt đầu từ $\theta = 0$, dừng khi $\lVert \theta_k - \theta_{k-1} \rVert_1 < 10^{-5}$.

## Kết quả

| Dữ liệu | Số vòng Newton | θ* | Độ chính xác (tập kiểm tra) |
|---|---|---|---|
| ds1 | 8 | [−2.40860, 1.03437, 0.24481] | 0.83 |
| ds2 | 6 | [−2.09729, 0.86658, 0.82840] | 0.86 |

**Kiểm chứng:** θ* trùng với scikit-learn (`LogisticRegression(C=np.inf, fit_intercept=False)`) tới 5 chữ số thập phân trên cả hai bộ dữ liệu.

### Newton hội tụ bậc hai, thấy tận mắt

Chuẩn gradient qua từng vòng (ds1):

| Vòng | J(θ) | ‖∇J‖₁ |
|---|---|---|
| 1 | 0.4675151 | 2.9 |
| 2 | 0.4295527 | 0.88 |
| 3 | 0.4101421 | 0.40 |
| 4 | 0.4059665 | 0.16 |
| 5 | 0.4057619 | 3.2 × 10⁻² |
| 6 | 0.4057613 | 1.7 × 10⁻³ |
| 7 | 0.4057613 | 4.9 × 10⁻⁶ |
| 8 | 0.4057613 | 3.9 × 10⁻¹¹ |

Gần nghiệm, mỗi vòng số chữ số 0 gần như **gấp đôi**: (1.7 × 10⁻³)² ≈ 3 × 10⁻⁶, rồi (4.9 × 10⁻⁶)² ≈ 2 × 10⁻¹¹. Đó là hội tụ bậc hai của Newton's method. Gradient descent sẽ cần hàng trăm vòng.

### Đường phân chia trên tập kiểm tra

| ds1 | ds2 |
|---|---|
| ![ds1](images/ds1_valid_boundary.png) | ![ds2](images/ds2_valid_boundary.png) |

Ở ds1, x₂ bị lệch rất mạnh (phần lớn điểm dồn sát 0), nên một đường thẳng chia chưa tốt. Biến đổi đặc trưng là bước tiếp theo.

## Mấy chỗ mình học được khi làm

- **NaN trong loss:** khi θ tốt lên, máy làm tròn σ(z) thành đúng 1.0, nên log(1 − 1) = log(0) = −∞, nhân với 0 ra NaN. Kẹp xác suất bằng `np.clip(p, 1e-15, 1 - 1e-15)`, thư viện thật cũng làm vậy.
- **Lỗi kích thước (3,) với (800,):** vector số 1 trong loss phải dài n (số mẫu), không phải d (số đặc trưng).
- Hessian tính bằng vòng lặp qua từng mẫu, viết đúng theo dấu Σ cho dễ hiểu. Dạng ma trận nhanh hơn là $H = \frac{1}{n} X^\top \mathrm{diag}\big(\sigma(1-\sigma)\big) X$.

## Ghi chú và video

- Ghi chú lý thuyết (tiếng Việt): [CS229 PS1](https://github.com/johntran-android/Learning-AI-From-Math/blob/main/cs229_stanford/ps1.md) · [Classification và logistic regression](https://github.com/johntran-android/Learning-AI-From-Math/blob/main/cs229_stanford/2_classification_and_logistic_regression.md)
- Video: [Newton's method cho logistic regression: từ công thức đến code NumPy (CS229)](https://youtu.be/TxZgQQbUmhA)

## Chạy

```bash
pip install numpy matplotlib
python logistic_regression.py ds1_train.csv ds1_valid.csv
```

File CSV có tiêu đề `x_1,x_2,y`. Repo không kèm dữ liệu.

## Nguồn

Bài toán và hai bộ dữ liệu lấy từ bài tập 1 môn **CS229 (Stanford)**. Mình tự học qua tài liệu công khai của khoá, không phải sinh viên Stanford. Repo không chép lại đề, code khung hay dữ liệu của khoá. Nếu bạn đang học CS229 có tính điểm, hãy tự làm trước khi xem code này.
