"""Logistic regression từ số 0, huấn luyện bằng Newton's method (chỉ dùng NumPy).

Logistic regression from scratch, trained with Newton's method (NumPy only).

Chạy / Run:
    python logistic_regression.py ds1_train.csv ds1_valid.csv
"""
import sys
import numpy as np


def load_csv(path):
    """Đọc file CSV có tiêu đề x_1, x_2, ..., y. Trả về X (có thêm cột 1 cho hệ số chặn) và y."""
    data = np.loadtxt(path, delimiter=',', skiprows=1)
    x, y = data[:, :-1], data[:, -1]
    x = np.hstack([np.ones((x.shape[0], 1)), x])   # cột số 1: hệ số chặn θ₀
    return x, y


class LogisticRegression:
    """p(y = 1 | x) = σ(θᵀx). Tìm θ cực tiểu loss J(θ) bằng Newton's method."""

    def __init__(self, eps=1e-5, max_iter=100, verbose=True):
        self.eps = eps              # dừng khi ‖θ_k − θ_{k−1}‖₁ < eps
        self.max_iter = max_iter
        self.verbose = verbose
        self.theta = None
        self.history = []           # (vòng, J, ‖∇J‖₁) để xem tốc độ hội tụ

    def sigmoid(self, u):
        return 1 / (1 + np.exp(-u))

    def fit(self, x, y):
        # Khởi tạo giá trị của theta = vector 0, xài np.zeros(d)
        n, d = x.shape
        self.theta = np.zeros(d)
        theta_old = self.theta

        iterations = 0

        # Trong vòng lặp
        while iterations == 0 or np.linalg.norm(self.theta - theta_old, ord=1) > self.eps:
            if iterations >= self.max_iter:
                break
            iterations = iterations + 1

            # Tính Hessian (H = (1/n) Σi σ(𝛉ᵀ𝐱i)[1-σ(𝛉ᵀ𝐱i)] 𝐱i𝐱iᵀ)
            H = np.zeros((d, d))
            # Loop qua các training sample:
            for x_i in x:
                z_i = np.dot(self.theta, x_i)
                s_i = self.sigmoid(z_i)
                Hi = s_i * (1 - s_i) * np.outer(x_i, x_i)
                H = H + Hi
            H = H / n

            # Tính Hessian nghịch đảo
            Hinv = np.linalg.inv(H)

            # Tính gradient (∇J(𝛉) = (-1/n)𝐗ᵀ(𝐲 - σ(𝐗𝛉)))
            gradient = (-1) * x.T @ (y - self.sigmoid(x @ self.theta)) / n

            # Tính Newton step = - Hinv ∇J(𝛉)
            newton_step = - Hinv @ gradient

            # Update theta: theta = theta + Newton step
            theta_old = self.theta
            self.theta = self.theta + newton_step

            # Hàm loss J: J(𝛉) = (-1/n) [𝐲ᵀlog[σ(𝐗𝛉)] + (𝟏-𝐲)ᵀlog[𝟏-σ(𝐗𝛉)]]
            # np.clip: máy làm tròn σ thành đúng 1.0 thì log(0) = -inf → NaN, nên kẹp lại một chút
            p = np.clip(self.sigmoid(x @ self.theta), 1e-15, 1 - 1e-15)
            J = (-1 / n) * (y.T @ np.log(p) + (np.ones(n) - y).T @ np.log(np.ones(n) - p))

            grad_norm = np.linalg.norm(gradient, ord=1)
            self.history.append((iterations, J, grad_norm))
            if self.verbose:
                print(f"vòng {iterations}: J = {J:.10f}, ‖∇J‖₁ = {grad_norm:.3e}")

        return self

    def predict(self, x):
        """Xác suất p(y = 1 | x) cho từng hàng của x."""
        return self.sigmoid(x @ self.theta)


def plot_boundary(x, y, theta, path):
    """Vẽ dữ liệu và đường phân chia θᵀx = 0 (chỗ p = 0.5)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(x[y == 1, 1], x[y == 1, 2], 'bx', label='y = 1')
    plt.plot(x[y == 0, 1], x[y == 0, 2], 'go', label='y = 0')
    x1 = np.linspace(x[:, 1].min(), x[:, 1].max(), 200)
    x2 = -(theta[0] + theta[1] * x1) / theta[2]     # θ₀ + θ₁x₁ + θ₂x₂ = 0
    plt.plot(x1, x2, 'r-', linewidth=2, label='θᵀx = 0')
    plt.ylim(x[:, 2].min() - 0.1, x[:, 2].max() + 0.1)
    plt.xlabel('x1'); plt.ylabel('x2'); plt.legend()
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    train_path, valid_path = sys.argv[1], sys.argv[2]
    x_train, y_train = load_csv(train_path)
    x_valid, y_valid = load_csv(valid_path)

    clf = LogisticRegression().fit(x_train, y_train)
    p_valid = clf.predict(x_valid)
    print(f"θ* = {clf.theta}")
    print(f"Độ chính xác trên tập kiểm tra: {np.mean((p_valid > 0.5) == y_valid):.2f}")
    plot_boundary(x_valid, y_valid, clf.theta, valid_path.replace('.csv', '_boundary.png'))
