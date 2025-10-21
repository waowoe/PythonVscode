import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os  # 新增：用于文件存在检查
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from typing import Tuple, List, Dict

# 修复中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def load_housing_data() -> Tuple[pd.DataFrame, pd.Series]:
    housing = fetch_openml(name="boston", version=1, as_frame=True)
    X, y = housing.data, housing.target
    print("=== 数据集基本信息 ===")
    print(f"特征数：{X.shape[1]}，样本数：{X.shape[0]}")
    print(f"房价范围：{y.min():.2f} ~ {y.max():.2f}（千美元）")
    print("\n=== 前5条数据 ===")
    print(pd.concat([X, y], axis=1).head())
    print("\n=== 缺失值统计 ===")
    missing = X.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "无缺失值")
    return X, y


def split_dataset(X: pd.DataFrame, y: pd.Series, test_size=0.15, dev_size=0.15, random_state=42) -> Tuple[
    np.ndarray, ...]:
    X_train_dev, X_test, y_train_dev, y_test = train_test_split(
        X.values, y.values, test_size=test_size, random_state=random_state, shuffle=True
    )
    X_train, X_dev, y_train, y_dev = train_test_split(
        X_train_dev, y_train_dev, test_size=dev_size / (1 - test_size), random_state=random_state, shuffle=True
    )
    print(f"\n数据集划分：训练集{X_train.shape[0]}、验证集{X_dev.shape[0]}、测试集{X_test.shape[0]}样本")
    return X_train, X_dev, X_test, y_train, y_dev, y_test


def handle_missing_values(X_train: np.ndarray, X_dev: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, ...]:
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_dev_imp = imputer.transform(X_dev)
    X_test_imp = imputer.transform(X_test)
    print(f"\n缺失值处理完成：训练集{X_train_imp.shape}，验证集{X_dev_imp.shape}，测试集{X_test_imp.shape}")
    return X_train_imp, X_dev_imp, X_test_imp


def plot_boxplot(data: pd.Series, title: str, save_path="boxplot.png") -> None:
    plt.figure(figsize=(8, 4))
    plt.boxplot(data, vert=False, patch_artist=True, boxprops=dict(facecolor="lightblue"))
    plt.title(title, fontsize=12)
    plt.grid(axis="x", alpha=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"箱线图已保存至：{save_path}")


def handle_outliers(X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    Q1_y, Q3_y = np.percentile(y, 25), np.percentile(y, 75)
    IQR_y = Q3_y - Q1_y
    y_mask = (y >= Q1_y - 2.0 * IQR_y) & (y <= Q3_y + 2.0 * IQR_y)
    print(f"\n目标变量MEDV异常值：{len(y) - y_mask.sum()} / {len(y)}")

    X_mask = np.ones(len(X), dtype=bool)
    for i, feat in enumerate(feature_names):
        Q1, Q3 = np.percentile(X[:, i], 25), np.percentile(X[:, i], 75)
        IQR = Q3 - Q1
        x_mask = (X[:, i] >= Q1 - 2.0 * IQR) & (X[:, i] <= Q3 + 2.0 * IQR)
        X_mask &= x_mask
        print(f"特征{feat}异常值：{len(X) - x_mask.sum()}")

    final_mask = X_mask & y_mask
    print(f"异常值处理后：{len(X[final_mask])}/{len(X)}样本保留")
    plot_boxplot(pd.Series(y, name="MEDV"), title="处理前：房屋价格箱线图", save_path="y_boxplot_before.png")
    return X[final_mask], y[final_mask]


def normalize_features(X_train: np.ndarray, X_dev: np.ndarray, X_test: np.ndarray) -> Tuple[
    np.ndarray, ..., StandardScaler]:
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train)
    X_dev_norm = scaler.transform(X_dev)
    X_test_norm = scaler.transform(X_test)
    print(f"\n归一化后：训练集均值{X_train_norm.mean(axis=0).round(4)}，方差{X_train_norm.var(axis=0).round(4)}")
    return X_train_norm, X_dev_norm, X_test_norm, scaler


class LinearRegression:
    def __init__(self, feature_dim: int, l2_lambda: float = 0.0):
        self.theta0 = 0.0  # 截距
        self.theta = np.zeros(feature_dim)  # 特征系数
        self.feature_dim = feature_dim
        self.l2_lambda = l2_lambda  # L2正则化强度（λ）

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.theta0 + np.dot(x, self.theta) if x.ndim == 2 else self.theta0 + np.dot(self.theta, x)

    def compute_gradient(self, x: np.ndarray, y_true: float, y_pred: float) -> Tuple[float, np.ndarray]:
        error = y_pred - y_true
        d_theta0 = 2 * error  # 截距梯度（无正则化）
        # 特征系数梯度 = MSE梯度 + L2正则化梯度（λ·θ）
        d_theta = 2 * error * x + self.l2_lambda * self.theta
        return d_theta0, d_theta

    def update_params(self, d_theta0: float, d_theta: np.ndarray, lr: float) -> None:
        self.theta0 -= lr * d_theta0
        self.theta -= lr * d_theta


class SGDOptimizer:
    def __init__(self, model: LinearRegression, learning_rate: float = 0.001):
        self.model = model
        self.lr = learning_rate

    def step(self, x: np.ndarray, y_true: float) -> float:
        y_pred = self.model.forward(x)
        mse_loss = (y_pred - y_true) ** 2
        d_theta0, d_theta = self.model.compute_gradient(x, y_true, y_pred)
        self.model.update_params(d_theta0, d_theta, self.lr)
        return mse_loss


class Runner:
    def __init__(self, model: LinearRegression, optimizer: SGDOptimizer, metric_fn):
        self.model = model
        self.optimizer = optimizer
        self.metric_fn = metric_fn
        self.best_val_metric = float("inf")
        self.best_epoch = 0  # 记录最佳验证损失对应的轮次（关键：用于动态生成文件名）

    def train_epoch(self, X_train: np.ndarray, y_train: np.ndarray) -> float:
        total_loss = 0.0
        shuffle_idx = np.random.permutation(len(X_train))
        for x, y in zip(X_train[shuffle_idx], y_train[shuffle_idx]):
            total_loss += self.optimizer.step(x, y)
        return total_loss / len(X_train)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> float:
        y_pred = self.model.forward(X)
        return self.metric_fn(y_true, y_pred)

    def train(self, X_train: np.ndarray, y_train: np.ndarray, X_dev: np.ndarray, y_dev: np.ndarray, epochs: int = 50) -> \
    List[Tuple[float, float]]:
        loss_history = []
        print(f"\n开始训练（共{epochs}轮，λ={self.model.l2_lambda}）：")
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(X_train, y_train)
            val_loss = self.evaluate(X_dev, y_dev)
            loss_history.append((train_loss, val_loss))
            # 记录最佳模型（验证损失最低）
            if val_loss < self.best_val_metric:
                self.best_val_metric = val_loss
                self.best_epoch = epoch  # 更新最佳轮次
                self.save_model(f"best_model_epoch{epoch}_l2={self.model.l2_lambda}.npy")
                print(f"第{epoch:2d}轮：训练损失{train_loss:.4f}，验证损失{val_loss:.4f} → 保存最佳模型")
            else:
                print(f"第{epoch:2d}轮：训练损失{train_loss:.4f}，验证损失{val_loss:.4f}")
        return loss_history

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.forward(X)

    def save_model(self, save_path: str) -> None:
        model_params = {
            "theta0": self.model.theta0,
            "theta": self.model.theta,
            "feature_dim": self.model.feature_dim,
            "l2_lambda": self.model.l2_lambda
        }
        np.save(save_path, model_params)

    def load_model(self, load_path: str) -> bool:
        """修改：返回布尔值表示加载是否成功，方便错误处理"""
        try:
            model_params = np.load(load_path, allow_pickle=True).item()
            if model_params["feature_dim"] != self.model.feature_dim:
                print(f"❌ 加载失败：特征数不匹配（模型{model_params['feature_dim']} vs 当前{self.model.feature_dim}）")
                return False
            self.model.theta0 = model_params["theta0"]
            self.model.theta = model_params["theta"]
            self.model.l2_lambda = model_params["l2_lambda"]
            print(f"✅ 加载模型成功：{load_path}（截距θ₀={self.model.theta0:.4f}，λ={self.model.l2_lambda}）")
            return True
        except Exception as e:
            print(f"❌ 加载模型失败：{str(e)}")
            return False


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean((y_true - y_pred) ** 2)


def plot_lambda_comparison(lambda_loss: Dict[float, float], save_path="lambda_comparison.png") -> float:
    sorted_lambdas = sorted(lambda_loss.keys())
    sorted_losses = [lambda_loss[λ] for λ in sorted_lambdas]
    best_lambda = min(lambda_loss, key=lambda_loss.get)
    best_loss = lambda_loss[best_lambda]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(
        [str(λ) for λ in sorted_lambdas],
        sorted_losses,
        color=["red" if λ == best_lambda else "lightblue" for λ in sorted_lambdas]
    )
    for bar, loss in zip(bars, sorted_losses):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                 f"{loss:.2f}", ha="center", va="bottom", fontsize=10)
    plt.xlabel("L2正则化强度（λ）", fontsize=12)
    plt.ylabel("验证集MSE损失（越低越好）", fontsize=12)
    plt.title(f"不同λ的验证损失对比\n（最优λ={best_lambda}，对应损失={best_loss:.2f}）", fontsize=14, pad=20)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n📈 不同λ验证损失图已保存：{save_path}")
    return best_lambda


def plot_best_vs_no_lambda(loss_no_lambda: List[Tuple[float, float]],
                           loss_best_lambda: List[Tuple[float, float]],
                           best_lambda: float,
                           save_path="best_vs_no_lambda_loss.png") -> None:
    epochs_no = len(loss_no_lambda)
    epochs_best = len(loss_best_lambda)
    train_no, val_no = zip(*loss_no_lambda)
    train_best, val_best = zip(*loss_best_lambda)

    plt.figure(figsize=(12, 6))
    plt.plot(range(1, epochs_no + 1), train_no, label="无L2-训练损失", color="blue", linewidth=2, linestyle="-")
    plt.plot(range(1, epochs_no + 1), val_no, label="无L2-验证损失", color="blue", linewidth=2, linestyle="--")
    plt.plot(range(1, epochs_best + 1), train_best, label=f"最优L2(λ={best_lambda})-训练损失", color="red", linewidth=2,
             linestyle="-")
    plt.plot(range(1, epochs_best + 1), val_best, label=f"最优L2(λ={best_lambda})-验证损失", color="red", linewidth=2,
             linestyle="--")
    plt.xlabel("训练轮次（Epoch）", fontsize=12)
    plt.ylabel("MSE损失", fontsize=12)
    plt.title("无L2正则化 vs 最优L2正则化 损失曲线对比", fontsize=14, pad=20)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📈 损失曲线对比图已保存：{save_path}")


# -------------------------- 新增：绘制“训练+测试”损失曲线 --------------------------
def plot_train_test_loss(
        loss_history: List[Tuple[float, float]],  # (训练损失, 验证损失) 历史
        test_loss: float,  # 测试集最终损失（单个值）
        title: str,  # 图表标题（标注模型类型）
        save_path: str  # 保存路径
) -> None:
    """绘制单模型的“训练损失变化 + 测试损失基准”曲线，直观观察泛化表现"""
    epochs = len(loss_history)
    train_losses = [h[0] for h in loss_history]  # 提取每轮训练损失
    val_losses = [h[1] for h in loss_history]  # 提取每轮验证损失（可选显示）

    plt.figure(figsize=(12, 6))
    # 1. 绘制训练损失曲线（蓝色实线，核心趋势）
    plt.plot(range(1, epochs + 1), train_losses,
             label="训练损失", color="#1E88E5", linewidth=2.5, marker="o", markersize=4)
    # 2. 绘制验证损失曲线（蓝色虚线，辅助观察过拟合）
    plt.plot(range(1, epochs + 1), val_losses,
             label="验证损失", color="#1E88E5", linewidth=2, linestyle="--", marker="s", markersize=3)
    # 3. 绘制测试损失（橙色水平线，基准值，因测试集只评估一次）
    plt.axhline(y=test_loss, color="#FFA000", linewidth=2.5, linestyle="-.",
                label=f"测试损失（最终）: {test_loss:.4f}")

    # 图表标注优化
    plt.xlabel("训练轮次（Epoch）", fontsize=12)
    plt.ylabel("MSE 损失值", fontsize=12)
    plt.title(title, fontsize=14, pad=20)
    plt.legend(fontsize=11, loc="upper right")  # 图例放右上角，避免遮挡曲线
    plt.grid(alpha=0.3)  # 浅色网格，不干扰曲线
    plt.tight_layout()  # 自动调整布局，防止标签截断
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📈 {title} 曲线已保存：{save_path}")


def print_coef_comparison(runner_no_l2, runner_best_l2, feature_names: List[str]) -> None:
    """独立函数：打印特征系数对比（避免类内依赖）"""
    print("\n" + "=" * 80)
    print("📊 特征系数对比（无L2正则化 vs 最优L2正则化）")
    print("=" * 80)
    print(f"{'特征名':<15} {'无L2系数':<18} {'最优L2系数':<18} {'压缩比例':<12} {'影响方向':<10}")
    print("-" * 80)
    total_ratio = 0.0
    valid_feats = 0
    for i, feat in enumerate(feature_names):
        coef_no = runner_no_l2.model.theta[i]
        coef_best = runner_best_l2.model.theta[i]
        if coef_no != 0:
            ratio = abs(coef_best / coef_no)
            total_ratio += ratio
            valid_feats += 1
        else:
            ratio = float('inf')
        direction = "正相关" if coef_no > 0 else "负相关" if coef_no < 0 else "无影响"
        print(f"{feat:<15} {coef_no:>18.4f} {coef_best:>18.4f} {ratio:>12.4f} {direction:<10}")
    print("-" * 80)
    print(
        f"{'截距θ₀':<15} {runner_no_l2.model.theta0:>18.4f} {runner_best_l2.model.theta0:>18.4f} {'-':<12} {'基准值':<10}")
    if valid_feats > 0:
        avg_ratio = total_ratio / valid_feats
        print(f"{'平均压缩比例':<15} {'-':>18} {'-':>18} {avg_ratio:>12.4f} {'-':<10}")
        print(f"\n💡 结论：最优L2正则化将特征系数平均压缩至原来的{avg_ratio:.2%}，有效抑制过拟合")
    print("=" * 80 + "\n")


def predict_new_house(runner: Runner, scaler: StandardScaler, feature_names: List[str], title: str) -> None:
    new_house = np.array([
        0.03, 30.0, 5.0, 1.0, 0.5, 6.5, 50.0, 4.0, 5.0, 300.0, 15.0, 390.0, 10.0
    ])
    new_house_norm = scaler.transform(new_house.reshape(1, -1))
    pred = runner.predict(new_house_norm)[0]
    print(f"\n🏠 {title} - 新房屋预测结果")
    print("-" * 50)
    for feat, val in zip(feature_names, new_house):
        print(f"  {feat:<10}: {val:>8.2f}")
    print("-" * 50)
    print(f"  预测房价：{pred:>8.2f} 千美元 → 约 {pred * 1000:>8.0f} 美元")
    print("-" * 50)


# -------------------------- 主程序：自动搜索最优L2正则化强度 --------------------------
if __name__ == "__main__":
    # 1. 数据加载与预处理
    X, y = load_housing_data()
    X_train, X_dev, X_test, y_train, y_dev, y_test = split_dataset(X, y)
    X_train_imp, X_dev_imp, X_test_imp = handle_missing_values(X_train, X_dev, X_test)
    feature_names = X.columns.tolist()
    X_train_clean, y_train_clean = handle_outliers(X_train_imp, y_train, feature_names)
    X_dev_clean, y_dev_clean = handle_outliers(X_dev_imp, y_dev, feature_names)
    X_test_clean, y_test_clean = handle_outliers(X_test_imp, y_test, feature_names)
    X_train_norm, X_dev_norm, X_test_norm, scaler = normalize_features(X_train_clean, X_dev_clean, X_test_clean)

    # 2. 搜索最优正则化强度
    lambda_candidates = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
    lambda_loss_dict = {}
    lambda_loss_history = {}
    print("\n" + "=" * 80)
    print("🔍 开始搜索最优L2正则化强度（λ）")
    print("=" * 80)

    for lambda_val in lambda_candidates:
        print(f"\n📌 正在训练 λ={lambda_val} 的模型")
        model = LinearRegression(feature_dim=X_train_norm.shape[1], l2_lambda=lambda_val)
        optimizer = SGDOptimizer(model=model, learning_rate=0.001)
        runner = Runner(model=model, optimizer=optimizer, metric_fn=mean_squared_error)
        loss_history = runner.train(
            X_train=X_train_norm, y_train=y_train_clean,
            X_dev=X_dev_norm, y_dev=y_dev_clean,
            epochs=50
        )
        lambda_loss_dict[lambda_val] = runner.best_val_metric
        lambda_loss_history[lambda_val] = loss_history
        print(f"✅ λ={lambda_val} 训练完成，最小验证损失={runner.best_val_metric:.4f}（第{runner.best_epoch}轮）")

    # 3. 确定最优λ并可视化
    best_lambda = plot_lambda_comparison(lambda_loss_dict)
    print(f"\n🎉 最优L2正则化强度搜索完成！最优λ={best_lambda}，对应最小验证损失={lambda_loss_dict[best_lambda]:.4f}")

    # 4. 加载无L2模型（动态生成文件名）
    print("\n" + "=" * 80)
    print("📥 加载无L2正则化模型")
    print("=" * 80)
    model_no_l2 = LinearRegression(feature_dim=X_train_norm.shape[1], l2_lambda=0.0)
    optimizer_no_l2 = SGDOptimizer(model=model_no_l2, learning_rate=0.001)
    runner_no_l2 = Runner(model=model_no_l2, optimizer=optimizer_no_l2, metric_fn=mean_squared_error)
    loss_no_l2 = runner_no_l2.train(
        X_train=X_train_norm, y_train=y_train_clean,
        X_dev=X_dev_norm, y_dev=y_dev_clean,
        epochs=50
    )
    # 动态生成无L2模型路径（使用训练时记录的best_epoch）
    no_l2_model_path = f"best_model_epoch{runner_no_l2.best_epoch}_l2=0.0.npy"
    # 检查文件是否存在
    if not os.path.exists(no_l2_model_path):
        print(f"❌ 错误：无L2模型文件 {no_l2_model_path} 不存在！")
        print(f"   可能原因：训练过程中未生成该文件，请检查训练日志")
    else:
        runner_no_l2.load_model(no_l2_model_path)

    # 5. 加载最优L2模型（动态生成文件名）
    print("\n" + "=" * 80)
    print(f"📥 加载最优L2正则化模型（λ={best_lambda}）")
    print("=" * 80)
    model_best_l2 = LinearRegression(feature_dim=X_train_norm.shape[1], l2_lambda=best_lambda)
    optimizer_best_l2 = SGDOptimizer(model=model_best_l2, learning_rate=0.001)
    runner_best_l2 = Runner(model=model_best_l2, optimizer=optimizer_best_l2, metric_fn=mean_squared_error)
    loss_best_l2 = runner_best_l2.train(
        X_train=X_train_norm, y_train=y_train_clean,
        X_dev=X_dev_norm, y_dev=y_dev_clean,
        epochs=50
    )
    best_l2_model_path = f"best_model_epoch{runner_best_l2.best_epoch}_l2={best_lambda}.npy"
    if not os.path.exists(best_l2_model_path):
        print(f"❌ 错误：最优L2模型文件 {best_l2_model_path} 不存在！")
    else:
        runner_best_l2.load_model(best_l2_model_path)

    # 6. 绘制损失曲线对比（仅当两个模型都加载成功时）
    if os.path.exists(no_l2_model_path) and os.path.exists(best_l2_model_path):
        # 原有：无L2 vs 最优L2 对比曲线
        plot_best_vs_no_lambda(
            loss_no_lambda=loss_no_l2,
            loss_best_lambda=loss_best_l2,
            best_lambda=best_lambda
        )

        # -------------------------- 新增：输出两个模型的“训练+测试”损失曲线 --------------------------
        # 6.1 计算测试损失（已在后续评估步骤中计算，此处提前获取）
        test_mse_no = runner_no_l2.evaluate(X_test_norm, y_test_clean)
        test_mse_best = runner_best_l2.evaluate(X_test_norm, y_test_clean)

        # 6.2 绘制“无L2正则化”的训练+测试损失曲线
        plot_train_test_loss(
            loss_history=loss_no_l2,
            test_loss=test_mse_no,
            title="无L2正则化模型：训练+验证+测试损失曲线",
            save_path="no_l2_train_test_loss.png"
        )

        # 6.3 绘制“最优L2正则化”的训练+测试损失曲线
        plot_train_test_loss(
            loss_history=loss_best_l2,
            test_loss=test_mse_best,
            title=f"最优L2正则化模型（λ={best_lambda}）：训练+验证+测试损失曲线",
            save_path=f"best_l2_{best_lambda}_train_test_loss.png"
        )

        # 7. 打印系数对比
        print_coef_comparison(runner_no_l2, runner_best_l2, feature_names)

        # 8. 测试集评估
        print("\n" + "=" * 80)
        print("📊 测试集泛化能力评估（MSE越低越好）")
        print("=" * 80)
        print(f"无L2正则化：测试MSE={test_mse_no:.4f}，测试RMSE={np.sqrt(test_mse_no):.2f} 千美元")
        print(f"最优L2正则化：测试MSE={test_mse_best:.4f}，测试RMSE={np.sqrt(test_mse_best):.2f} 千美元")
        mse_improve = (test_mse_no - test_mse_best) / test_mse_no * 100
        print(f"\n💡 优化效果：最优L2正则化使测试MSE降低 {mse_improve:.2f}%")
        print("=" * 80)

        # 9. 新样本预测
        predict_new_house(runner_no_l2, scaler, feature_names, title="无L2正则化模型")
        predict_new_house(runner_best_l2, scaler, feature_names, title=f"最优L2正则化模型（λ={best_lambda}）")