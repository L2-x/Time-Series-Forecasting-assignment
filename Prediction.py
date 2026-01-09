import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# 设置绘图风格
plt.style.use('ggplot')

# ==========================================
# Part 1: Lorenz System 预测与绘图
# ==========================================
print("Generating Lorenz data...")

# 1. 生成 Lorenz 数据
def lorenz(t, xyz):
    x, y, z = xyz
    s, r, b = 10, 28, 8/3.
    return [s*(y-x), x*(r-z) - y, x*y - b*z]

a, b = 0, 40
t = np.linspace(a, b, 4000)
sol = solve_ivp(lorenz, [a, b], [1,1,1], t_eval=t)
data_lorenz = sol.y # (3, 4000)

# 2. 构建数据集 (Window=7)
def create_lorenz_dataset(data, window_size=7):
    x_vals = data[0]
    y_vals = data[1]
    z_vals = data[2]
    X, y = [], []
    for i in range(window_size, len(z_vals)):
        # Input: 过去 7 个时刻的 x 和 y
        feat_x = x_vals[i-window_size:i]
        feat_y = y_vals[i-window_size:i]
        features = np.concatenate([feat_x, feat_y])
        target = z_vals[i]
        X.append(features)
        y.append(target)
    return np.array(X), np.array(y)

window_lorenz = 7
X_lorenz, y_lorenz = create_lorenz_dataset(data_lorenz, window_lorenz)

# 划分训练集和测试集 (前3000点训练，后1000点测试)
split_idx = 3000 - window_lorenz
X_train_L, X_test_L = X_lorenz[:split_idx], X_lorenz[split_idx:]
y_train_L, y_test_L = y_lorenz[:split_idx], y_lorenz[split_idx:]

# 3. 训练模型
print("Training Lorenz model...")
model_lorenz = RandomForestRegressor(n_estimators=50, random_state=42)
model_lorenz.fit(X_train_L, y_train_L)
pred_test_L = model_lorenz.predict(X_test_L)

# 4. 绘制 Lorenz 结果 
plt.figure(figsize=(12, 5))
subset = 1000
# 对应的时间轴 (从 3000 开始)
time_axis = t[3000 : 3000+subset]
plt.plot(time_axis, y_test_L[:subset], label='True Z', color='black', linewidth=1.5)
plt.plot(time_axis, pred_test_L[:subset], label='Predicted Z', color='red', linestyle='--', linewidth=1.5)

plt.title("Lorenz System Prediction (Test Set Subset)")
plt.xlabel("Time")
plt.ylabel("Z Value")
plt.legend()
plt.tight_layout()
plt.savefig('lorenz_prediction.png')
print("Saved lorenz_prediction.png")

# ==========================================
# Part 2: 股票预测与绘图
# ==========================================
print("Processing Stock data...")

# 1. 加载数据
try:
    df = pd.read_csv('D:/Users/mpp/PycharmProjects/Python-Homework/Lorenz/price.csv', header=None)
    # 处理可能的格式问题
    if df.shape[1] == 1:
        df = df[0].str.split(',', expand=True).astype(float)
    if df.shape[0] == 7:
        df = df.T # 转置为 (时间, 股票)
except Exception as e:
    print(f"Error reading CSV: {e}")
    # 创建随机数据防止报错
    df = pd.DataFrame(np.random.rand(1000, 7) * 100)

stock_data = df.values # (N, 7)
TARGET_COL = 6 # 第7支股票
WINDOW_SIZE = 10 # 先前的10个时间步
HORIZON = 5 # 预测未来1个时间步

# 股票数据集构建辅助函数
def create_stock_data(data, input_cols, target_col, window=10, horizon=1):
    X, y = [], []
    for i in range(len(data) - window - horizon + 1):
        feat = data[i : i+window, input_cols].flatten()
        target = data[i + window + horizon - 1, target_col]
        X.append(feat)
        y.append(target)
    return np.array(X), np.array(y)

# 定义三个任务
tasks = [
    {"name": "Task A: Stocks 1-6 -> Stock 7", "inputs": list(range(6))},
    {"name": "Task B: Stock 7 -> Stock 7", "inputs": [6]},
    {"name": "Task C: All Stocks -> Stock 7", "inputs": list(range(7))}
]

plt.figure(figsize=(15, 12))

for i, task in enumerate(tasks):
    # 准备数据
    X_stock, y_stock = create_stock_data(stock_data, task["inputs"], TARGET_COL, WINDOW_SIZE, HORIZON)
    
    # 划分 (80% 训练, 20% 测试)
    split_n = int(len(X_stock) * 0.8)
    X_train_S, X_test_S = X_stock[:split_n], X_stock[split_n:]
    y_train_S, y_test_S = y_stock[:split_n], y_stock[split_n:]
    
    # 训练
    model_s = RandomForestRegressor(n_estimators=50, random_state=42)
    model_s.fit(X_train_S, y_train_S)
    pred_s = model_s.predict(X_test_S)
    
    # 绘图 (子图)
    plt.subplot(3, 1, i+1)
    plt.plot(y_test_S, label='True Price', color='blue', alpha=0.7)
    plt.plot(pred_s, label='Predicted Price', color='orange', linestyle='--', alpha=0.9)
    plt.title(task["name"])
    plt.xlabel("Time Steps (Test Set)")
    plt.ylabel("Price")
    plt.legend(loc='upper left')

plt.tight_layout()
plt.savefig(f'stock_prediction_{HORIZON}.png')
print(f"Saved stock_prediction_{HORIZON}.png")
