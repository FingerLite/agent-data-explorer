from langchain_core.tools import tool
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from config import Config


@tool
def get_data_summary(path):
    """返回数据统计摘要"""
    df = pd.read_csv(path)
    return df.describe().to_string()


@tool
def fill_missing_with_mean(path):
    """用均值填充缺失值"""
    df = pd.read_csv(path)
    numeric_cols = df.select_dtypes(include='number').columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    df.to_csv(path, index=False)
    return "Missing values filled with mean."


@tool
def plot_scatter_by_survival(path: str, columns: list[str], target: str) -> str:
    """
    绘制散点图：以指定列（2-3列）为坐标轴，按 `target` 值着色。
    - 2D：保存为 plot.png
    - 3D：保存为可交互的 plot.html（Plotly）
    """
    df = pd.read_csv(path)

    if target not in df.columns:
        return f"Dataset must contain {target} column for coloring."

    for col in columns:
        if col not in df.columns:
            return f"Column '{col}' does not exist."

    n = len(columns)
    if n < 2:
        return "At least two column must be specified."
    if n > 3:
        return "Maximum 3 feature columns supported."

    try:
        if n == 2:
            x, y = columns
            plt.figure(figsize=(8, 6))
            pos = df[df[target] == 1]
            neg = df[df[target] == 0]
            plt.scatter(pos[x], pos[y], c='green', label=f'{target}', alpha=0.6)
            plt.scatter(neg[x], neg[y], c='red', label=f'Not {target}', alpha=0.6)
            plt.xlabel(x)
            plt.ylabel(y)
            plt.legend()
            plt.title(f"2D Scatter by {target} ({x}, {y})")
            plt.savefig(Config['png_output'])
            plt.close()
            return "Chart saved as plot.png"

        elif n == 3:
            # Use Plotly for interactive 3D
            x, y, z = columns
            fig = go.Figure()
            # Survived = 1
            fig.add_trace(go.Scatter3d(
                x=df[df[target] == 1][x],
                y=df[df[target] == 1][y],
                z=df[df[target] == 1][z],
                mode='markers',
                marker=dict(color='green', size=4, opacity=0.6),
                name=target
            ))
            # Survived = 0
            fig.add_trace(go.Scatter3d(
                x=df[df[target] == 0][x],
                y=df[df[target] == 0][y],
                z=df[df[target] == 0][z],
                mode='markers',
                marker=dict(color='red', size=4, opacity=0.6),
                name=f'Not {target}'
            ))
            fig.update_layout(
                title=f"3D Scatter by {target} ({x}, {y}, {z})",
                scene=dict(xaxis_title=x, yaxis_title=y, zaxis_title=z)
            )
            fig.write_html(Config['html_output'])
            return "Interactive 3D chart saved as plot.html"
    except Exception as e:
        return f"Plotting error: {str(e)}"


@tool
def train_and_predict(path, target: str) -> str:
    """用 sklearn 训练模型并预测（示例：Survived）"""
    df = pd.read_csv(path)
    # 简化：只用数值列
    X = df.select_dtypes(include='number').drop(columns=[target], errors='ignore')
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    model = RandomForestClassifier().fit(X_train, y_train)
    score = model.score(X_test, y_test)
    return f"Model training complete. Accuracy: {score: .2f}"
