import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from matplotlib import font_manager

class CorrelationAnalyzer:
    def __init__(self, data_path, output_dir):
        self.data_path = data_path
        self.output_dir = output_dir
        
        # --- 核心修复：注册本地字体 ---
        current_dir = os.path.dirname(os.path.abspath(__file__))
        font_path = os.path.join(current_dir, '..', 'assets', 'fonts', 'arial.ttf')
        if os.path.exists(font_path):
            font_manager.fontManager.addfont(font_path)
            plt.rcParams['font.family'] = 'Arial'
        else:
            plt.rcParams['font.family'] = 'sans-serif'
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Liberation Sans', 'sans-serif']

    def analyze(self):
        data = pd.read_csv(self.data_path, header=0)
        corr_matrix = data.corr(method='pearson')

        plt.figure(figsize=(12, 10), dpi=300)
        cmap = 'coolwarm'

        heatmap = sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            center=0,
            square=True,
            linewidths=0.5,
            linecolor='black', 
            cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
            annot_kws={
                "size": 16, 
                "weight": "bold",  
                "color": "black"  
            }
        )

        plt.title('Pearson Correlation Matrix', fontsize=16, pad=20, weight='bold')
        plt.xlabel('Features', fontsize=14)
        plt.ylabel('Features', fontsize=14)

        plt.xticks(rotation=45, ha='right', fontsize=12)
        plt.yticks(rotation=0, fontsize=12)


        for spine in heatmap.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1)
            spine.set_color('black')

        plt.tight_layout()
        output_path = os.path.join(self.output_dir, "pearson_correlation_matrix.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()  # 如果在服务器运行，可能需要移除这行

        return corr_matrix