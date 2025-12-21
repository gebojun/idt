import os
import warnings
import argparse
import pandas as pd

# 屏蔽不必要的警告
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", module="sklearn")

from config.paths import PathConfig
from config.models_config import XGBConfig, CatBoostConfig, LightGBMConfig, RFConfig, MLRConfig, SVMConfig, \
    TabPFNConfig, ANNConfig
from utils.data_loader import DataLoader
from utils.preprocessing import Preprocessor
from utils.visualization import Visualizer
from models.xgb_model import XGBModel
from models.catboost_model import CatBoostModel
from models.lightgbm_model import LightGBMModel
from models.rf_model import RFModel
from models.mlr_model import MLRModel
from models.svm_model import SVMModel
from models.tabpfn_model import TabPFNModel
from models.ann_model import ANNModel
from analysis.correlation import CorrelationAnalyzer
from analysis.shap_analysis import SHAPAnalyzer

def main():
    """主函数 - 优化 SHAP 触发逻辑与 6 文件输出"""
    parser = argparse.ArgumentParser(description='点火延迟时间预测')
    
    # 模式选择
    parser.add_argument('mode', nargs='?', choices=['all'], help='输入 "all" 运行所有')
    
    # 独立模型开关
    parser.add_argument('--xgb', action='store_true')
    parser.add_argument('--catboost', action='store_true')
    parser.add_argument('--lightgbm', action='store_true')
    parser.add_argument('--rf', action='store_true')
    parser.add_argument('--mlr', action='store_true')
    parser.add_argument('--svm', action='store_true')
    parser.add_argument('--tabpfn', action='store_true')
    parser.add_argument('--ann', action='store_true')
    
    # 分析开关
    parser.add_argument('--shap', action='store_true')
    parser.add_argument('--correlation', action='store_true')

    args = parser.parse_args()

    # 模型配置映射表
    models_map = {
        'xgb': (XGBModel, XGBConfig, 'XGBoost'),
        'catboost': (CatBoostModel, CatBoostConfig, 'CatBoost'),
        'lightgbm': (LightGBMModel, LightGBMConfig, 'LightGBM'),
        'rf': (RFModel, RFConfig, 'RandomForest'),
        'mlr': (MLRModel, MLRConfig, 'MLR'),
        'svm': (SVMModel, SVMConfig, 'SVM'),
        'tabpfn': (TabPFNModel, TabPFNConfig, 'TabPFN'),
        'ann': (ANNModel, ANNConfig, 'ANN')
    }

    selected_models = []
    
    if args.mode == 'all':
        selected_models = list(models_map.keys())
        do_shap, do_corr = True, True
    else:
        # 获取手动指定的模型
        selected_models = [k for k in models_map.keys() if getattr(args, k)]
        
        # 默认逻辑
        if not selected_models:
            if not args.correlation:
                selected_models = ['tabpfn']
            
        do_shap = args.shap
        do_corr = args.correlation

    # 创建输出目录
    base_output_dir = PathConfig.create_base_output_dir()

    # 1. 相关性分析
    if do_corr:
        print("\n>>> 开始相关性分析...")
        CorrelationAnalyzer(data_path=PathConfig.DATA_PATH, output_dir=base_output_dir).analyze()

    # 2. 循环运行选定的模型
    for m_key in selected_models:
        m_class, m_config, m_name = models_map[m_key]
        
        # 运行核心流程 (训练、评估、绘图、CV)
        run_model(m_name, m_class, m_config)

        # 3. 如果开启了 SHAP，在该模型运行完后紧接着做分析
        # 解决了 SHAP 在循环外导致的重复训练问题
        if do_shap:
            print(f"\n>>> 正在为 {m_name} 执行 SHAP 分析...")
            SHAPAnalyzer(data_path=PathConfig.DATA_PATH, output_dir=base_output_dir).analyze()


def run_model(model_name, model_class, config_class):
    """运行单个模型核心流程，确保输出 6 个文件"""
    print(f"\n{'='*20} 正在执行: {model_name} {'='*20}")

    path_config = PathConfig(model_name)
    model_config = config_class()
    output_dir = path_config.create_model_dirs()
    model_config.data_path = path_config.data_path

    data_loader = DataLoader(model_config)
    preprocessor = Preprocessor()
    visualizer = Visualizer(output_dir)

    # 数据加载
    data = data_loader.load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = data_loader.split_data(data.iloc[:, 1:], data.iloc[:, 0])
    X_train_scaled, X_val_scaled, X_test_scaled = preprocessor.fit_transform(X_train, X_val, X_test)

    # 模型实例化
    model = model_class(model_config)
    
    # 1. 超参数优化
    grid_search, optimization_results = model.hyperparameter_tuning(X_train_scaled, X_val_scaled, y_train, y_val)

    # [文件1] 参数优化结果 (Excel)
    if not optimization_results.empty:
        opt_path = os.path.join(output_dir, f"{model_name.lower()}_optimization_results.xlsx")
        optimization_results.to_excel(opt_path, index=False)

    # [文件2] 参数优化图 (PNG)
    if model_name not in ['MLR', 'TabPFN'] and len(model_config.param_grid) > 0:
        visualizer.plot_parameter_optimization(
            grid_search.cv_results_, model_config.param_grid,
            grid_search.best_params_, f"{model_name.lower()}_parameter_optimization.png",
            model_config.colors
        )

    # 2. 训练最终模型
    X_final_train, y_final_train = preprocessor.combine_train_val(X_train_scaled, X_val_scaled, y_train, y_val)
    model.train_final_model(X_final_train, y_final_train)

    # 3. 评估模型
    val_predictions, test_predictions, val_metrics, test_metrics = model.evaluate(
        X_val_scaled, y_val, X_test_scaled, y_test
    )

    # 4. 交叉验证
    cv_summary, mean_values, std_values = model.evaluator.cross_validate_model(
        model.model, X_final_train, y_final_train
    )

    # [文件3] 交叉验证结果 (Excel)
    cv_path = os.path.join(output_dir, f"{model_name.lower()}_cross_validation.xlsx")
    cv_summary.to_excel(cv_path, index=False)

    # 打印总结结果
    print_results(val_metrics, test_metrics, mean_values, std_values, model_name)

    # 5. 绘图：预测对比
    # [文件4] 预测对比图 (PNG)
    visualizer.plot_prediction_comparison(
        y_val, val_predictions, y_test, test_predictions,
        val_metrics, test_metrics, f"{model_name.lower()}_final_model.png",
        model_config.colors, model_name
    )

    # 6. 特征重要性分析
    feature_importance = model.get_feature_importance()
    if len(feature_importance) > 0:
        # [文件5] 特征重要性图 (PNG)
        importance_df = visualizer.plot_feature_importance(
            feature_importance, data.columns[1:], f"{model_name.lower()}_feature_importance.png",
            model_config.colors['feature_importance'], model_name
        )
        # [文件6] 特征重要性数据 (Excel) - 补全点
        importance_path = os.path.join(output_dir, f"{model_name.lower()}_feature_importance.xlsx")
        importance_df.to_excel(importance_path, index=False)

    # 预测值分析文字输出 (确保 Visualizer 类中有此方法，否则请注释掉)
    try:
        visualizer.plot_prediction_analysis(y_val, val_predictions, y_test, test_predictions, model_name)
    except AttributeError:
        pass


def print_results(val_metrics, test_metrics, mean_values, std_values, model_name):
    """结果总结打印"""
    print(f"\n>>> {model_name} 最终指标总结:")
    print(f"  验证集 R²: {val_metrics['r2']:.5f} | MAE: {val_metrics['mae']:.2f}")
    print(f"  测试集 R²: {test_metrics['r2']:.5f} | MAE: {test_metrics['mae']:.2f}")
    print(f"  CV 平均 R²: {mean_values['Test_R2']:.5f} (±{std_values['Test_R2']:.5f})")


if __name__ == "__main__":
    main()