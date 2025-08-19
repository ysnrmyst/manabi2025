# -*- coding: utf-8 -*-
"""
03_ベースラインモデル構築
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- 複数のベースラインモデルの構築
- モデル性能の比較
- 特徴量重要度の分析
- 予測確率の分布確認
- 閾値設定機能の実装

実行環境: Google Colaboratory
作成日: 2024年
"""

# =============================================================================
# 1. 環境設定・ライブラリインポート
# =============================================================================

# Google Driveのマウント（Colab環境でのみ実行）
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("Google Driveをマウントしました")
except ImportError:
    print("Google Colab環境ではありません。ローカル環境で実行中...")

# データ処理・分析ライブラリ
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 機械学習ライブラリ
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           precision_score, recall_score, f1_score, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb

# 可視化ライブラリ
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 日本語表示設定
try:
    import japanize_matplotlib
    print("日本語表示設定を適用しました")
except ImportError:
    print("japanize_matplotlibが利用できません。英語表示で実行します")

# 警告の非表示
import warnings
warnings.filterwarnings('ignore')

# matplotlibの警告も非表示
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# 日本語フォント設定（Google Colaboratory対応）
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 日本語フォント設定（Google Colaboratory対応）
plt.rcParams['font.family'] = ['IPAexGothic', 'IPAPGothic', 'Noto Sans CJK JP', 'DejaVu Sans', 'sans-serif']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け防止

print("日本語フォント設定完了")

# 乱数シード設定（再現性の確保）
np.random.seed(42)
print("環境設定完了")

# =============================================================================
# 2. データ読み込み
# =============================================================================

# データパス設定
base_dir = '/content/drive/MyDrive/MDXQ/'

# 特徴量エンジニアリング済みデータの読み込み
print("特徴量エンジニアリング済みデータを読み込み中...")
try:
    # 正規化後のデータを使用
    X_train = pd.read_csv(base_dir + 'features_train_scaled.csv')
    X_test = pd.read_csv(base_dir + 'features_test_scaled.csv')
    y = pd.read_csv(base_dir + 'target.csv')['y']
    
    print("特徴量エンジニアリング済みデータを読み込みました")
except FileNotFoundError:
    print("特徴量エンジニアリング済みデータが見つかりません。")
    print("02_feature_engineering.py を先に実行してください。")
    exit()

print(f"学習データ形状: {X_train.shape}")
print(f"テストデータ形状: {X_test.shape}")
print(f"目的変数形状: {y.shape}")

# データの基本確認
print(f"\n目的変数の分布:")
print(f"取引発生率: {y.mean():.3f} ({y.mean()*100:.1f}%)")
print(f"クラス不均衡: {'あり' if y.mean() < 0.3 or y.mean() > 0.7 else 'なし'}")

# =============================================================================
# 3. データ分割
# =============================================================================

print("\n=== データ分割 ===")

# 学習データと検証データに分割
X_train_split, X_val, y_train_split, y_val = train_test_split(
    X_train, y, test_size=0.2, random_state=42, stratify=y
)

print(f"学習データ: {X_train_split.shape}")
print(f"検証データ: {X_val.shape}")

# クロスバリデーション用の分割
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# =============================================================================
# 4. ベースラインモデルの定義
# =============================================================================

print("\n=== ベースラインモデルの定義 ===")

# モデルの定義
models = {
    'LogisticRegression': {
        'model': LogisticRegression(random_state=42, max_iter=1000),
        'name': 'ロジスティック回帰'
    },
    'RandomForest': {
        'model': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'name': 'ランダムフォレスト'
    },
    'LightGBM': {
        'model': lgb.LGBMClassifier(
            objective='binary',
            metric='binary_logloss',
            boosting_type='gbdt',
            num_leaves=31,
            learning_rate=0.05,
            feature_fraction=0.9,
            bagging_fraction=0.8,
            bagging_freq=5,
            verbose=-1,
            random_state=42
        ),
        'name': 'LightGBM'
    },
    'XGBoost': {
        'model': xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            max_depth=6,
            learning_rate=0.05,
            n_estimators=100,
            random_state=42
        ),
        'name': 'XGBoost'
    }
}

print("定義されたモデル:")
for key, value in models.items():
    print(f"  - {key}: {value['name']}")

# =============================================================================
# 5. モデル学習・評価
# =============================================================================

print("\n=== モデル学習・評価 ===")

# 結果保存用の辞書
results = {}
predictions = {}
feature_importance_dict = {}

# 各モデルで学習・評価
for model_name, model_info in models.items():
    print(f"\n{model_info['name']}で学習中...")
    
    # モデルの学習
    model = model_info['model']
    model.fit(X_train_split, y_train_split)
    
    # 予測
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    # 評価指標の計算
    precision = precision_score(y_val, y_pred)
    recall = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_pred_proba)
    
    # 結果の保存
    results[model_name] = {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }
    
    predictions[model_name] = {
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    # 特徴量重要度の取得（可能な場合）
    if hasattr(model, 'feature_importances_'):
        feature_importance_dict[model_name] = model.feature_importances_
    elif hasattr(model, 'coef_'):
        feature_importance_dict[model_name] = np.abs(model.coef_[0])
    
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall: {recall:.3f}")
    print(f"  F1-Score: {f1:.3f}")
    print(f"  AUC: {auc:.3f}")

# =============================================================================
# 6. モデル性能の比較
# =============================================================================

print("\n=== モデル性能の比較 ===")

# 結果のDataFrame化
results_df = pd.DataFrame(results).T
results_df['model_name'] = [models[name]['name'] for name in results_df.index]
results_df = results_df.reset_index(drop=True)

print("モデル性能比較:")
print(results_df)

# 性能比較の可視化
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Precision比較
axes[0, 0].bar(results_df['model_name'], results_df['precision'])
axes[0, 0].set_title('Precision比較')
axes[0, 0].set_ylabel('Precision')
axes[0, 0].tick_params(axis='x', rotation=45)

# Recall比較
axes[0, 1].bar(results_df['model_name'], results_df['recall'])
axes[0, 1].set_title('Recall比較')
axes[0, 1].set_ylabel('Recall')
axes[0, 1].tick_params(axis='x', rotation=45)

# F1-Score比較
axes[1, 0].bar(results_df['model_name'], results_df['f1'])
axes[1, 0].set_title('F1-Score比較')
axes[1, 0].set_ylabel('F1-Score')
axes[1, 0].tick_params(axis='x', rotation=45)

# AUC比較
axes[1, 1].bar(results_df['model_name'], results_df['auc'])
axes[1, 1].set_title('AUC比較')
axes[1, 1].set_ylabel('AUC')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()

# =============================================================================
# 7. ROC曲線の比較
# =============================================================================

print("\n=== ROC曲線の比較 ===")

plt.figure(figsize=(10, 8))

for model_name, pred_info in predictions.items():
    fpr, tpr, _ = roc_curve(y_val, pred_info['y_pred_proba'])
    auc = roc_auc_score(y_val, pred_info['y_pred_proba'])
    plt.plot(fpr, tpr, label=f"{models[model_name]['name']} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC曲線比較')
plt.legend()
plt.grid(True)
plt.show()

# =============================================================================
# 8. 特徴量重要度の分析
# =============================================================================

print("\n=== 特徴量重要度の分析 ===")

# 特徴量重要度の可視化（LightGBMとRandomForest）
for model_name in ['LightGBM', 'RandomForest']:
    if model_name in feature_importance_dict:
        print(f"\n{models[model_name]['name']}の特徴量重要度:")
        
        # 特徴量重要度のDataFrame化
        importance_df = pd.DataFrame({
            'feature': X_train.columns,
            'importance': feature_importance_dict[model_name]
        }).sort_values('importance', ascending=False)
        
        print("上位20件の特徴量:")
        print(importance_df.head(20))
        
        # 可視化
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(20)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('重要度')
        plt.title(f'{models[model_name]["name"]} - 特徴量重要度（上位20件）')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()

# =============================================================================
# 9. 予測確率の分布分析
# =============================================================================

print("\n=== 予測確率の分布分析 ===")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

for i, (model_name, pred_info) in enumerate(predictions.items()):
    row = i // 2
    col = i % 2
    
    # 予測確率の分布
    axes[row, col].hist(pred_info['y_pred_proba'], bins=50, alpha=0.7)
    axes[row, col].set_title(f'{models[model_name]["name"]} - 予測確率分布')
    axes[row, col].set_xlabel('予測確率')
    axes[row, col].set_ylabel('頻度')
    
    # 実際の値別に色分け
    axes[row, col].hist(pred_info['y_pred_proba'][y_val == 0], bins=50, alpha=0.5, 
                       label='実際: 取引なし', color='red')
    axes[row, col].hist(pred_info['y_pred_proba'][y_val == 1], bins=50, alpha=0.5, 
                       label='実際: 取引あり', color='blue')
    axes[row, col].legend()

plt.tight_layout()
plt.show()

# =============================================================================
# 10. 閾値設定機能の実装
# =============================================================================

print("\n=== 閾値設定機能の実装 ===")

def evaluate_threshold_performance(y_true, y_pred_proba, thresholds):
    """
    様々な閾値での性能を評価する関数
    
    Parameters:
    -----------
    y_true : array-like
        実際の値
    y_pred_proba : array-like
        予測確率
    thresholds : list
        評価する閾値のリスト
    
    Returns:
    --------
    results : DataFrame
        各閾値での性能指標
    """
    results = []
    
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        # 業務効率性指標
        positive_rate = y_pred.mean()  # 陽性予測率
        efficiency_score = precision * positive_rate  # 効率性スコア
        
        results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'positive_rate': positive_rate,
            'efficiency_score': efficiency_score
        })
    
    return pd.DataFrame(results)

# 閾値の設定
thresholds = np.arange(0.1, 0.9, 0.05)

# 最良のモデル（AUCが最も高いモデル）で閾値分析
best_model = max(results.items(), key=lambda x: x[1]['auc'])[0]
print(f"最良のモデル: {models[best_model]['name']} (AUC: {results[best_model]['auc']:.3f})")

# 閾値別性能評価
threshold_results = evaluate_threshold_performance(
    y_val, 
    predictions[best_model]['y_pred_proba'], 
    thresholds
)

print("\n閾値別性能評価:")
print(threshold_results)

# 閾値別性能の可視化
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# 精度指標の推移
axes[0, 0].plot(threshold_results['threshold'], threshold_results['precision'], label='Precision')
axes[0, 0].plot(threshold_results['threshold'], threshold_results['recall'], label='Recall')
axes[0, 0].plot(threshold_results['threshold'], threshold_results['f1_score'], label='F1-Score')
axes[0, 0].set_xlabel('閾値')
axes[0, 0].set_ylabel('スコア')
axes[0, 0].set_title('閾値別精度指標')
axes[0, 0].legend()
axes[0, 0].grid(True)

# 陽性予測率の推移
axes[0, 1].plot(threshold_results['threshold'], threshold_results['positive_rate'])
axes[0, 1].set_xlabel('閾値')
axes[0, 1].set_ylabel('陽性予測率')
axes[0, 1].set_title('閾値別陽性予測率')
axes[0, 1].grid(True)

# 効率性スコアの推移
axes[1, 0].plot(threshold_results['threshold'], threshold_results['efficiency_score'])
axes[1, 0].set_xlabel('閾値')
axes[1, 0].set_ylabel('効率性スコア')
axes[1, 0].set_title('閾値別効率性スコア')
axes[1, 0].grid(True)

# 精度 vs 効率性のトレードオフ
axes[1, 1].scatter(threshold_results['precision'], threshold_results['efficiency_score'])
axes[1, 1].set_xlabel('Precision')
axes[1, 1].set_ylabel('効率性スコア')
axes[1, 1].set_title('Precision vs 効率性のトレードオフ')
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()

# =============================================================================
# 11. 最適閾値の提案
# =============================================================================

print("\n=== 最適閾値の提案 ===")

def suggest_optimal_threshold(results_df, business_requirement='balanced'):
    """
    業務要件に応じた最適閾値を提案する関数
    
    Parameters:
    -----------
    results_df : DataFrame
        閾値別性能評価結果
    business_requirement : str
        業務要件 ('precision', 'efficiency', 'balanced')
    
    Returns:
    --------
    optimal_threshold : float
        最適閾値
    """
    if business_requirement == 'precision':
        # 適合率を重視
        optimal_idx = results_df['precision'].idxmax()
    elif business_requirement == 'efficiency':
        # 効率性を重視
        optimal_idx = results_df['efficiency_score'].idxmax()
    else:  # balanced
        # バランス型（F1スコアを重視）
        optimal_idx = results_df['f1_score'].idxmax()
    
    optimal_threshold = results_df.loc[optimal_idx, 'threshold']
    
    return optimal_threshold, results_df.loc[optimal_idx]

# 業務要件別の最適閾値提案
business_requirements = ['precision', 'efficiency', 'balanced']
requirement_names = ['高精度重視', '効率性重視', 'バランス型']

print("業務要件別最適閾値:")
for req, name in zip(business_requirements, requirement_names):
    optimal_threshold, performance = suggest_optimal_threshold(threshold_results, req)
    print(f"\n{name}:")
    print(f"  最適閾値: {optimal_threshold:.3f}")
    print(f"  Precision: {performance['precision']:.3f}")
    print(f"  Recall: {performance['recall']:.3f}")
    print(f"  F1-Score: {performance['f1_score']:.3f}")
    print(f"  陽性予測率: {performance['positive_rate']:.3f}")
    print(f"  効率性スコア: {performance['efficiency_score']:.3f}")

# =============================================================================
# 12. テストデータでの予測
# =============================================================================

print("\n=== テストデータでの予測 ===")

# 最良のモデルでテストデータを予測
best_model_instance = models[best_model]['model']

# 全学習データで再学習
print(f"{models[best_model]['name']}で全学習データを使用して再学習中...")
best_model_instance.fit(X_train, y)

# テストデータでの予測
test_predictions = best_model_instance.predict_proba(X_test)[:, 1]

print(f"テストデータ予測完了: {len(test_predictions)}件")

# 予測結果の基本統計
print(f"予測確率の基本統計:")
print(f"  平均: {test_predictions.mean():.3f}")
print(f"  標準偏差: {test_predictions.std():.3f}")
print(f"  最小値: {test_predictions.min():.3f}")
print(f"  最大値: {test_predictions.max():.3f}")

# 予測確率の分布
plt.figure(figsize=(10, 6))
plt.hist(test_predictions, bins=50, alpha=0.7)
plt.title(f'{models[best_model]["name"]} - テストデータ予測確率分布')
plt.xlabel('予測確率')
plt.ylabel('頻度')
plt.grid(True)
plt.show()

# =============================================================================
# 13. 結果の保存
# =============================================================================

print("\n=== 結果の保存 ===")

# 結果の保存
try:
    # モデル性能比較結果
    results_df.to_csv('/content/drive/MyDrive/MDXQ/model_performance_comparison.csv', index=False)
    
    # 閾値別性能評価結果
    threshold_results.to_csv('/content/drive/MyDrive/MDXQ/threshold_analysis.csv', index=False)
    
    # テストデータ予測結果
    test_predictions_df = pd.DataFrame({
        'prediction_probability': test_predictions
    })
    test_predictions_df.to_csv('/content/drive/MyDrive/MDXQ/test_predictions.csv', index=False)
    
    # 特徴量重要度（最良のモデル）
    if best_model in feature_importance_dict:
        importance_df = pd.DataFrame({
            'feature': X_train.columns,
            'importance': feature_importance_dict[best_model]
        }).sort_values('importance', ascending=False)
        importance_df.to_csv('/content/drive/MyDrive/MDXQ/best_model_feature_importance.csv', index=False)
    
    print("結果を保存しました:")
    print("- model_performance_comparison.csv")
    print("- threshold_analysis.csv")
    print("- test_predictions.csv")
    print("- best_model_feature_importance.csv")
    
except Exception as e:
    print(f"結果の保存でエラーが発生しました: {e}")

# =============================================================================
# 14. 分析結果のまとめ
# =============================================================================

print("\n=== ベースラインモデル構築結果のまとめ ===")

print(f"1. モデル性能比較:")
for model_name, performance in results.items():
    print(f"   {models[model_name]['name']}:")
    print(f"     - AUC: {performance['auc']:.3f}")
    print(f"     - F1-Score: {performance['f1']:.3f}")
    print(f"     - Precision: {performance['precision']:.3f}")
    print(f"     - Recall: {performance['recall']:.3f}")

print(f"\n2. 最良モデル:")
print(f"   - モデル: {models[best_model]['name']}")
print(f"   - AUC: {results[best_model]['auc']:.3f}")

print(f"\n3. 閾値設定:")
print(f"   - デフォルト閾値: 0.5")
print(f"   - 推奨閾値: 業務要件に応じて調整可能")

print(f"\n4. 次のステップ:")
print(f"   - ハイパーパラメータチューニング")
print(f"   - アンサンブル手法の検討")
print(f"   - 最終モデルの最適化")

print("\n=== ベースラインモデル構築完了 ===")
print("次のステップ: 04_hyperparameter_tuning.py を実行してください")
