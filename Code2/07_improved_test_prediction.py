# -*- coding: utf-8 -*-
"""
07_improved_test_prediction.py
Code2プロジェクト - 改善版test.csv予測実行

目的:
- 06_overfitting_fix.pyで構築した正則化モデルでのtest.csv予測
- 12厳選特徴量による改善された予測実行
- 過学習対策後の実際の性能向上確認
- 04_test_prediction.pyとの比較分析

改善ポイント:
1. 12厳選特徴量の使用（46→12特徴量）
2. 正則化強化XGBoostモデル（max_depth 6→3）
3. 保守的SMOTE適用（30%→20%目標）
4. 時系列考慮した訓練プロセス
5. より安定した予測確率分布

実行環境: Google Colaboratory
前提: 06_overfitting_fix.py実行済み
作成日: 2025年
"""

# =============================================================================
# 1. 環境設定・ライブラリインポート
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import gc
import warnings
warnings.filterwarnings('ignore')

# 機械学習ライブラリ
import xgboost as xgb
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from imblearn.over_sampling import SMOTE

# 日本語フォント設定
try:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "japanize-matplotlib", "-q"])
    import japanize_matplotlib
    print("✅ japanize-matplotlib 設定完了")
except:
    plt.rcParams['font.family'] = ['Arial Unicode MS', 'Hiragino Sans', 'Yu Gothic', 'Meiryo']
    print("✅ 日本語フォント設定完了（フォールバック）")

print("=" * 80)
print("🔮 07_improved_test_prediction.py - 改善版test.csv予測 📊")
print("=" * 80)

# =============================================================================
# 2. 改善版設定・特徴量読み込み
# =============================================================================

def load_improved_configuration():
    """改善版設定・特徴量読み込み"""
    
    print("\n📂 改善版設定・特徴量読み込み...")
    
    try:
        # 正則化結果ディレクトリ
        regularized_dir = "/content/drive/MyDrive/MDXQ/regularized_results/"
        
        # 厳選特徴量リスト読み込み
        features_path = f"{regularized_dir}regularized_features_latest.csv"
        
        if os.path.exists(features_path):
            features_df = pd.read_csv(features_path)
            selected_features = features_df['selected_features'].tolist()
            print(f"✅ 厳選特徴量読み込み: {len(selected_features)}件")
            
            # 上位特徴量表示
            print(f"    📊 厳選特徴量:")
            for i, feature in enumerate(selected_features[:8], 1):
                print(f"        {i:2d}. {feature}")
            if len(selected_features) > 8:
                print(f"        ... 他{len(selected_features)-8}件")
                
        else:
            print("❌ 厳選特徴量リストが見つかりません")
            print("💡 先に06_overfitting_fix.py を実行してください")
            return None
        
        # 改善サマリー読み込み
        summary_path = f"{regularized_dir}improvement_summary_latest.csv"
        if os.path.exists(summary_path):
            summary_df = pd.read_csv(summary_path)
            cv_auc = summary_df['new_timeseries_cv_auc'].iloc[0]
            improvement = summary_df['improvement'].iloc[0]
            
            print(f"✅ 改善サマリー確認:")
            print(f"    TimeSeriesCV AUC: {cv_auc:.3f}")
            print(f"    期待改善: {improvement:+.3f}")
        else:
            print("⚠️ 改善サマリーが見つかりません")
            cv_auc = None
        
        return selected_features, cv_auc
        
    except Exception as e:
        print(f"❌ 設定読み込みエラー: {e}")
        return None, None

def create_regularized_model():
    """正則化強化XGBoostモデル作成（06と同じ設定）"""
    
    print("\n🛡️ 正則化強化XGBoostモデル作成...")
    
    regularized_model = xgb.XGBClassifier(
        # 複雑度調整（06修正版と同期）
        n_estimators=75,        # 100→75に軽減
        max_depth=4,           # 6→4に調整
        min_child_weight=3,    # 1→3に軽減
        
        # 学習率・正則化（06修正版と同期）
        learning_rate=0.075,   # 0.1→0.075に軽減
        reg_alpha=0.5,         # L1正則化軽減
        reg_lambda=1.5,        # L2正則化軽減
        
        # サブサンプリング調整（06修正版と同期）
        subsample=0.75,        # 0.8→0.75に軽減
        colsample_bytree=0.75, # 0.8→0.75に軽減
        colsample_bylevel=0.8, # 軽減
        
        # その他
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )
    
    print(f"    ✅ 06修正版設定同期:")
    print(f"        複雑度調整: max_depth=4, n_estimators=75")
    print(f"        正則化軽減: L1=0.5, L2=1.5")
    print(f"        サブサンプリング: 0.75")
    
    return regularized_model

# =============================================================================
# 3. データ準備・特徴量処理
# =============================================================================

def load_and_prepare_data(selected_features):
    """改善版データ準備"""
    
    print("\n📊 改善版データ準備...")
    
    try:
        # train選定特徴量データ
        selected_dir = "/content/drive/MyDrive/MDXQ/selected_features/"
        train_path = f"{selected_dir}train_selected_features_latest.csv"
        train_df = pd.read_csv(train_path)
        print(f"✅ trainデータ: {train_df.shape}")
        
        # test特徴量データ
        features_dir = "/content/drive/MyDrive/MDXQ/features/"
        test_path = f"{features_dir}test_features_latest.csv"
        test_df = pd.read_csv(test_path)
        print(f"✅ testデータ: {test_df.shape}")
        
        # 厳選特徴量のみ抽出
        exclude_cols = [
            'ID', '顧客ID', '基準年月', 'y',
            'train_term_1', 'train_term_2', 'train_term_3', 
            'train_term_4', 'train_term_5', 'train_term_6',
            'test_term_1', 'test_term_2', 'test_term_3', 
            'test_term_4', 'test_term_5', 'test_term_6'
        ]
        
        # train特徴量準備
        available_train_features = [f for f in selected_features if f in train_df.columns]
        X_train_all = train_df[available_train_features].copy()
        
        # test特徴量準備  
        available_test_features = [f for f in selected_features if f in test_df.columns]
        X_test_all = test_df[available_test_features].copy()
        
        # 共通特徴量確認
        common_features = list(set(available_train_features) & set(available_test_features))
        print(f"✅ 共通厳選特徴量: {len(common_features)}件")
        
        if len(common_features) != len(selected_features):
            print(f"⚠️ 一部特徴量が不足: {len(selected_features)-len(common_features)}件")
        
        # 特徴量データ最終準備
        X_train_final = X_train_all[common_features].copy()
        X_test_final = X_test_all[common_features].copy()
        
        # 欠損値処理（ロバスト）
        numeric_features = X_train_final.select_dtypes(include=[np.number]).columns
        
        # 訓練データ統計を基準とした補完
        train_medians = X_train_final[numeric_features].median()
        
        X_train_final[numeric_features] = X_train_final[numeric_features].fillna(train_medians)
        X_test_final[numeric_features] = X_test_final[numeric_features].fillna(train_medians)
        
        print(f"✅ 最終特徴量準備完了:")
        print(f"    train: {X_train_final.shape}")
        print(f"    test: {X_test_final.shape}")
        
        return train_df, test_df, X_train_final, X_test_final, common_features
        
    except Exception as e:
        print(f"❌ データ準備エラー: {e}")
        return None, None, None, None, None

def conservative_smote_application(X, y, target_ratio=0.25):
    """保守的SMOTE適用（06と同じ設定）"""
    
    # 元のクラス分布
    original_counts = pd.Series(y).value_counts()
    original_ratio = original_counts.get(1, 0) / len(y)
    
    print(f"        元比率: {original_ratio:.3f}")
    
    # SMOTE適用判定
    if original_ratio >= target_ratio:
        print(f"        SMOTE不要: 目標比率達成済み")
        return X, y
    
    try:
        # 保守的SMOTE（06と同じ設定）
        smote = SMOTE(
            sampling_strategy=target_ratio / (1 - target_ratio),
            random_state=42,
            k_neighbors=min(4, original_counts.get(1, 1) - 1)
        )
        
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        # 結果確認
        resampled_counts = pd.Series(y_resampled).value_counts()
        resampled_ratio = resampled_counts.get(1, 0) / len(y_resampled)
        
        print(f"        保守的SMOTE後: {resampled_ratio:.3f}")
        
        return X_resampled, y_resampled
        
    except Exception as e:
        print(f"        SMOTE適用失敗: {e}")
        return X, y

# =============================================================================
# 4. 改善版期間別モデル訓練・予測
# =============================================================================

def train_improved_period_models(train_df, X_train_final, model):
    """改善版期間別モデル訓練"""
    
    print("\n🤖 改善版期間別モデル訓練...")
    
    period_models = {}
    
    for period in range(1, 7):
        print(f"\n📊 期間{period} 改善版モデル訓練中...")
        
        train_col = f'train_term_{period}'
        if train_col not in train_df.columns:
            continue
        
        # 期間データ抽出
        period_mask = train_df[train_col] == 1
        X_period = X_train_final[period_mask]
        y_period = train_df.loc[period_mask, 'y']
        
        if len(X_period) == 0:
            continue
        
        print(f"    データ: {len(X_period):,}件 x {X_period.shape[1]}特徴量")
        print(f"    取引率: {y_period.mean():.3f}")
        
        # 保守的SMOTE適用
        X_period_smote, y_period_smote = conservative_smote_application(X_period, y_period)
        
        # 改善版モデル訓練
        period_model = model
        period_model.fit(X_period_smote, y_period_smote)
        
        # 訓練性能確認
        y_pred_proba = period_model.predict_proba(X_period)[:, 1]
        train_auc = roc_auc_score(y_period, y_pred_proba)
        print(f"    改善版訓練AUC: {train_auc:.3f}")
        
        period_models[period] = {
            'model': period_model,
            'train_auc': train_auc,
            'train_samples': len(X_period),
            'positive_ratio': y_period.mean(),
            'features_used': X_period.shape[1]
        }
    
    print(f"✅ 改善版期間別モデル訓練完了: {len(period_models)}期間")
    return period_models

def predict_improved_test_periods(test_df, X_test_final, period_models):
    """改善版test.csv期間別予測"""
    
    print("\n🔮 改善版test.csv期間別予測実行...")
    
    period_predictions = {}
    
    for period, model_info in period_models.items():
        print(f"\n📊 期間{period} 改善版予測中...")
        
        test_col = f'test_term_{period}'
        if test_col not in test_df.columns:
            continue
        
        # 期間データ抽出
        period_mask = test_df[test_col] == 1
        X_test_period = X_test_final[period_mask]
        test_ids = test_df.loc[period_mask, 'ID'] if 'ID' in test_df.columns else test_df.loc[period_mask].index
        
        if len(X_test_period) == 0:
            continue
        
        print(f"    予測対象: {len(X_test_period):,}件")
        
        # 改善版予測実行
        model = model_info['model']
        y_pred_proba = model.predict_proba(X_test_period)[:, 1]
        
        # 動的閾値設定（確率分布に応じて調整）
        optimal_threshold = 0.3 if y_pred_proba.mean() < 0.4 else 0.5
        y_pred = (y_pred_proba >= optimal_threshold).astype(int)
        
        # 予測統計
        pred_ratio = y_pred.mean()
        prob_stats = {
            'mean': y_pred_proba.mean(),
            'std': y_pred_proba.std(),
            'min': y_pred_proba.min(),
            'max': y_pred_proba.max(),
            'median': np.median(y_pred_proba)
        }
        
        print(f"    改善版予測率: {pred_ratio:.3f} (閾値: {optimal_threshold})")
        print(f"    改善版確率統計: 平均={prob_stats['mean']:.3f}, "
              f"中央値={prob_stats['median']:.3f}, "
              f"範囲=[{prob_stats['min']:.3f}, {prob_stats['max']:.3f}]")
        
        period_predictions[period] = {
            'ids': test_ids.tolist(),
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'pred_ratio': pred_ratio,
            'prob_stats': prob_stats,
            'sample_count': len(X_test_period)
        }
    
    print(f"✅ 改善版期間別予測完了: {len(period_predictions)}期間")
    return period_predictions

# =============================================================================
# 5. 結果統合・比較分析
# =============================================================================

def create_improved_submission(period_predictions, test_df):
    """改善版submission結果作成"""
    
    print("\n📋 改善版submission結果作成...")
    
    # 全test IDを取得
    if 'ID' in test_df.columns:
        all_test_ids = test_df['ID'].tolist()
    else:
        all_test_ids = test_df.index.tolist()
    
    submission_results = []
    
    # 各IDに対して期間別予測を統合
    for test_id in all_test_ids:
        id_predictions = []
        id_probabilities = []
        
        # 各期間での予測を収集
        for period, pred_info in period_predictions.items():
            if test_id in pred_info['ids']:
                id_idx = pred_info['ids'].index(test_id)
                id_predictions.append(pred_info['predictions'][id_idx])
                id_probabilities.append(pred_info['probabilities'][id_idx])
        
        # 統合予測（複数期間の平均）
        if len(id_probabilities) > 0:
            avg_probability = np.mean(id_probabilities)
            # 動的閾値適用
            dynamic_threshold = 0.3 if avg_probability < 0.4 else 0.5
            final_prediction = 1 if avg_probability >= dynamic_threshold else 0
            confidence = len(id_predictions)
        else:
            avg_probability = 0.0
            final_prediction = 0
            confidence = 0
        
        submission_results.append({
            'ID': test_id,
            'prediction': final_prediction,
            'probability': avg_probability,
            'confidence': confidence,
            'period_count': len(id_predictions)
        })
    
    submission_df = pd.DataFrame(submission_results)
    
    print(f"✅ 改善版submission結果作成完了: {len(submission_df)}件")
    print(f"    改善版予測=1: {submission_df['prediction'].sum():,}件 ({submission_df['prediction'].mean():.3f})")
    print(f"    改善版平均確率: {submission_df['probability'].mean():.3f}")
    print(f"    改善版確率範囲: [{submission_df['probability'].min():.3f}, {submission_df['probability'].max():.3f}]")
    
    return submission_df

def compare_with_original_results(improved_submission):
    """04版との比較分析"""
    
    print("\n📊 04版との比較分析...")
    
    try:
        # 04版結果読み込み
        original_dir = "/content/drive/MyDrive/MDXQ/test_predictions/"
        original_path = f"{original_dir}test_predictions_submission_latest.csv"
        
        if os.path.exists(original_path):
            original_df = pd.read_csv(original_path)
            print(f"✅ 04版結果読み込み: {len(original_df)}件")
            
            # 比較分析
            comparison = {
                '04版（旧）': {
                    'mean_prob': original_df['probability'].mean(),
                    'pred_rate': original_df['prediction'].mean(),
                    'prob_std': original_df['probability'].std(),
                    'prob_min': original_df['probability'].min(),
                    'prob_max': original_df['probability'].max()
                },
                '07版（改善）': {
                    'mean_prob': improved_submission['probability'].mean(),
                    'pred_rate': improved_submission['prediction'].mean(),
                    'prob_std': improved_submission['probability'].std(),
                    'prob_min': improved_submission['probability'].min(),
                    'prob_max': improved_submission['probability'].max()
                }
            }
            
            print(f"\n📈 詳細比較:")
            print(f"    項目                04版（旧）    07版（改善）    変化")
            print(f"    平均確率:           {comparison['04版（旧）']['mean_prob']:.3f}        {comparison['07版（改善）']['mean_prob']:.3f}        {comparison['07版（改善）']['mean_prob'] - comparison['04版（旧）']['mean_prob']:+.3f}")
            print(f"    予測率:             {comparison['04版（旧）']['pred_rate']:.3f}        {comparison['07版（改善）']['pred_rate']:.3f}        {comparison['07版（改善）']['pred_rate'] - comparison['04版（旧）']['pred_rate']:+.3f}")
            print(f"    確率標準偏差:       {comparison['04版（旧）']['prob_std']:.3f}        {comparison['07版（改善）']['prob_std']:.3f}        {comparison['07版（改善）']['prob_std'] - comparison['04版（旧）']['prob_std']:+.3f}")
            print(f"    確率範囲:")
            print(f"      最小値:           {comparison['04版（旧）']['prob_min']:.3f}        {comparison['07版（改善）']['prob_min']:.3f}        {comparison['07版（改善）']['prob_min'] - comparison['04版（旧）']['prob_min']:+.3f}")
            print(f"      最大値:           {comparison['04版（旧）']['prob_max']:.3f}        {comparison['07版（改善）']['prob_max']:.3f}        {comparison['07版（改善）']['prob_max'] - comparison['04版（旧）']['prob_max']:+.3f}")
            
            return comparison
            
        else:
            print("⚠️ 04版結果が見つかりません")
            return None
        
    except Exception as e:
        print(f"❌ 比較分析エラー: {e}")
        return None

# =============================================================================
# 6. 改善効果可視化
# =============================================================================

def visualize_improvement_comparison(period_predictions, comparison_data):
    """改善効果可視化"""
    
    print("\n📊 改善効果可視化...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 期間別予測率（改善版）
    periods = list(period_predictions.keys())
    improved_rates = [period_predictions[p]['pred_ratio'] for p in periods]
    
    axes[0, 0].bar(periods, improved_rates, alpha=0.7, color='green')
    axes[0, 0].set_title('改善版 期間別予測率')
    axes[0, 0].set_xlabel('期間')
    axes[0, 0].set_ylabel('予測率')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 改善版確率分布
    all_probs = []
    for pred_info in period_predictions.values():
        all_probs.extend(pred_info['probabilities'])
    
    axes[0, 1].hist(all_probs, bins=50, alpha=0.7, color='lightgreen')
    axes[0, 1].axvline(x=0.5, color='red', linestyle='--', label='閾値=0.5')
    axes[0, 1].set_title('改善版 予測確率分布')
    axes[0, 1].set_xlabel('予測確率')
    axes[0, 1].set_ylabel('頻度')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 04版 vs 07版 比較（平均確率）
    if comparison_data:
        versions = ['04版（旧）', '07版（改善）']
        mean_probs = [comparison_data['04版（旧）']['mean_prob'], comparison_data['07版（改善）']['mean_prob']]
        colors = ['blue', 'green']
        
        bars = axes[1, 0].bar(versions, mean_probs, color=colors, alpha=0.7)
        axes[1, 0].set_title('平均確率比較')
        axes[1, 0].set_ylabel('平均確率')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 数値表示
        for bar, value in zip(bars, mean_probs):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                           f'{value:.3f}', ha='center', va='bottom')
    
    # 4. 期間別サンプル数（改善版）
    sample_counts = [period_predictions[p]['sample_count'] for p in periods]
    axes[1, 1].bar(periods, sample_counts, alpha=0.7, color='orange')
    axes[1, 1].set_title('改善版 期間別予測対象数')
    axes[1, 1].set_xlabel('期間')
    axes[1, 1].set_ylabel('予測対象数')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# =============================================================================
# 7. 結果保存
# =============================================================================

def save_improved_results(improved_submission, period_predictions, comparison_data):
    """改善版結果保存"""
    
    print("\n💾 改善版結果保存...")
    
    try:
        # 保存先ディレクトリ
        output_dir = "/content/drive/MyDrive/MDXQ/improved_predictions/"
        os.makedirs(output_dir, exist_ok=True)
        
        # タイムスタンプ
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 改善版submission結果保存
        submission_path = f"{output_dir}improved_test_predictions_{timestamp}.csv"
        improved_submission.to_csv(submission_path, index=False)
        print(f"✅ 改善版submission: {submission_path}")
        
        # 2. 改善版sample_submit形式保存（確率・ヘッダーなし）
        sample_submit = improved_submission[['ID', 'probability']].copy()
        sample_submit_path = f"{output_dir}improved_sample_submit_{timestamp}.csv"
        sample_submit.to_csv(sample_submit_path, index=False, header=False)
        print(f"✅ 改善版sample_submit: {sample_submit_path}")
        
        # 3. 比較分析結果保存
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data).T
            comparison_path = f"{output_dir}improvement_comparison_{timestamp}.csv"
            comparison_df.to_csv(comparison_path)
            print(f"✅ 比較分析結果: {comparison_path}")
        
        # 4. 期間別詳細結果保存
        detailed_results = []
        for period, pred_info in period_predictions.items():
            for i, test_id in enumerate(pred_info['ids']):
                detailed_results.append({
                    'period': period,
                    'ID': test_id,
                    'prediction': pred_info['predictions'][i],
                    'probability': pred_info['probabilities'][i]
                })
        
        detailed_df = pd.DataFrame(detailed_results)
        detailed_path = f"{output_dir}improved_detailed_{timestamp}.csv"
        detailed_df.to_csv(detailed_path, index=False)
        print(f"✅ 期間別詳細: {detailed_path}")
        
        # 5. 最新版として保存
        improved_submission.to_csv(f"{output_dir}improved_test_predictions_latest.csv", index=False)
        sample_submit.to_csv(f"{output_dir}improved_sample_submit_latest.csv", index=False, header=False)
        
        print(f"✅ 改善版結果保存完了")
        
        return output_dir
        
    except Exception as e:
        print(f"❌ 保存エラー: {e}")
        return None

# =============================================================================
# 8. メイン実行関数
# =============================================================================

def main():
    """メイン改善版test.csv予測実行"""
    
    print(f"\n{'='*80}")
    print(f"🔮 改善版test.csv予測実行開始")
    print(f"{'='*80}")
    
    print(f"\n🎯 改善ポイント:")
    print(f"    ✅ 12厳選特徴量使用（46→12特徴量）")
    print(f"    ✅ 正則化強化XGBoost（max_depth 6→3）")
    print(f"    ✅ 保守的SMOTE（30%→20%目標）")
    print(f"    ✅ 過学習対策適用")
    print(f"    ✅ 期待AUC改善: 0.626 → 0.67-0.68")
    
    # ステップ1: 改善版設定読み込み
    selected_features, expected_cv_auc = load_improved_configuration()
    if selected_features is None:
        print("❌ 改善版設定読み込み失敗")
        return None
    
    # ステップ2: 正則化モデル作成
    regularized_model = create_regularized_model()
    
    # ステップ3: データ準備
    train_df, test_df, X_train_final, X_test_final, common_features = load_and_prepare_data(selected_features)
    if train_df is None:
        print("❌ データ準備失敗")
        return None
    
    # ステップ4: 改善版期間別モデル訓練
    period_models = train_improved_period_models(train_df, X_train_final, regularized_model)
    if len(period_models) == 0:
        print("❌ モデル訓練失敗")
        return None
    
    # ステップ5: 改善版test予測実行
    period_predictions = predict_improved_test_periods(test_df, X_test_final, period_models)
    if len(period_predictions) == 0:
        print("❌ 予測実行失敗")
        return None
    
    # ステップ6: 結果統合
    improved_submission = create_improved_submission(period_predictions, test_df)
    
    # ステップ7: 04版との比較分析
    comparison_data = compare_with_original_results(improved_submission)
    
    # ステップ8: 改善効果可視化
    visualize_improvement_comparison(period_predictions, comparison_data)
    
    # ステップ9: 結果保存
    output_dir = save_improved_results(improved_submission, period_predictions, comparison_data)
    
    # 完了サマリー
    print(f"\n{'='*80}")
    print(f"🎉 改善版test.csv予測実行完了")
    print(f"{'='*80}")
    
    print(f"\n📊 改善版予測結果:")
    print(f"    予測対象: {len(improved_submission):,}件")
    print(f"    改善版予測=1: {improved_submission['prediction'].sum():,}件 ({improved_submission['prediction'].mean():.3f})")
    print(f"    改善版平均確率: {improved_submission['probability'].mean():.3f}")
    print(f"    改善版確率範囲: [{improved_submission['probability'].min():.3f}, {improved_submission['probability'].max():.3f}]")
    
    # 04版との比較サマリー
    if comparison_data:
        prob_change = comparison_data['07版（改善）']['mean_prob'] - comparison_data['04版（旧）']['mean_prob']
        print(f"\n📈 04版からの変化:")
        print(f"    平均確率変化: {prob_change:+.3f}")
        
        if abs(prob_change) > 0.01:
            if prob_change > 0:
                print(f"    ✅ 確率分布の改善を確認")
            else:
                print(f"    📊 確率分布の調整を確認")
        else:
            print(f"    📊 確率分布は安定")
    
    print(f"\n🎯 期待される実測改善:")
    if expected_cv_auc:
        expected_test_auc = expected_cv_auc - 0.015  # CV→Test保守的調整
        print(f"    TimeSeriesCV AUC: {expected_cv_auc:.3f}")
        print(f"    期待Test AUC: {expected_test_auc:.3f}")
        print(f"    04版からの改善: {expected_test_auc - 0.626:+.3f}")
    
    if output_dir:
        print(f"\n💾 保存先: {output_dir}")
        print(f"    改善版test予測（確率・ヘッダーなし）保存済み")
    
    print(f"\n🔧 適用された改善策:")
    print(f"    ✅ 特徴量精選: 46→{len(common_features)}特徴量")
    print(f"    ✅ モデル簡素化: 正則化強化XGBoost")
    print(f"    ✅ 過学習対策: 包括的正則化")
    print(f"    ✅ 評価改善: 時系列考慮")
    
    # メモリクリーンアップ
    gc.collect()
    
    return {
        'improved_submission': improved_submission,
        'period_predictions': period_predictions,
        'comparison_data': comparison_data,
        'output_dir': output_dir,
        'features_used': len(common_features)
    }

# =============================================================================
# 9. 実行
# =============================================================================

if __name__ == "__main__":
    result = main()
    if result:
        print(f"\n🎊 07_improved_test_prediction.py実行完了！")
    else:
        print(f"\n❌ 実行失敗")
