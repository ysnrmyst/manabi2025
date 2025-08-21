# -*- coding: utf-8 -*-
"""
04_test_prediction.py
Code2プロジェクト - test.csv予測実行

目的:
- 03で構築した統計的根拠ベースラインを使用
- test.csvに対する6期間予測実行
- 最高性能XGBoostモデルによる予測
- sample_submit.csv形式での結果出力
- 予測確率・信頼度分析

使用モデル:
- XGBoost（最高AUC 0.710達成）
- 統計的有意58特徴量使用
- SMOTE適用・閾値最適化済み

出力:
- 6期間別予測結果
- 統合予測結果
- sample_submit.csv形式
- 予測分析レポート

実行環境: Google Colaboratory
前提: 03_baseline_comprehensive.py実行済み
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
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE

# 日本語フォント設定（文字化け対策）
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
print("🔮 04_test_prediction.py - test.csv予測実行 📊")
print("=" * 80)

# =============================================================================
# 2. データ読み込み・準備
# =============================================================================

def load_train_test_data():
    """train・testデータ読み込み"""
    
    print("\n📂 train・testデータ読み込み...")
    
    try:
        # 統計的選定特徴量データ
        selected_dir = "/content/drive/MyDrive/MDXQ/selected_features/"
        train_path = f"{selected_dir}train_selected_features_latest.csv"
        
        if not os.path.exists(train_path):
            print("❌ train_selected_features_latest.csv が見つかりません")
            return None, None, None
        
        train_df = pd.read_csv(train_path)
        print(f"✅ train選定特徴量: {train_df.shape}")
        
        # 選定特徴量リスト
        list_path = f"{selected_dir}selected_features_list_latest.csv"
        selected_list = pd.read_csv(list_path) if os.path.exists(list_path) else None
        
        # test.csv読み込み（統合済みデータから）
        features_dir = "/content/drive/MyDrive/MDXQ/features/"
        test_path = f"{features_dir}test_features_latest.csv"
        
        if not os.path.exists(test_path):
            print("❌ test_features_latest.csv が見つかりません")
            print("💡 先に02_feature_engineering_advanced.py でtest.csv処理を実行してください")
            return train_df, None, selected_list
        
        test_df = pd.read_csv(test_path)
        print(f"✅ test特徴量データ: {test_df.shape}")
        
        return train_df, test_df, selected_list
        
    except Exception as e:
        print(f"❌ データ読み込みエラー: {e}")
        return None, None, None

def prepare_features_for_prediction(train_df, test_df, selected_list):
    """予測用特徴量準備"""
    
    print("\n🔧 予測用特徴量準備...")
    
    # 除外列
    exclude_cols = [
        'ID', '顧客ID', '顧客氏名', '基準年月', '基準年月_date',
        'y', 'train_term_1', 'train_term_2', 'train_term_3', 
        'train_term_4', 'train_term_5', 'train_term_6',
        'test_term_1', 'test_term_2', 'test_term_3', 
        'test_term_4', 'test_term_5', 'test_term_6',
        '翌月_購入', '翌月_売却', '翌々月_購入', '翌々月_売却'
    ]
    
    # 統計的選定特徴量使用
    if selected_list is not None:
        feature_names = selected_list['feature'].tolist()
        available_features = [f for f in feature_names if f in train_df.columns and f in test_df.columns]
        print(f"    統計的選定特徴量: {len(available_features)}件使用")
    else:
        # フォールバック：共通特徴量使用
        train_features = [col for col in train_df.columns if col not in exclude_cols]
        test_features = [col for col in test_df.columns if col not in exclude_cols]
        available_features = list(set(train_features) & set(test_features))
        print(f"    共通特徴量: {len(available_features)}件使用")
    
    # 特徴量データ準備
    X_train_all = train_df[available_features].copy()
    X_test_all = test_df[available_features].copy()
    
    # 欠損値処理
    numeric_features = X_train_all.select_dtypes(include=[np.number]).columns
    categorical_features = X_train_all.select_dtypes(exclude=[np.number]).columns
    
    # 数値特徴量：中央値補完
    train_median = X_train_all[numeric_features].median()
    X_train_all[numeric_features] = X_train_all[numeric_features].fillna(train_median)
    X_test_all[numeric_features] = X_test_all[numeric_features].fillna(train_median)
    
    # カテゴリカル特徴量：最頻値補完
    for col in categorical_features:
        train_mode = X_train_all[col].mode()
        fill_value = train_mode[0] if len(train_mode) > 0 else 'unknown'
        X_train_all[col] = X_train_all[col].fillna(fill_value)
        X_test_all[col] = X_test_all[col].fillna(fill_value)
    
    # カテゴリカル変数をダミー化
    if len(categorical_features) > 0:
        # trainでダミー化
        X_train_dummies = pd.get_dummies(X_train_all, columns=categorical_features, drop_first=True)
        
        # testでダミー化（trainと同じ列構成にする）
        X_test_dummies = pd.get_dummies(X_test_all, columns=categorical_features, drop_first=True)
        
        # 列を統一
        train_cols = set(X_train_dummies.columns)
        test_cols = set(X_test_dummies.columns)
        
        # 不足列を0で補完
        missing_in_test = train_cols - test_cols
        for col in missing_in_test:
            X_test_dummies[col] = 0
        
        missing_in_train = test_cols - train_cols
        for col in missing_in_train:
            X_train_dummies[col] = 0
        
        # 列順序統一
        common_cols = sorted(train_cols | test_cols)
        X_train_all = X_train_dummies[common_cols]
        X_test_all = X_test_dummies[common_cols]
        
        print(f"    ダミー化後特徴量: {len(common_cols)}件")
    
    print(f"✅ 最終特徴量準備完了")
    print(f"    train: {X_train_all.shape}")
    print(f"    test: {X_test_all.shape}")
    
    return X_train_all, X_test_all, available_features

# =============================================================================
# 3. 期間別モデル訓練・予測
# =============================================================================

def train_period_models(train_df, X_train_all):
    """期間別XGBoostモデル訓練"""
    
    print("\n🤖 期間別XGBoostモデル訓練...")
    
    period_models = {}
    
    for period in range(1, 7):
        print(f"\n📊 期間{period} モデル訓練中...")
        
        train_col = f'train_term_{period}'
        if train_col not in train_df.columns:
            print(f"⚠️ {train_col}列が見つかりません")
            continue
        
        # 期間データ抽出
        period_mask = train_df[train_col] == 1
        X_period = X_train_all[period_mask]
        y_period = train_df.loc[period_mask, 'y']
        
        if len(X_period) == 0:
            print(f"⚠️ 期間{period}: データが空です")
            continue
        
        print(f"    データ: {len(X_period):,}件")
        print(f"    取引率: {y_period.mean():.3f}")
        
        # SMOTE適用
        try:
            smote = SMOTE(
                sampling_strategy=0.3 / 0.7,  # 30%目標
                random_state=42,
                k_neighbors=min(5, y_period.sum() - 1)
            )
            X_period_smote, y_period_smote = smote.fit_resample(X_period, y_period)
            
            smote_ratio = y_period_smote.mean()
            print(f"    SMOTE後比率: {smote_ratio:.3f}")
            
        except Exception as e:
            print(f"    SMOTE失敗: {e}")
            X_period_smote, y_period_smote = X_period, y_period
        
        # XGBoostモデル訓練
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss',
            verbosity=0
        )
        
        model.fit(X_period_smote, y_period_smote)
        
        # 訓練性能確認
        y_pred_proba = model.predict_proba(X_period)[:, 1]
        train_auc = roc_auc_score(y_period, y_pred_proba)
        print(f"    訓練AUC: {train_auc:.3f}")
        
        period_models[period] = {
            'model': model,
            'train_auc': train_auc,
            'train_samples': len(X_period),
            'positive_ratio': y_period.mean()
        }
    
    print(f"✅ 期間別モデル訓練完了: {len(period_models)}期間")
    return period_models

def predict_test_periods(test_df, X_test_all, period_models):
    """test.csv期間別予測実行"""
    
    print("\n🔮 test.csv期間別予測実行...")
    
    period_predictions = {}
    
    for period, model_info in period_models.items():
        print(f"\n📊 期間{period} 予測中...")
        
        test_col = f'test_term_{period}'
        if test_col not in test_df.columns:
            print(f"⚠️ {test_col}列が見つかりません")
            continue
        
        # 期間データ抽出
        period_mask = test_df[test_col] == 1
        X_test_period = X_test_all[period_mask]
        test_ids = test_df.loc[period_mask, 'ID'] if 'ID' in test_df.columns else test_df.loc[period_mask].index
        
        if len(X_test_period) == 0:
            print(f"⚠️ 期間{period}: testデータが空です")
            continue
        
        print(f"    予測対象: {len(X_test_period):,}件")
        
        # 予測実行
        model = model_info['model']
        y_pred_proba = model.predict_proba(X_test_period)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        # 予測統計
        pred_ratio = y_pred.mean()
        prob_stats = {
            'mean': y_pred_proba.mean(),
            'std': y_pred_proba.std(),
            'min': y_pred_proba.min(),
            'max': y_pred_proba.max()
        }
        
        print(f"    予測比率: {pred_ratio:.3f}")
        print(f"    確率統計: 平均={prob_stats['mean']:.3f}, 範囲=[{prob_stats['min']:.3f}, {prob_stats['max']:.3f}]")
        
        period_predictions[period] = {
            'ids': test_ids.tolist(),
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'pred_ratio': pred_ratio,
            'prob_stats': prob_stats,
            'sample_count': len(X_test_period)
        }
    
    print(f"✅ 期間別予測完了: {len(period_predictions)}期間")
    return period_predictions

# =============================================================================
# 4. 結果統合・分析
# =============================================================================

def create_submission_format(period_predictions, test_df):
    """sample_submit.csv形式の結果作成"""
    
    print("\n📋 submission形式結果作成...")
    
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
            final_prediction = 1 if avg_probability >= 0.5 else 0
            confidence = len(id_predictions)  # 予測に参加した期間数
        else:
            # 予測対象外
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
    
    print(f"✅ submission結果作成完了: {len(submission_df)}件")
    print(f"    予測=1: {submission_df['prediction'].sum():,}件 ({submission_df['prediction'].mean():.3f})")
    print(f"    平均確率: {submission_df['probability'].mean():.3f}")
    print(f"    平均信頼度: {submission_df['confidence'].mean():.1f}")
    
    return submission_df

def analyze_prediction_results(period_predictions, submission_df):
    """予測結果分析"""
    
    print("\n📊 予測結果分析...")
    
    # 期間別予測統計
    print(f"\n🔍 期間別予測統計:")
    for period, pred_info in period_predictions.items():
        print(f"    期間{period}: 対象={pred_info['sample_count']:,}件, "
              f"予測率={pred_info['pred_ratio']:.3f}, "
              f"平均確率={pred_info['prob_stats']['mean']:.3f}")
    
    # 信頼度分布
    confidence_dist = submission_df['confidence'].value_counts().sort_index()
    print(f"\n📈 信頼度分布（予測参加期間数）:")
    for conf, count in confidence_dist.items():
        print(f"    {conf}期間: {count:,}件 ({count/len(submission_df)*100:.1f}%)")
    
    # 確率分布
    prob_bins = pd.cut(submission_df['probability'], bins=[0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    prob_dist = prob_bins.value_counts().sort_index()
    print(f"\n📊 確率分布:")
    for bin_range, count in prob_dist.items():
        print(f"    {bin_range}: {count:,}件 ({count/len(submission_df)*100:.1f}%)")

# =============================================================================
# 5. 可視化・レポート
# =============================================================================

def visualize_prediction_results(period_predictions, submission_df):
    """予測結果可視化"""
    
    print("\n📊 予測結果可視化...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 期間別予測率
    periods = list(period_predictions.keys())
    pred_rates = [period_predictions[p]['pred_ratio'] for p in periods]
    
    axes[0, 0].bar(periods, pred_rates, alpha=0.7, color='skyblue')
    axes[0, 0].set_title('期間別予測率')
    axes[0, 0].set_xlabel('期間')
    axes[0, 0].set_ylabel('予測率')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 確率分布
    axes[0, 1].hist(submission_df['probability'], bins=30, alpha=0.7, color='lightgreen')
    axes[0, 1].axvline(x=0.5, color='red', linestyle='--', label='閾値=0.5')
    axes[0, 1].set_title('予測確率分布')
    axes[0, 1].set_xlabel('予測確率')
    axes[0, 1].set_ylabel('頻度')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 信頼度分布
    confidence_counts = submission_df['confidence'].value_counts().sort_index()
    axes[1, 0].bar(confidence_counts.index, confidence_counts.values, alpha=0.7, color='orange')
    axes[1, 0].set_title('信頼度分布（予測参加期間数）')
    axes[1, 0].set_xlabel('予測参加期間数')
    axes[1, 0].set_ylabel('サンプル数')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 期間別サンプル数
    sample_counts = [period_predictions[p]['sample_count'] for p in periods]
    axes[1, 1].bar(periods, sample_counts, alpha=0.7, color='lightcoral')
    axes[1, 1].set_title('期間別予測対象数')
    axes[1, 1].set_xlabel('期間')
    axes[1, 1].set_ylabel('予測対象数')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# =============================================================================
# 6. 結果保存
# =============================================================================

def save_prediction_results(period_predictions, submission_df, period_models):
    """予測結果保存"""
    
    print("\n💾 予測結果保存...")
    
    try:
        # 保存先ディレクトリ
        output_dir = "/content/drive/MyDrive/MDXQ/test_predictions/"
        os.makedirs(output_dir, exist_ok=True)
        
        # タイムスタンプ
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. submission結果保存
        submission_path = f"{output_dir}test_predictions_submission_{timestamp}.csv"
        submission_df.to_csv(submission_path, index=False)
        print(f"✅ submission結果: {submission_path}")
        
        # 2. sample_submit.csv形式保存（確率版・ヘッダーなし）
        sample_submit = submission_df[['ID', 'probability']].copy()
        sample_submit_path = f"{output_dir}sample_submit_{timestamp}.csv"
        sample_submit.to_csv(sample_submit_path, index=False, header=False)
        print(f"✅ sample_submit形式（確率・ヘッダーなし）: {sample_submit_path}")
        
        # 3. 詳細結果保存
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
        detailed_path = f"{output_dir}test_predictions_detailed_{timestamp}.csv"
        detailed_df.to_csv(detailed_path, index=False)
        print(f"✅ 詳細結果: {detailed_path}")
        
        # 4. モデル性能サマリー保存
        model_summary = []
        for period, model_info in period_models.items():
            model_summary.append({
                'period': period,
                'train_auc': model_info['train_auc'],
                'train_samples': model_info['train_samples'],
                'positive_ratio': model_info['positive_ratio']
            })
        
        summary_df = pd.DataFrame(model_summary)
        summary_path = f"{output_dir}model_performance_summary_{timestamp}.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"✅ モデル性能サマリー: {summary_path}")
        
        # 5. 最新版として別名保存
        submission_df.to_csv(f"{output_dir}test_predictions_submission_latest.csv", index=False)
        sample_submit.to_csv(f"{output_dir}sample_submit_latest.csv", index=False, header=False)
        detailed_df.to_csv(f"{output_dir}test_predictions_detailed_latest.csv", index=False)
        summary_df.to_csv(f"{output_dir}model_performance_summary_latest.csv", index=False)
        
        print(f"✅ 予測結果保存完了")
        
        return {
            'output_dir': output_dir,
            'submission_path': submission_path,
            'sample_submit_path': sample_submit_path,
            'detailed_path': detailed_path
        }
        
    except Exception as e:
        print(f"❌ 保存エラー: {e}")
        return None

# =============================================================================
# 7. メイン実行関数
# =============================================================================

def main():
    """メインtest.csv予測実行"""
    
    print(f"\n{'='*80}")
    print(f"🔮 test.csv予測実行開始")
    print(f"{'='*80}")
    
    # ステップ1: データ読み込み
    train_df, test_df, selected_list = load_train_test_data()
    if train_df is None or test_df is None:
        print("❌ データ読み込み失敗")
        return None
    
    # ステップ2: 特徴量準備
    X_train_all, X_test_all, feature_names = prepare_features_for_prediction(
        train_df, test_df, selected_list
    )
    
    # ステップ3: 期間別モデル訓練
    period_models = train_period_models(train_df, X_train_all)
    if len(period_models) == 0:
        print("❌ モデル訓練失敗")
        return None
    
    # ステップ4: test.csv予測実行
    period_predictions = predict_test_periods(test_df, X_test_all, period_models)
    if len(period_predictions) == 0:
        print("❌ 予測実行失敗")
        return None
    
    # ステップ5: 結果統合
    submission_df = create_submission_format(period_predictions, test_df)
    
    # ステップ6: 結果分析
    analyze_prediction_results(period_predictions, submission_df)
    
    # ステップ7: 可視化
    visualize_prediction_results(period_predictions, submission_df)
    
    # ステップ8: 結果保存
    save_result = save_prediction_results(period_predictions, submission_df, period_models)
    
    # 完了サマリー
    print(f"\n{'='*80}")
    print(f"🎉 test.csv予測実行完了")
    print(f"{'='*80}")
    
    print(f"\n📊 予測結果サマリー:")
    print(f"    予測対象: {len(submission_df):,}件")
    print(f"    予測=1: {submission_df['prediction'].sum():,}件 ({submission_df['prediction'].mean():.3f})")
    print(f"    平均確率: {submission_df['probability'].mean():.3f}")
    print(f"    確率範囲: [{submission_df['probability'].min():.3f}, {submission_df['probability'].max():.3f}]")
    print(f"    使用期間: {len(period_predictions)}期間")
    
    print(f"\n🤖 モデル性能:")
    for period, model_info in period_models.items():
        print(f"    期間{period}: AUC={model_info['train_auc']:.3f}")
    
    if save_result:
        print(f"\n💾 保存先: {save_result['output_dir']}")
        print(f"    submission: {save_result['submission_path']}")
        print(f"    sample_submit: {save_result['sample_submit_path']}")
    
    print(f"\n🎯 使用技術:")
    print(f"    ✅ 統計的有意{len(selected_list) if selected_list is not None else 'N/A'}特徴量")
    print(f"    ✅ XGBoost最適モデル")
    print(f"    ✅ SMOTE不均衡対応")
    print(f"    ✅ 期間別予測統合")
    
    # メモリクリーンアップ
    gc.collect()
    
    return {
        'submission_df': submission_df,
        'period_predictions': period_predictions,
        'period_models': period_models,
        'save_result': save_result
    }

# =============================================================================
# 8. 実行
# =============================================================================

if __name__ == "__main__":
    result = main()
    if result:
        print(f"\n🎊 04_test_prediction.py実行完了！")
    else:
        print(f"\n❌ 実行失敗")
