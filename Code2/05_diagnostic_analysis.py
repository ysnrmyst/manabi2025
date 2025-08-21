# -*- coding: utf-8 -*-
"""
05_diagnostic_analysis.py
Code2プロジェクト - 性能ギャップ診断分析

目的:
- Train AUC 0.710 vs Test AUC 0.626 のギャップ原因特定
- 過学習・汎化性能問題の診断
- 隠れたデータリーケージの検出
- 特徴量の時系列安定性分析
- モデル改善方向の特定

分析項目:
1. 学習・検証曲線分析
2. 特徴量重要度の期間別安定性
3. 予測確率分布の比較
4. 時系列リーケージ検出
5. 交差検証vs実測の詳細比較

実行環境: Google Colaboratory
前提: 03_baseline_comprehensive.py, 04_test_prediction.py実行済み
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
from sklearn.model_selection import learning_curve, validation_curve
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import ks_2samp, chi2_contingency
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
print("🔍 05_diagnostic_analysis.py - 性能ギャップ診断分析 📊")
print("=" * 80)

# =============================================================================
# 2. データ読み込み・準備
# =============================================================================

def load_diagnostic_data():
    """診断用データ読み込み"""
    
    print("\n📂 診断用データ読み込み...")
    
    try:
        # train特徴量データ
        selected_dir = "/content/drive/MyDrive/MDXQ/selected_features/"
        train_path = f"{selected_dir}train_selected_features_latest.csv"
        train_df = pd.read_csv(train_path)
        print(f"✅ train選定特徴量: {train_df.shape}")
        
        # test予測結果
        predictions_dir = "/content/drive/MyDrive/MDXQ/test_predictions/"
        submission_path = f"{predictions_dir}test_predictions_submission_latest.csv"
        
        if os.path.exists(submission_path):
            pred_df = pd.read_csv(submission_path)
            print(f"✅ test予測結果: {pred_df.shape}")
        else:
            pred_df = None
            print("⚠️ test予測結果が見つかりません")
        
        # ベースライン結果
        baseline_dir = "/content/drive/MyDrive/MDXQ/baseline_results/"
        baseline_path = f"{baseline_dir}baseline_cv_results_latest.csv"
        
        if os.path.exists(baseline_path):
            baseline_df = pd.read_csv(baseline_path)
            print(f"✅ ベースライン結果: {baseline_df.shape}")
        else:
            baseline_df = None
            print("⚠️ ベースライン結果が見つかりません")
        
        # 特徴量重要度
        importance_path = f"{baseline_dir}feature_importance_latest.csv"
        if os.path.exists(importance_path):
            importance_df = pd.read_csv(importance_path)
            print(f"✅ 特徴量重要度: {importance_df.shape}")
        else:
            importance_df = None
            print("⚠️ 特徴量重要度が見つかりません")
        
        return train_df, pred_df, baseline_df, importance_df
        
    except Exception as e:
        print(f"❌ データ読み込みエラー: {e}")
        return None, None, None, None

def prepare_diagnostic_features(train_df):
    """診断用特徴量準備"""
    
    print("\n🔧 診断用特徴量準備...")
    
    # 基本的な前処理（03と同様）
    exclude_cols = [
        'ID', '顧客ID', '顧客氏名', '基準年月', '基準年月_date',
        'y', 'train_term_1', 'train_term_2', 'train_term_3', 
        'train_term_4', 'train_term_5', 'train_term_6',
        '翌月_購入', '翌月_売却', '翌々月_購入', '翌々月_売却'
    ]
    
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    X_all = train_df[feature_cols].copy()
    
    # 欠損値処理
    numeric_features = X_all.select_dtypes(include=[np.number]).columns
    categorical_features = X_all.select_dtypes(exclude=[np.number]).columns
    
    X_all[numeric_features] = X_all[numeric_features].fillna(X_all[numeric_features].median())
    
    for col in categorical_features:
        mode_val = X_all[col].mode()
        fill_val = mode_val[0] if len(mode_val) > 0 else 'unknown'
        X_all[col] = X_all[col].fillna(fill_val)
    
    # ダミー化
    if len(categorical_features) > 0:
        X_all = pd.get_dummies(X_all, columns=categorical_features, drop_first=True)
    
    print(f"✅ 最終特徴量: {X_all.shape[1]}件")
    
    return X_all

# =============================================================================
# 3. 学習曲線・検証曲線分析
# =============================================================================

def analyze_learning_curves(train_df, X_all):
    """学習曲線・検証曲線分析"""
    
    print("\n📈 学習曲線・検証曲線分析...")
    
    # 期間1データで代表分析
    period1_mask = train_df['train_term_1'] == 1
    X_period1 = X_all[period1_mask]
    y_period1 = train_df.loc[period1_mask, 'y']
    
    print(f"    期間1データ: {X_period1.shape}")
    
    # XGBoostモデル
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
    
    # SMOTE適用
    try:
        smote = SMOTE(sampling_strategy=0.3/0.7, random_state=42)
        X_smote, y_smote = smote.fit_resample(X_period1, y_period1)
        print(f"    SMOTE後: {X_smote.shape}")
    except:
        X_smote, y_smote = X_period1, y_period1
        print("    SMOTE適用失敗、元データ使用")
    
    # 学習曲線
    try:
        train_sizes = np.linspace(0.1, 1.0, 10)
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X_smote, y_smote, 
            train_sizes=train_sizes,
            cv=3, 
            scoring='roc_auc',
            random_state=42,
            n_jobs=1
        )
        
        # 結果可視化
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # 学習曲線
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        axes[0].plot(train_sizes_abs, train_mean, 'o-', color='blue', label='Training AUC')
        axes[0].fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        axes[0].plot(train_sizes_abs, val_mean, 'o-', color='red', label='Validation AUC')
        axes[0].fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        
        axes[0].set_xlabel('Training Size')
        axes[0].set_ylabel('AUC Score')
        axes[0].set_title('Learning Curve')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 過学習診断
        final_gap = train_mean[-1] - val_mean[-1]
        print(f"    最終AUCギャップ: {final_gap:.3f}")
        
        if final_gap > 0.05:
            print("    ⚠️ 過学習の兆候あり")
        else:
            print("    ✅ 過学習は限定的")
        
    except Exception as e:
        print(f"    学習曲線分析失敗: {e}")
        axes[0].text(0.5, 0.5, 'Learning Curve\nAnalysis Failed', 
                    ha='center', va='center', transform=axes[0].transAxes)
    
    # 検証曲線（max_depth）
    try:
        param_range = [3, 4, 5, 6, 7, 8, 10]
        train_scores_val, val_scores_val = validation_curve(
            xgb.XGBClassifier(random_state=42, verbosity=0),
            X_smote, y_smote,
            param_name='max_depth',
            param_range=param_range,
            cv=3,
            scoring='roc_auc',
            n_jobs=1
        )
        
        train_mean_val = np.mean(train_scores_val, axis=1)
        val_mean_val = np.mean(val_scores_val, axis=1)
        
        axes[1].plot(param_range, train_mean_val, 'o-', color='blue', label='Training AUC')
        axes[1].plot(param_range, val_mean_val, 'o-', color='red', label='Validation AUC')
        axes[1].set_xlabel('max_depth')
        axes[1].set_ylabel('AUC Score')
        axes[1].set_title('Validation Curve (max_depth)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 最適パラメータ
        optimal_idx = np.argmax(val_mean_val)
        optimal_depth = param_range[optimal_idx]
        print(f"    最適max_depth: {optimal_depth}")
        
    except Exception as e:
        print(f"    検証曲線分析失敗: {e}")
        axes[1].text(0.5, 0.5, 'Validation Curve\nAnalysis Failed', 
                    ha='center', va='center', transform=axes[1].transAxes)
    
    plt.tight_layout()
    plt.show()
    
    return {
        'final_gap': final_gap if 'final_gap' in locals() else None,
        'optimal_depth': optimal_depth if 'optimal_depth' in locals() else None
    }

# =============================================================================
# 4. 特徴量安定性・リーケージ分析
# =============================================================================

def analyze_feature_stability(train_df, X_all, importance_df):
    """特徴量の期間別安定性分析"""
    
    print("\n🔍 特徴量安定性・リーケージ分析...")
    
    if importance_df is None:
        print("    特徴量重要度データがありません")
        return None
    
    # 期間別特徴量重要度比較
    period_importance = {}
    
    for period in range(1, 7):
        train_col = f'train_term_{period}'
        if train_col not in train_df.columns:
            continue
        
        period_mask = train_df[train_col] == 1
        X_period = X_all[period_mask]
        y_period = train_df.loc[period_mask, 'y']
        
        if len(X_period) < 100:
            continue
        
        # 簡単な相互情報量計算
        try:
            # 数値特徴量のみ
            numeric_cols = X_period.select_dtypes(include=[np.number]).columns
            X_numeric = X_period[numeric_cols].fillna(0)
            
            if len(X_numeric.columns) > 0:
                mi_scores = mutual_info_classif(X_numeric, y_period, random_state=42)
                period_importance[period] = dict(zip(numeric_cols, mi_scores))
        except Exception as e:
            print(f"    期間{period} 相互情報量計算失敗: {e}")
    
    # 重要度安定性分析
    if len(period_importance) >= 2:
        print(f"    期間別重要度安定性分析: {len(period_importance)}期間")
        
        # 共通特徴量
        common_features = set.intersection(*[set(imp.keys()) for imp in period_importance.values()])
        print(f"    共通特徴量: {len(common_features)}件")
        
        # 上位特徴量の安定性
        stability_scores = {}
        for feature in list(common_features)[:20]:  # 上位20特徴量
            period_ranks = []
            for period, importance in period_importance.items():
                feature_scores = list(importance.values())
                feature_rank = sorted(feature_scores, reverse=True).index(importance[feature]) + 1
                period_ranks.append(feature_rank)
            
            stability_scores[feature] = np.std(period_ranks)
        
        # 最も安定/不安定な特徴量
        stable_features = sorted(stability_scores.items(), key=lambda x: x[1])[:5]
        unstable_features = sorted(stability_scores.items(), key=lambda x: x[1], reverse=True)[:5]
        
        print(f"\n    🎯 最も安定した特徴量:")
        for feature, std in stable_features:
            print(f"        {feature}: ランク標準偏差 {std:.1f}")
        
        print(f"\n    ⚠️ 最も不安定な特徴量:")
        for feature, std in unstable_features:
            print(f"        {feature}: ランク標準偏差 {std:.1f}")
    
    return {
        'period_importance': period_importance,
        'stability_scores': stability_scores if 'stability_scores' in locals() else None
    }

def detect_data_leakage(train_df, X_all):
    """データリーケージ検出"""
    
    print("\n🚨 データリーケージ検出分析...")
    
    suspicious_features = []
    
    # 1. 目的変数との異常に高い相関
    numeric_cols = X_all.select_dtypes(include=[np.number]).columns
    
    for period in range(1, 7):
        train_col = f'train_term_{period}'
        if train_col not in train_df.columns:
            continue
        
        period_mask = train_df[train_col] == 1
        X_period = X_all[period_mask]
        y_period = train_df.loc[period_mask, 'y']
        
        if len(X_period) < 50:
            continue
        
        # 相関分析
        correlations = []
        for col in numeric_cols:
            if col in X_period.columns:
                try:
                    corr = np.corrcoef(X_period[col].fillna(0), y_period)[0, 1]
                    if not np.isnan(corr):
                        correlations.append((col, abs(corr)))
                except:
                    continue
        
        # 異常に高い相関（>0.7）
        high_corr = [item for item in correlations if item[1] > 0.7]
        
        if high_corr:
            print(f"    期間{period} 高相関特徴量:")
            for feature, corr in high_corr[:3]:
                print(f"        {feature}: {corr:.3f}")
                if feature not in suspicious_features:
                    suspicious_features.append(feature)
    
    # 2. 時系列特徴量の不自然なパターン
    time_related_keywords = ['翌月', '翌々月', '未来', 'future', '次期']
    
    for col in X_all.columns:
        for keyword in time_related_keywords:
            if keyword in col:
                print(f"    ⚠️ 時系列リーケージ疑い: {col}")
                if col not in suspicious_features:
                    suspicious_features.append(col)
    
    print(f"\n    🚨 リーケージ疑い特徴量: {len(suspicious_features)}件")
    
    return suspicious_features

# =============================================================================
# 5. 予測分布比較分析
# =============================================================================

def compare_prediction_distributions(baseline_df, pred_df):
    """Train CV vs Test予測分布比較"""
    
    print("\n📊 予測分布比較分析...")
    
    if baseline_df is None or pred_df is None:
        print("    比較データが不足しています")
        return None
    
    # Train CV性能
    train_auc_mean = baseline_df[baseline_df['model_name'] == 'XGBoost']['cv_auc_mean'].mean()
    train_auc_std = baseline_df[baseline_df['model_name'] == 'XGBoost']['cv_auc_std'].mean()
    
    print(f"    Train CV AUC: {train_auc_mean:.3f} ± {train_auc_std:.3f}")
    
    # Test予測分布
    test_prob_mean = pred_df['probability'].mean()
    test_prob_std = pred_df['probability'].std()
    test_pred_rate = pred_df['prediction'].mean()
    
    print(f"    Test予測確率: {test_prob_mean:.3f} ± {test_prob_std:.3f}")
    print(f"    Test予測率: {test_pred_rate:.3f}")
    
    # 分布比較可視化
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Train AUC分布
    baseline_xgb = baseline_df[baseline_df['model_name'] == 'XGBoost']
    axes[0].hist(baseline_xgb['cv_auc_mean'], bins=10, alpha=0.7, color='blue', label='Train CV AUC')
    axes[0].axvline(x=0.626, color='red', linestyle='--', label='Test AUC (実測)')
    axes[0].set_xlabel('AUC')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('AUC Distribution Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Test予測確率分布
    axes[1].hist(pred_df['probability'], bins=50, alpha=0.7, color='green', label='Test Predictions')
    axes[1].axvline(x=test_prob_mean, color='red', linestyle='--', label=f'Mean: {test_prob_mean:.3f}')
    axes[1].set_xlabel('Prediction Probability')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Test Prediction Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # ギャップ分析
    gap = train_auc_mean - 0.626  # 実測AUC
    print(f"\n    📉 性能ギャップ: {gap:.3f}")
    
    if gap > 0.05:
        print("    ❗ 大きな汎化ギャップ - 過学習または分布シフト")
    elif gap > 0.02:
        print("    ⚠️ 中程度のギャップ - 微調整が必要")
    else:
        print("    ✅ 許容範囲のギャップ")
    
    return {
        'train_auc_mean': train_auc_mean,
        'test_auc_actual': 0.626,
        'gap': gap,
        'test_prob_mean': test_prob_mean
    }

# =============================================================================
# 6. 改善提案生成
# =============================================================================

def generate_improvement_recommendations(learning_analysis, stability_analysis, 
                                       suspicious_features, distribution_analysis):
    """改善提案生成"""
    
    print("\n💡 改善提案生成...")
    
    recommendations = []
    
    # 1. 過学習対策
    if learning_analysis and learning_analysis.get('final_gap', 0) > 0.05:
        recommendations.append({
            'category': '過学習対策',
            'priority': 'High',
            'action': 'モデル正則化強化',
            'details': [
                f"max_depth削減: 6 → {learning_analysis.get('optimal_depth', 4)}",
                "learning_rate削減: 0.1 → 0.05",
                "subsample削減: 0.8 → 0.6",
                "early_stopping追加"
            ]
        })
    
    # 2. 特徴量精製
    if len(suspicious_features) > 0:
        recommendations.append({
            'category': '特徴量精製',
            'priority': 'High',
            'action': 'リーケージ特徴量除去',
            'details': [
                f"除去対象: {len(suspicious_features)}特徴量",
                "時系列情報の再検証",
                "統計的有意性の再テスト"
            ]
        })
    
    # 3. 特徴量安定性改善
    if stability_analysis and stability_analysis.get('stability_scores'):
        unstable_count = sum(1 for score in stability_analysis['stability_scores'].values() if score > 5.0)
        if unstable_count > 10:
            recommendations.append({
                'category': '特徴量安定性',
                'priority': 'Medium',
                'action': '不安定特徴量の処理',
                'details': [
                    f"不安定特徴量: {unstable_count}件",
                    "期間別重み付け",
                    "ロバスト正規化"
                ]
            })
    
    # 4. モデルアンサンブル
    if distribution_analysis and distribution_analysis.get('gap', 0) > 0.03:
        recommendations.append({
            'category': 'モデル改善',
            'priority': 'Medium',
            'action': 'アンサンブル学習',
            'details': [
                "XGBoost + LightGBM + RandomForest",
                "重み付きアンサンブル",
                "スタッキング手法"
            ]
        })
    
    # 5. 交差検証戦略
    recommendations.append({
        'category': '検証戦略',
        'priority': 'Medium',
        'action': '時系列考慮CV',
        'details': [
            "TimeSeriesSplit使用",
            "期間別ホールドアウト",
            "分布安定性確認"
        ]
    })
    
    # 提案表示
    print(f"\n📋 改善提案: {len(recommendations)}項目")
    for i, rec in enumerate(recommendations, 1):
        print(f"\n    {i}. {rec['category']} [{rec['priority']}]")
        print(f"       アクション: {rec['action']}")
        for detail in rec['details']:
            print(f"         - {detail}")
    
    return recommendations

# =============================================================================
# 7. メイン実行関数
# =============================================================================

def main():
    """メイン診断分析実行"""
    
    print(f"\n{'='*80}")
    print(f"🔍 性能ギャップ診断分析開始")
    print(f"{'='*80}")
    
    print(f"\n📊 現状確認:")
    print(f"    Train AUC: 0.710 (CV結果)")
    print(f"    Test AUC:  0.626 (実測)")
    print(f"    ギャップ:  -0.084 (-11.8%)")
    
    # ステップ1: データ読み込み
    train_df, pred_df, baseline_df, importance_df = load_diagnostic_data()
    if train_df is None:
        print("❌ データ読み込み失敗")
        return None
    
    # ステップ2: 特徴量準備
    X_all = prepare_diagnostic_features(train_df)
    
    # ステップ3: 学習曲線分析
    learning_analysis = analyze_learning_curves(train_df, X_all)
    
    # ステップ4: 特徴量安定性分析
    stability_analysis = analyze_feature_stability(train_df, X_all, importance_df)
    
    # ステップ5: リーケージ検出
    suspicious_features = detect_data_leakage(train_df, X_all)
    
    # ステップ6: 予測分布比較
    distribution_analysis = compare_prediction_distributions(baseline_df, pred_df)
    
    # ステップ7: 改善提案生成
    recommendations = generate_improvement_recommendations(
        learning_analysis, stability_analysis, suspicious_features, distribution_analysis
    )
    
    # 完了サマリー
    print(f"\n{'='*80}")
    print(f"🎯 診断分析完了")
    print(f"{'='*80}")
    
    print(f"\n🔍 主要発見:")
    if learning_analysis and learning_analysis.get('final_gap'):
        print(f"    過学習度: {learning_analysis['final_gap']:.3f}")
    print(f"    リーケージ疑い: {len(suspicious_features)}特徴量")
    if distribution_analysis:
        print(f"    性能ギャップ: {distribution_analysis.get('gap', 'N/A'):.3f}")
    
    print(f"\n💡 改善方向: {len(recommendations)}提案")
    print(f"    High優先度: {sum(1 for r in recommendations if r['priority'] == 'High')}項目")
    print(f"    Medium優先度: {sum(1 for r in recommendations if r['priority'] == 'Medium')}項目")
    
    # メモリクリーンアップ
    gc.collect()
    
    return {
        'learning_analysis': learning_analysis,
        'stability_analysis': stability_analysis,
        'suspicious_features': suspicious_features,
        'distribution_analysis': distribution_analysis,
        'recommendations': recommendations
    }

# =============================================================================
# 8. 実行
# =============================================================================

if __name__ == "__main__":
    result = main()
    if result:
        print(f"\n🎊 05_diagnostic_analysis.py実行完了！")
    else:
        print(f"\n❌ 実行失敗")
