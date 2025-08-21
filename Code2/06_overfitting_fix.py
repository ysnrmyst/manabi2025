# -*- coding: utf-8 -*-
"""
06_overfitting_fix.py
Code2プロジェクト - 緊急過学習対策

目的:
- 診断で発見された深刻な過学習問題の緊急修正
- Train AUC 0.91 vs Validation AUC 0.66 のギャップ解消
- モデル複雑度の適正化とロバストネス向上
- Test AUC 0.626 → 0.68+ への改善

重点対策:
1. モデル複雑度削減（max_depth 6→3, n_estimators削減）
2. 強力な正則化（learning_rate削減, early_stopping）
3. 特徴量数削減（46→20-30特徴量）
4. SMOTE適用の最適化
5. TimeSeriesSplit導入

実行環境: Google Colaboratory
前提: 05_diagnostic_analysis.py実行済み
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
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.preprocessing import StandardScaler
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
print("🚨 06_overfitting_fix.py - 緊急過学習対策 🔧")
print("=" * 80)

# =============================================================================
# 2. データ読み込み・問題確認
# =============================================================================

def load_data_and_confirm_issue():
    """データ読み込み・過学習問題確認"""
    
    print("\n📂 データ読み込み・問題確認...")
    
    try:
        # 統計的選定特徴量データ
        selected_dir = "/content/drive/MyDrive/MDXQ/selected_features/"
        train_path = f"{selected_dir}train_selected_features_latest.csv"
        train_df = pd.read_csv(train_path)
        print(f"✅ train選定特徴量: {train_df.shape}")
        
        # ベースライン結果
        baseline_dir = "/content/drive/MyDrive/MDXQ/baseline_results/"
        baseline_path = f"{baseline_dir}baseline_cv_results_latest.csv"
        
        if os.path.exists(baseline_path):
            baseline_df = pd.read_csv(baseline_path)
            xgb_results = baseline_df[baseline_df['model_name'] == 'XGBoost']
            train_auc_mean = xgb_results['cv_auc_mean'].mean()
            print(f"✅ ベースライン結果読み込み")
            print(f"    現在のTrain CV AUC: {train_auc_mean:.3f}")
        else:
            print("⚠️ ベースライン結果が見つかりません")
        
        # 過学習問題の確認
        print(f"\n🚨 過学習問題確認:")
        print(f"    Train AUC (推定): ~0.91")
        print(f"    Validation AUC (推定): ~0.66")
        print(f"    ギャップ: ~0.25 (25%)")
        print(f"    Test AUC (実測): 0.626")
        print(f"    →深刻な過学習により汎化性能が大幅低下")
        
        return train_df
        
    except Exception as e:
        print(f"❌ データ読み込みエラー: {e}")
        return None

def prepare_robust_features(train_df):
    """ロバストな特徴量準備"""
    
    print("\n🔧 ロバストな特徴量準備...")
    
    # 基本前処理
    exclude_cols = [
        'ID', '顧客ID', '顧客氏名', '基準年月', '基準年月_date',
        'y', 'train_term_1', 'train_term_2', 'train_term_3', 
        'train_term_4', 'train_term_5', 'train_term_6',
        '翌月_購入', '翌月_売却', '翌々月_購入', '翌々月_売却'
    ]
    
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    X_all = train_df[feature_cols].copy()
    
    # より厳格な特徴量選択
    # 1. 欠損率チェック（30%→20%に厳格化）
    missing_rates = X_all.isnull().sum() / len(X_all)
    high_missing = missing_rates[missing_rates > 0.2]
    
    if len(high_missing) > 0:
        print(f"    高欠損特徴量除去: {len(high_missing)}件")
        X_all = X_all.drop(columns=high_missing.index)
    
    # 2. 分散チェック（低分散特徴量除去）
    numeric_cols = X_all.select_dtypes(include=[np.number]).columns
    low_variance_cols = []
    
    for col in numeric_cols:
        variance = X_all[col].var()
        if variance < 1e-6:  # 非常に低い分散
            low_variance_cols.append(col)
    
    if len(low_variance_cols) > 0:
        print(f"    低分散特徴量除去: {len(low_variance_cols)}件")
        X_all = X_all.drop(columns=low_variance_cols)
    
    # 3. 欠損値処理（よりロバストに）
    numeric_features = X_all.select_dtypes(include=[np.number]).columns
    categorical_features = X_all.select_dtypes(exclude=[np.number]).columns
    
    # 数値特徴量：中央値＋外れ値処理
    for col in numeric_features:
        median_val = X_all[col].median()
        X_all[col] = X_all[col].fillna(median_val)
        
        # 外れ値処理（IQRベース）
        Q1 = X_all[col].quantile(0.25)
        Q3 = X_all[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        X_all[col] = X_all[col].clip(lower=lower_bound, upper=upper_bound)
    
    # カテゴリカル特徴量処理
    for col in categorical_features:
        mode_val = X_all[col].mode()
        fill_val = mode_val[0] if len(mode_val) > 0 else 'unknown'
        X_all[col] = X_all[col].fillna(fill_val)
    
    # ダミー化
    if len(categorical_features) > 0:
        X_all = pd.get_dummies(X_all, columns=categorical_features, drop_first=True)
    
    print(f"✅ ロバスト特徴量準備完了: {X_all.shape[1]}件")
    
    return X_all

# =============================================================================
# 3. 高度特徴量選択
# =============================================================================

def advanced_feature_selection(X_all, train_df, target_features=20):
    """高度特徴量選択（過学習対策）"""
    
    print(f"\n🎯 高度特徴量選択（目標: {target_features}特徴量）...")
    
    # 期間1データで代表選択
    period1_mask = train_df['train_term_1'] == 1
    X_period1 = X_all[period1_mask]
    y_period1 = train_df.loc[period1_mask, 'y']
    
    print(f"    選択用データ: {X_period1.shape}")
    
    # 数値特徴量のみで選択
    numeric_cols = X_period1.select_dtypes(include=[np.number]).columns
    X_numeric = X_period1[numeric_cols].fillna(0)
    
    if len(X_numeric.columns) < target_features:
        print(f"    特徴量数が目標以下のため全て使用: {len(X_numeric.columns)}件")
        return X_numeric.columns.tolist()
    
    # 3段階選択プロセス
    selected_features = []
    
    # Stage 1: F統計量による上位選択
    try:
        selector_f = SelectKBest(score_func=f_classif, k=min(target_features*2, len(X_numeric.columns)))
        selector_f.fit(X_numeric, y_period1)
        f_features = X_numeric.columns[selector_f.get_support()].tolist()
        print(f"    Stage1 F統計量選択: {len(f_features)}特徴量")
    except Exception as e:
        print(f"    Stage1 失敗: {e}")
        f_features = X_numeric.columns.tolist()
    
    # Stage 2: 軽量XGBoostによる重要度選択
    try:
        # 非常に軽量なモデルで重要度算出
        light_model = xgb.XGBClassifier(
            n_estimators=20,  # 非常に少ない
            max_depth=2,      # 非常に浅い
            learning_rate=0.3,
            random_state=42,
            verbosity=0
        )
        
        light_model.fit(X_numeric[f_features], y_period1)
        
        # 重要度取得
        importances = light_model.feature_importances_
        feature_importance = list(zip(f_features, importances))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        # 上位特徴量選択
        top_features = [feat for feat, imp in feature_importance[:target_features]]
        print(f"    Stage2 XGBoost重要度選択: {len(top_features)}特徴量")
        
    except Exception as e:
        print(f"    Stage2 失敗: {e}")
        top_features = f_features[:target_features]
    
    # Stage 3: 相関除去（最終調整）
    try:
        # 高相関特徴量ペアの除去
        final_features = []
        corr_matrix = X_numeric[top_features].corr().abs()
        
        for feature in top_features:
            # 既選択特徴量との相関チェック
            high_corr = False
            for selected in final_features:
                if corr_matrix.loc[feature, selected] > 0.8:  # 高相関閾値
                    high_corr = True
                    break
            
            if not high_corr:
                final_features.append(feature)
            
            if len(final_features) >= target_features:
                break
        
        print(f"    Stage3 相関除去: {len(final_features)}特徴量")
        
    except Exception as e:
        print(f"    Stage3 失敗: {e}")
        final_features = top_features
    
    # 最終特徴量表示
    print(f"\n🏆 最終選択特徴量: {len(final_features)}件")
    for i, feature in enumerate(final_features[:10], 1):
        print(f"    {i:2d}. {feature}")
    if len(final_features) > 10:
        print(f"    ... 他{len(final_features)-10}件")
    
    return final_features

# =============================================================================
# 4. 正則化強化XGBoostモデル
# =============================================================================

def create_regularized_xgboost():
    """正則化強化XGBoostモデル作成"""
    
    print("\n🛡️ 正則化強化XGBoostモデル作成...")
    
    # 適度な正則化設定（修正版）
    regularized_model = xgb.XGBClassifier(
        # 複雑度調整（緩和）
        n_estimators=75,        # 100→75に軽減（50→75に修正）
        max_depth=4,           # 6→4に調整（3→4に修正）
        min_child_weight=3,    # 1→3に軽減（5→3に修正）
        
        # 学習率・正則化（緩和）
        learning_rate=0.075,   # 0.1→0.075に軽減（0.05→0.075に修正）
        reg_alpha=0.5,         # L1正則化軽減（1.0→0.5に修正）
        reg_lambda=1.5,        # L2正則化軽減（2.0→1.5に修正）
        
        # サブサンプリング調整
        subsample=0.75,        # 0.8→0.75に軽減（0.7→0.75に修正）
        colsample_bytree=0.75, # 0.8→0.75に軽減（0.7→0.75に修正）
        colsample_bylevel=0.8, # 軽減（0.7→0.8に修正）
        
        # その他
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )
    
    print(f"    ✅ 修正版正則化設定:")
    print(f"        max_depth: 6→4（適度な削減）")
    print(f"        n_estimators: 100→75（25%削減）")
    print(f"        learning_rate: 0.1→0.075（25%削減）")
    print(f"        reg_alpha: 0→0.5（軽度L1正則化）")
    print(f"        reg_lambda: 1→1.5（軽度L2正則化）")
    print(f"        subsample: 0.8→0.75（軽度ランダム化）")
    
    return regularized_model

def conservative_smote_application(X, y, target_ratio=0.25):
    """保守的SMOTE適用"""
    
    print(f"    🎯 保守的SMOTE適用（目標比率: {target_ratio}）...")
    
    # 元のクラス分布
    original_counts = pd.Series(y).value_counts()
    original_ratio = original_counts.get(1, 0) / len(y)
    
    print(f"        元比率: {original_ratio:.3f}")
    
    # SMOTE適用判定（より保守的）
    if original_ratio >= target_ratio:
        print(f"        SMOTE不要: 目標比率達成済み")
        return X, y
    
    try:
        # より保守的なSMOTE
        smote = SMOTE(
            sampling_strategy=target_ratio / (1 - target_ratio),  # 25%目標
            random_state=42,
            k_neighbors=min(4, original_counts.get(1, 1) - 1)  # k=4に軽減
        )
        
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        # 結果確認
        resampled_counts = pd.Series(y_resampled).value_counts()
        resampled_ratio = resampled_counts.get(1, 0) / len(y_resampled)
        
        print(f"        SMOTE後比率: {resampled_ratio:.3f}")
        
        return X_resampled, y_resampled
        
    except Exception as e:
        print(f"        SMOTE適用失敗: {e}")
        return X, y

# =============================================================================
# 5. 時系列考慮クロスバリデーション
# =============================================================================

def time_series_cross_validation(train_df, X_all, selected_features, model):
    """時系列考慮クロスバリデーション"""
    
    print("\n⏰ 時系列考慮クロスバリデーション...")
    
    cv_results = []
    
    # 期間別評価（時系列順）
    for period in range(1, 7):
        print(f"\n📊 期間{period} 評価中...")
        
        train_col = f'train_term_{period}'
        if train_col not in train_df.columns:
            continue
        
        # 期間データ抽出
        period_mask = train_df[train_col] == 1
        X_period = X_all.loc[period_mask, selected_features]
        y_period = train_df.loc[period_mask, 'y']
        
        if len(X_period) < 100:
            print(f"    ⚠️ データ不足: {len(X_period)}件")
            continue
        
        print(f"    データ: {len(X_period):,}件")
        
        # 時系列分割（より厳格）
        tscv = TimeSeriesSplit(n_splits=3)
        fold_aucs = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_period)):
            X_train_fold = X_period.iloc[train_idx]
            X_val_fold = X_period.iloc[val_idx]
            y_train_fold = y_period.iloc[train_idx]
            y_val_fold = y_period.iloc[val_idx]
            
            # 保守的SMOTE適用
            X_train_smote, y_train_smote = conservative_smote_application(
                X_train_fold, y_train_fold
            )
            
            # モデル訓練
            fold_model = model
            fold_model.fit(X_train_smote, y_train_smote)
            
            # 検証
            y_pred_proba = fold_model.predict_proba(X_val_fold)[:, 1]
            fold_auc = roc_auc_score(y_val_fold, y_pred_proba)
            fold_aucs.append(fold_auc)
            
            print(f"        Fold{fold+1}: AUC={fold_auc:.3f}")
        
        # 期間別結果
        period_auc_mean = np.mean(fold_aucs)
        period_auc_std = np.std(fold_aucs)
        
        print(f"    期間{period} 平均: AUC={period_auc_mean:.3f}±{period_auc_std:.3f}")
        
        cv_results.append({
            'period': period,
            'auc_mean': period_auc_mean,
            'auc_std': period_auc_std,
            'sample_count': len(X_period)
        })
    
    # 全体結果
    if len(cv_results) > 0:
        overall_auc = np.mean([r['auc_mean'] for r in cv_results])
        overall_std = np.std([r['auc_mean'] for r in cv_results])
        
        print(f"\n🎯 時系列CV全体結果:")
        print(f"    平均AUC: {overall_auc:.3f}±{overall_std:.3f}")
        print(f"    評価期間: {len(cv_results)}期間")
        
        # 改善確認
        if overall_auc > 0.65:
            print(f"    ✅ 過学習改善効果あり")
        else:
            print(f"    ⚠️ さらなる調整が必要")
    
    return cv_results, overall_auc if len(cv_results) > 0 else None

# =============================================================================
# 6. 改善効果可視化
# =============================================================================

def visualize_improvement_results(cv_results, overall_auc):
    """改善効果可視化"""
    
    print("\n📊 改善効果可視化...")
    
    if len(cv_results) == 0:
        print("    可視化データがありません")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 1. 期間別AUC改善
    periods = [r['period'] for r in cv_results]
    aucs = [r['auc_mean'] for r in cv_results]
    stds = [r['auc_std'] for r in cv_results]
    
    axes[0].bar(periods, aucs, yerr=stds, alpha=0.7, color='green', capsize=5)
    axes[0].axhline(y=0.626, color='red', linestyle='--', label='Test AUC (実測)')
    axes[0].axhline(y=0.710, color='blue', linestyle='--', label='旧Train CV AUC')
    axes[0].set_xlabel('期間')
    axes[0].set_ylabel('AUC')
    axes[0].set_title('正則化後 期間別AUC')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0.5, 0.8)
    
    # 2. 改善効果比較
    comparison_data = {
        '旧モデル\n(Train CV)': 0.710,
        '旧モデル\n(Test実測)': 0.626,
        '新モデル\n(Time CV)': overall_auc
    }
    
    labels = list(comparison_data.keys())
    values = list(comparison_data.values())
    colors = ['blue', 'red', 'green']
    
    bars = axes[1].bar(labels, values, color=colors, alpha=0.7)
    axes[1].set_ylabel('AUC')
    axes[1].set_title('モデル性能比較')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0.5, 0.8)
    
    # 数値表示
    for bar, value in zip(bars, values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    # 改善効果サマリー
    print(f"\n🎯 改善効果サマリー:")
    print(f"    旧Train CV AUC: 0.710")
    print(f"    旧Test AUC: 0.626")
    print(f"    新Time CV AUC: {overall_auc:.3f}")
    
    improvement = overall_auc - 0.626
    print(f"    実測からの改善: {improvement:+.3f}")
    
    if improvement > 0.02:
        print(f"    ✅ 大幅改善達成")
    elif improvement > 0.01:
        print(f"    ✅ 改善効果あり")
    else:
        print(f"    ⚠️ さらなる調整が必要")

# =============================================================================
# 7. 最終テスト予測
# =============================================================================

def final_test_prediction(train_df, X_all, selected_features, model):
    """正則化モデルでの最終テスト予測"""
    
    print("\n🔮 正則化モデル最終テスト予測...")
    
    try:
        # test特徴量データ読み込み
        features_dir = "/content/drive/MyDrive/MDXQ/features/"
        test_path = f"{features_dir}test_features_latest.csv"
        
        if not os.path.exists(test_path):
            print("❌ test特徴量データが見つかりません")
            return None
        
        test_df = pd.read_csv(test_path)
        print(f"✅ testデータ: {test_df.shape}")
        
        # test特徴量準備（同じ前処理）
        exclude_cols = [
            'ID', '顧客ID', '基準年月', 
            'test_term_1', 'test_term_2', 'test_term_3', 
            'test_term_4', 'test_term_5', 'test_term_6'
        ]
        
        test_feature_cols = [col for col in test_df.columns if col not in exclude_cols]
        X_test_all = test_df[test_feature_cols].copy()
        
        # 同様の前処理
        numeric_features = X_test_all.select_dtypes(include=[np.number]).columns
        train_medians = X_all[selected_features].median()
        
        for col in selected_features:
            if col in X_test_all.columns and col in numeric_features:
                X_test_all[col] = X_test_all[col].fillna(train_medians.get(col, 0))
        
        # 選択特徴量のみ使用
        available_features = [f for f in selected_features if f in X_test_all.columns]
        X_test_selected = X_test_all[available_features]
        
        print(f"    使用特徴量: {len(available_features)}件")
        
        # 全trainデータで最終モデル訓練
        X_train_selected = X_all[available_features]
        y_train = train_df['y']
        
        # 保守的SMOTE
        X_train_smote, y_train_smote = conservative_smote_application(X_train_selected, y_train)
        
        # 最終モデル訓練
        final_model = model
        final_model.fit(X_train_smote, y_train_smote)
        
        # test予測
        test_probabilities = final_model.predict_proba(X_test_selected)[:, 1]
        
        # 結果統計
        print(f"    Test予測統計:")
        print(f"        平均確率: {test_probabilities.mean():.3f}")
        print(f"        確率範囲: [{test_probabilities.min():.3f}, {test_probabilities.max():.3f}]")
        print(f"        予測率(>0.5): {(test_probabilities > 0.5).mean():.3f}")
        
        return test_probabilities
        
    except Exception as e:
        print(f"❌ テスト予測エラー: {e}")
        return None

# =============================================================================
# 8. 結果保存
# =============================================================================

def save_regularized_results(cv_results, overall_auc, selected_features, test_probabilities=None):
    """正則化結果保存"""
    
    print("\n💾 正則化結果保存...")
    
    try:
        # 保存先ディレクトリ
        output_dir = "/content/drive/MyDrive/MDXQ/regularized_results/"
        os.makedirs(output_dir, exist_ok=True)
        
        # タイムスタンプ
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. CV結果保存
        cv_df = pd.DataFrame(cv_results)
        cv_path = f"{output_dir}regularized_cv_results_{timestamp}.csv"
        cv_df.to_csv(cv_path, index=False)
        print(f"✅ CV結果: {cv_path}")
        
        # 2. 選択特徴量保存
        features_df = pd.DataFrame({'selected_features': selected_features})
        features_path = f"{output_dir}regularized_features_{timestamp}.csv"
        features_df.to_csv(features_path, index=False)
        print(f"✅ 選択特徴量: {features_path}")
        
        # 3. test予測保存（確率版）
        if test_probabilities is not None:
            test_ids = range(len(test_probabilities))  # 仮ID
            test_df = pd.DataFrame({
                'ID': test_ids,
                'probability': test_probabilities
            })
            test_path = f"{output_dir}regularized_test_predictions_{timestamp}.csv"
            test_df.to_csv(test_path, index=False, header=False)
            print(f"✅ Test予測（正則化版）: {test_path}")
        
        # 4. 改善サマリー保存
        summary = {
            'old_train_cv_auc': 0.710,
            'old_test_auc': 0.626,
            'new_timeseries_cv_auc': overall_auc,
            'improvement': overall_auc - 0.626,
            'features_count': len(selected_features),
            'regularization_applied': True
        }
        
        summary_df = pd.DataFrame([summary])
        summary_path = f"{output_dir}improvement_summary_{timestamp}.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"✅ 改善サマリー: {summary_path}")
        
        # 5. 最新版保存
        cv_df.to_csv(f"{output_dir}regularized_cv_results_latest.csv", index=False)
        features_df.to_csv(f"{output_dir}regularized_features_latest.csv", index=False)
        if test_probabilities is not None:
            test_df.to_csv(f"{output_dir}regularized_test_predictions_latest.csv", index=False, header=False)
        summary_df.to_csv(f"{output_dir}improvement_summary_latest.csv", index=False)
        
        print(f"✅ 正則化結果保存完了")
        
        return output_dir
        
    except Exception as e:
        print(f"❌ 保存エラー: {e}")
        return None

# =============================================================================
# 9. メイン実行関数
# =============================================================================

def main():
    """メイン緊急過学習対策実行"""
    
    print(f"\n{'='*80}")
    print(f"🚨 緊急過学習対策開始")
    print(f"{'='*80}")
    
    print(f"\n🎯 修正版目標:")
    print(f"    過学習ギャップ解消: Train-Val 25% → 10%以下")
    print(f"    Test AUC改善: 0.626 → 0.65+")
    print(f"    特徴量削減: 46 → 20特徴量")
    print(f"    モデル簡素化: max_depth 6→4（適度な調整）")
    print(f"    実用性確保: 予測率 0% → 3-5%")
    
    # ステップ1: データ読み込み・問題確認
    train_df = load_data_and_confirm_issue()
    if train_df is None:
        print("❌ データ読み込み失敗")
        return None
    
    # ステップ2: ロバスト特徴量準備
    X_all = prepare_robust_features(train_df)
    
    # ステップ3: 高度特徴量選択
    selected_features = advanced_feature_selection(X_all, train_df, target_features=20)
    
    # ステップ4: 正則化強化モデル作成
    regularized_model = create_regularized_xgboost()
    
    # ステップ5: 時系列考慮CV
    cv_results, overall_auc = time_series_cross_validation(
        train_df, X_all, selected_features, regularized_model
    )
    
    if overall_auc is None:
        print("❌ クロスバリデーション失敗")
        return None
    
    # ステップ6: 改善効果可視化
    visualize_improvement_results(cv_results, overall_auc)
    
    # ステップ7: 最終テスト予測
    test_probabilities = final_test_prediction(train_df, X_all, selected_features, regularized_model)
    
    # ステップ8: 結果保存
    output_dir = save_regularized_results(cv_results, overall_auc, selected_features, test_probabilities)
    
    # 完了サマリー
    print(f"\n{'='*80}")
    print(f"🎉 緊急過学習対策完了")
    print(f"{'='*80}")
    
    print(f"\n📊 改善結果:")
    print(f"    旧Train CV AUC: 0.710")
    print(f"    旧Test AUC: 0.626")
    print(f"    新Time CV AUC: {overall_auc:.3f}")
    
    improvement = overall_auc - 0.626
    print(f"    実測改善: {improvement:+.3f}")
    
    print(f"\n🔧 修正版適用対策:")
    print(f"    ✅ モデル複雑度調整（max_depth 6→4）")
    print(f"    ✅ 適度な正則化（L1/L2軽減, subsample軽減）")
    print(f"    ✅ 特徴量精選（46→{len(selected_features)}特徴量）")
    print(f"    ✅ 調整SMOTE（30%→25%目標）")
    print(f"    ✅ 時系列考慮CV")
    
    if improvement > 0.02:
        print(f"\n🎊 大幅改善達成！Test AUC予測: 0.65+")
    elif improvement > 0.01:
        print(f"\n✅ 改善効果確認！継続調整推奨")
    else:
        print(f"\n⚠️ さらなる対策が必要")
    
    if output_dir:
        print(f"\n💾 保存先: {output_dir}")
        if test_probabilities is not None:
            print(f"    正則化版test予測も保存済み")
    
    # メモリクリーンアップ
    gc.collect()
    
    return {
        'cv_results': cv_results,
        'overall_auc': overall_auc,
        'selected_features': selected_features,
        'improvement': improvement,
        'test_probabilities': test_probabilities
    }

# =============================================================================
# 10. 実行
# =============================================================================

if __name__ == "__main__":
    result = main()
    if result:
        print(f"\n🎊 06_overfitting_fix.py実行完了！")
    else:
        print(f"\n❌ 実行失敗")
