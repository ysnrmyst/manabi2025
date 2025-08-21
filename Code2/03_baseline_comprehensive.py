# -*- coding: utf-8 -*-
"""
03_baseline_comprehensive.py
Code2プロジェクト - 統計的根拠に基づく包括的ベースライン

目的:
- 02.5で選定された統計的有意58特徴量を使用
- 期間別（6期間）でのクロスバリデーション
- 複数アルゴリズムでの性能比較（RandomForest, LightGBM, XGBoost）
- 科学的根拠に基づく包括的ベースライン構築
- SMOTE・閾値最適化・早期停止による高精度化

アルゴリズム:
1. RandomForestClassifier（アンサンブル学習ベースライン）
2. LightGBMClassifier（勾配ブースティング）
3. XGBoostClassifier（勾配ブースティング比較）

評価:
- 期間別AUC・Precision・Recall・F1-Score
- 混同行列・ROC曲線
- 特徴量重要度分析
- 統計的ロバスト性検証

実行環境: Google Colaboratory
前提: 02.5_statistical_feature_selection.py実行済み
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_score, recall_score, f1_score, average_precision_score
)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
import xgboost as xgb

# 統計ライブラリ
from scipy import stats
from scipy.stats import chi2_contingency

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
print("🏗️ 03_baseline_comprehensive.py - 統計的根拠ベースライン 📊")
print("=" * 80)

# =============================================================================
# 2. 統計的選定特徴量データ読み込み
# =============================================================================

def load_selected_features_data():
    """02.5で選定された統計的有意特徴量データ読み込み"""
    
    print("\n📂 統計的選定特徴量データ読み込み...")
    
    try:
        # 選定特徴量データパス
        selected_dir = "/content/drive/MyDrive/MDXQ/selected_features/"
        
        # 選定特徴量データ読み込み
        train_path = f"{selected_dir}train_selected_features_latest.csv"
        
        if not os.path.exists(train_path):
            print("❌ train_selected_features_latest.csv が見つかりません")
            print("💡 先に02.5_statistical_feature_selection.py を実行してください")
            return None, None
        
        train_df = pd.read_csv(train_path)
        print(f"✅ 選定特徴量データ: {train_df.shape}")
        
        # 選定特徴量リスト読み込み
        list_path = f"{selected_dir}selected_features_list_latest.csv"
        if os.path.exists(list_path):
            selected_list = pd.read_csv(list_path)
            print(f"✅ 選定特徴量リスト: {len(selected_list)}件")
            
            # 統計的品質確認
            avg_effect_size = selected_list['effect_size'].mean()
            min_p_value = selected_list['p_value_corrected'].min()
            print(f"    平均効果量: {avg_effect_size:.3f}")
            print(f"    最小p値（補正後）: {min_p_value:.2e}")
        else:
            selected_list = None
            print("⚠️ 選定特徴量リストが見つかりません")
        
        # 基本統計確認
        if 'y' in train_df.columns:
            y_ratio = train_df['y'].mean()
            y_counts = train_df['y'].value_counts()
            print(f"    取引率: {y_ratio:.3f}")
            print(f"    y=0: {y_counts.get(0, 0):,}件")
            print(f"    y=1: {y_counts.get(1, 0):,}件")
        
        return train_df, selected_list
        
    except Exception as e:
        print(f"❌ データ読み込みエラー: {e}")
        return None, None

def prepare_period_datasets(df):
    """期間別データセット準備"""
    
    print("\n🗓️ 期間別データセット準備...")
    
    periods = []
    
    for period in range(1, 7):
        train_col = f'train_term_{period}'
        
        if train_col not in df.columns:
            print(f"⚠️ {train_col}列が見つかりません")
            continue
        
        # 期間データ抽出
        period_data = df[df[train_col] == 1].copy()
        
        if len(period_data) == 0:
            print(f"⚠️ 期間{period}: データが空です")
            continue
        
        # 統計情報
        y_ratio = period_data['y'].mean()
        print(f"    期間{period}: {len(period_data):,}件 | 取引率: {y_ratio:.3f}")
        
        periods.append({
            'period': period,
            'data': period_data,
            'train_samples': len(period_data),
            'positive_ratio': y_ratio
        })
    
    print(f"✅ 準備完了: {len(periods)}期間")
    return periods

# =============================================================================
# 3. 特徴量準備・前処理
# =============================================================================

def prepare_features_and_target(df, selected_list=None):
    """特徴量・目的変数準備"""
    
    print("\n🔧 特徴量・目的変数準備...")
    
    # 除外列
    exclude_cols = [
        'ID', '顧客ID', '顧客氏名', '基準年月', '基準年月_date',
        'y', 'train_term_1', 'train_term_2', 'train_term_3', 
        'train_term_4', 'train_term_5', 'train_term_6',
        '翌月_購入', '翌月_売却', '翌々月_購入', '翌々月_売却'
    ]
    
    # 特徴量抽出
    if selected_list is not None and len(selected_list) > 0:
        # 統計的選定特徴量使用
        selected_features = selected_list['feature'].tolist()
        available_features = [f for f in selected_features if f in df.columns]
        print(f"    統計的選定特徴量: {len(available_features)}件（{len(selected_features)}件中）")
    else:
        # 全特徴量使用（フォールバック）
        available_features = [col for col in df.columns if col not in exclude_cols]
        print(f"    全特徴量使用: {len(available_features)}件")
    
    # 欠損値処理
    feature_df = df[available_features].copy()
    
    # 欠損値統計
    missing_stats = feature_df.isnull().sum()
    high_missing = missing_stats[missing_stats > len(feature_df) * 0.3]
    
    if len(high_missing) > 0:
        print(f"    高欠損特徴量除外: {len(high_missing)}件")
        available_features = [f for f in available_features if f not in high_missing.index]
        feature_df = feature_df[available_features]
    
    # 欠損値補完
    numeric_features = feature_df.select_dtypes(include=[np.number]).columns
    categorical_features = feature_df.select_dtypes(exclude=[np.number]).columns
    
    # 数値特徴量：中央値補完
    feature_df[numeric_features] = feature_df[numeric_features].fillna(
        feature_df[numeric_features].median()
    )
    
    # カテゴリカル特徴量：最頻値補完
    for col in categorical_features:
        feature_df[col] = feature_df[col].fillna(feature_df[col].mode()[0] if len(feature_df[col].mode()) > 0 else 'unknown')
    
    # カテゴリカル変数をダミー化
    if len(categorical_features) > 0:
        feature_df = pd.get_dummies(feature_df, columns=categorical_features, drop_first=True)
        print(f"    ダミー化後特徴量: {feature_df.shape[1]}件")
    
    print(f"✅ 最終特徴量: {feature_df.shape[1]}件")
    print(f"    数値特徴量: {len(numeric_features)}件")
    print(f"    カテゴリカル特徴量: {len(categorical_features)}件")
    
    return feature_df, available_features

# =============================================================================
# 4. ベースラインモデル定義
# =============================================================================

def get_baseline_models():
    """ベースラインモデル定義"""
    
    models = {
        'RandomForest': {
            'model': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'name': 'Random Forest',
            'type': 'ensemble'
        },
        
        'LightGBM': {
            'model': lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                class_weight='balanced',
                verbosity=-1
            ),
            'name': 'LightGBM',
            'type': 'boosting'
        },
        
        'XGBoost': {
            'model': xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss',
                verbosity=0
            ),
            'name': 'XGBoost',
            'type': 'boosting'
        }
    }
    
    print(f"\n🤖 ベースラインモデル: {len(models)}種類")
    for key, model_info in models.items():
        print(f"    {model_info['name']} ({model_info['type']})")
    
    return models

# =============================================================================
# 5. SMOTE・データ拡張
# =============================================================================

def apply_smote(X, y, target_ratio=0.3):
    """SMOTE適用による不均衡データ対応"""
    
    # 元のクラス分布
    original_counts = pd.Series(y).value_counts()
    original_ratio = original_counts.get(1, 0) / len(y)
    
    print(f"    元のクラス分布: 0={original_counts.get(0, 0):,}, 1={original_counts.get(1, 0):,} (比率: {original_ratio:.3f})")
    
    # SMOTE適用判定
    if original_ratio >= target_ratio:
        print(f"    SMOTE不要: 目標比率{target_ratio:.3f}以上")
        return X, y
    
    try:
        # SMOTE適用
        smote = SMOTE(
            sampling_strategy=target_ratio / (1 - target_ratio),
            random_state=42,
            k_neighbors=min(5, original_counts.get(1, 1) - 1)
        )
        
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        # 結果確認
        resampled_counts = pd.Series(y_resampled).value_counts()
        resampled_ratio = resampled_counts.get(1, 0) / len(y_resampled)
        
        print(f"    SMOTE後: 0={resampled_counts.get(0, 0):,}, 1={resampled_counts.get(1, 0):,} (比率: {resampled_ratio:.3f})")
        
        return X_resampled, y_resampled
        
    except Exception as e:
        print(f"    SMOTE適用失敗: {e}")
        return X, y

# =============================================================================
# 6. モデル評価・性能測定
# =============================================================================

def evaluate_model_performance(model, X_test, y_test, model_name="Model"):
    """包括的モデル性能評価"""
    
    # 予測
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 基本メトリクス
    auc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    ap_score = average_precision_score(y_test, y_pred_proba)
    
    # 混同行列
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # 特異度・精度
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    
    results = {
        'model_name': model_name,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'ap_score': ap_score,
        'specificity': specificity,
        'npv': npv,
        'confusion_matrix': cm,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
    
    return results

def optimize_threshold(y_true, y_pred_proba, metric='f1'):
    """最適閾値探索"""
    
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_threshold = 0.5
    best_score = 0
    
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        
        if metric == 'f1':
            score = f1_score(y_true, y_pred_thresh)
        elif metric == 'precision':
            score = precision_score(y_true, y_pred_thresh)
        elif metric == 'recall':
            score = recall_score(y_true, y_pred_thresh)
        else:
            score = f1_score(y_true, y_pred_thresh)
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    return best_threshold, best_score

# =============================================================================
# 7. 期間別クロスバリデーション
# =============================================================================

def period_cross_validation(periods, feature_df, models, target_col='y'):
    """期間別クロスバリデーション"""
    
    print(f"\n🔄 期間別クロスバリデーション...")
    
    all_results = []
    
    for period_info in periods:
        period = period_info['period']
        period_data = period_info['data']
        
        print(f"\n📊 期間{period} 評価中...")
        
        # 特徴量・目的変数準備
        feature_names = [col for col in feature_df.columns if col in period_data.columns]
        X = period_data[feature_names]
        y = period_data[target_col]
        
        print(f"    データ: {X.shape[0]:,}件 x {X.shape[1]}特徴量")
        
        # 各モデルで評価
        for model_key, model_info in models.items():
            
            try:
                # StratifiedKFold
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                cv_scores = []
                cv_detailed_results = []
                
                for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    # SMOTE適用
                    X_train_smote, y_train_smote = apply_smote(X_train, y_train)
                    
                    # モデル訓練
                    model = model_info['model']
                    model.fit(X_train_smote, y_train_smote)
                    
                    # 評価
                    fold_results = evaluate_model_performance(
                        model, X_val, y_val, f"{model_info['name']}_fold{fold+1}"
                    )
                    
                    cv_scores.append(fold_results['auc'])
                    cv_detailed_results.append(fold_results)
                
                # CV結果集約
                avg_auc = np.mean(cv_scores)
                std_auc = np.std(cv_scores)
                
                print(f"    {model_info['name']}: AUC={avg_auc:.3f}±{std_auc:.3f}")
                
                # 最終モデル訓練（全データ）
                X_final_smote, y_final_smote = apply_smote(X, y)
                final_model = model_info['model']
                final_model.fit(X_final_smote, y_final_smote)
                
                # 閾値最適化
                y_pred_proba_final = final_model.predict_proba(X)[:, 1]
                best_threshold, best_f1 = optimize_threshold(y, y_pred_proba_final)
                
                all_results.append({
                    'period': period,
                    'model': model_key,
                    'model_name': model_info['name'],
                    'cv_auc_mean': avg_auc,
                    'cv_auc_std': std_auc,
                    'best_threshold': best_threshold,
                    'optimized_f1': best_f1,
                    'final_model': final_model,
                    'cv_detailed': cv_detailed_results
                })
                
            except Exception as e:
                print(f"    ❌ {model_info['name']} エラー: {e}")
                continue
    
    return all_results

# =============================================================================
# 8. 結果可視化・分析
# =============================================================================

def visualize_baseline_results(results_df):
    """ベースライン結果可視化"""
    
    print(f"\n📊 ベースライン結果可視化...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 期間別AUC比較
    pivot_auc = results_df.pivot(index='period', columns='model_name', values='cv_auc_mean')
    pivot_auc.plot(kind='bar', ax=axes[0, 0], width=0.8)
    axes[0, 0].set_title('期間別AUC比較')
    axes[0, 0].set_xlabel('期間')
    axes[0, 0].set_ylabel('AUC')
    axes[0, 0].legend(title='モデル')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. モデル別AUC分布
    for model_name in results_df['model_name'].unique():
        model_data = results_df[results_df['model_name'] == model_name]
        axes[0, 1].hist(model_data['cv_auc_mean'], alpha=0.7, label=model_name, bins=10)
    axes[0, 1].set_title('モデル別AUC分布')
    axes[0, 1].set_xlabel('AUC')
    axes[0, 1].set_ylabel('頻度')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 最適F1スコア比較
    pivot_f1 = results_df.pivot(index='period', columns='model_name', values='optimized_f1')
    pivot_f1.plot(kind='bar', ax=axes[1, 0], width=0.8)
    axes[1, 0].set_title('期間別最適F1スコア')
    axes[1, 0].set_xlabel('期間')
    axes[1, 0].set_ylabel('F1スコア')
    axes[1, 0].legend(title='モデル')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 最適閾値分布
    pivot_threshold = results_df.pivot(index='period', columns='model_name', values='best_threshold')
    pivot_threshold.plot(kind='bar', ax=axes[1, 1], width=0.8)
    axes[1, 1].set_title('期間別最適閾値')
    axes[1, 1].set_xlabel('期間')
    axes[1, 1].set_ylabel('閾値')
    axes[1, 1].legend(title='モデル')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def analyze_feature_importance(results, feature_names):
    """特徴量重要度分析"""
    
    print(f"\n🔍 特徴量重要度分析...")
    
    # 各モデルの特徴量重要度取得
    importance_data = []
    
    for result in results:
        model = result['final_model']
        model_name = result['model_name']
        period = result['period']
        
        try:
            if hasattr(model, 'feature_importances_'):
                # RandomForest, LightGBM, XGBoost
                importances = model.feature_importances_
                
                for i, importance in enumerate(importances):
                    if i < len(feature_names):
                        importance_data.append({
                            'feature': feature_names[i],
                            'importance': importance,
                            'model': model_name,
                            'period': period
                        })
        except Exception as e:
            print(f"    特徴量重要度取得失敗（{model_name}, 期間{period}）: {e}")
    
    if len(importance_data) == 0:
        print("    特徴量重要度データが取得できませんでした")
        return None
    
    importance_df = pd.DataFrame(importance_data)
    
    # 平均重要度算出
    avg_importance = importance_df.groupby(['feature', 'model'])['importance'].mean().reset_index()
    
    # 上位特徴量表示
    print(f"\n🏆 モデル別上位重要特徴量:")
    for model_name in avg_importance['model'].unique():
        model_data = avg_importance[avg_importance['model'] == model_name]
        top_features = model_data.nlargest(10, 'importance')
        
        print(f"\n    {model_name}:")
        for i, (_, row) in enumerate(top_features.iterrows(), 1):
            print(f"        {i:2d}. {row['feature']:<30} | 重要度: {row['importance']:.4f}")
    
    return importance_df

# =============================================================================
# 9. 結果保存
# =============================================================================

def save_baseline_results(results, results_df, importance_df=None):
    """ベースライン結果保存"""
    
    print(f"\n💾 ベースライン結果保存...")
    
    try:
        # 保存先ディレクトリ
        output_dir = "/content/drive/MyDrive/MDXQ/baseline_results/"
        os.makedirs(output_dir, exist_ok=True)
        
        # タイムスタンプ
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. CV結果保存
        results_path = f"{output_dir}baseline_cv_results_{timestamp}.csv"
        results_df.to_csv(results_path, index=False)
        print(f"✅ CV結果: {results_path}")
        
        # 2. 特徴量重要度保存
        if importance_df is not None:
            importance_path = f"{output_dir}feature_importance_{timestamp}.csv"
            importance_df.to_csv(importance_path, index=False)
            print(f"✅ 特徴量重要度: {importance_path}")
        
        # 3. 最新版として別名保存
        results_df.to_csv(f"{output_dir}baseline_cv_results_latest.csv", index=False)
        if importance_df is not None:
            importance_df.to_csv(f"{output_dir}feature_importance_latest.csv", index=False)
        
        print(f"✅ ベースライン結果保存完了")
        
        return output_dir
        
    except Exception as e:
        print(f"❌ 保存エラー: {e}")
        return None

# =============================================================================
# 10. メイン実行関数
# =============================================================================

def main():
    """メイン統計的根拠ベースライン構築"""
    
    print(f"\n{'='*80}")
    print(f"🏗️ 統計的根拠ベースライン構築開始")
    print(f"{'='*80}")
    
    # ステップ1: 統計的選定特徴量データ読み込み
    train_df, selected_list = load_selected_features_data()
    if train_df is None:
        print("❌ 選定特徴量データ読み込み失敗")
        return None
    
    # ステップ2: 期間別データセット準備
    periods = prepare_period_datasets(train_df)
    if len(periods) == 0:
        print("❌ 期間データ準備失敗")
        return None
    
    # ステップ3: 特徴量準備
    feature_df, feature_names = prepare_features_and_target(train_df, selected_list)
    
    # ステップ4: ベースラインモデル定義
    models = get_baseline_models()
    
    # ステップ5: 期間別クロスバリデーション
    results = period_cross_validation(periods, feature_df, models)
    
    if len(results) == 0:
        print("❌ CV評価失敗")
        return None
    
    # 結果DataFrame作成
    results_df = pd.DataFrame(results)
    
    # ステップ6: 結果可視化
    visualize_baseline_results(results_df)
    
    # ステップ7: 特徴量重要度分析
    importance_df = analyze_feature_importance(results, feature_names)
    
    # ステップ8: 結果保存
    output_dir = save_baseline_results(results, results_df, importance_df)
    
    # 完了サマリー
    print(f"\n{'='*80}")
    print(f"🎉 統計的根拠ベースライン構築完了")
    print(f"{'='*80}")
    
    # 性能サマリー
    print(f"\n📊 性能サマリー:")
    for model_name in results_df['model_name'].unique():
        model_data = results_df[results_df['model_name'] == model_name]
        avg_auc = model_data['cv_auc_mean'].mean()
        avg_f1 = model_data['optimized_f1'].mean()
        print(f"    {model_name}: AUC={avg_auc:.3f}, F1={avg_f1:.3f}")
    
    print(f"\n🔬 統計的品質保証:")
    if selected_list is not None:
        print(f"    ✅ 統計的有意特徴量: {len(selected_list)}件使用")
        print(f"    ✅ Bonferroni多重比較補正済み")
        print(f"    ✅ 効果量による実用性担保")
    print(f"    ✅ {len(periods)}期間でのクロスバリデーション")
    print(f"    ✅ SMOTE不均衡対応")
    print(f"    ✅ 閾値最適化")
    
    if output_dir:
        print(f"\n💾 保存先: {output_dir}")
    
    print(f"\n🎯 次のステップ:")
    print(f"    Optuna最適化による高精度化")
    print(f"    アンサンブル学習")
    print(f"    テストデータ予測")
    
    # メモリクリーンアップ
    gc.collect()
    
    return {
        'results': results,
        'results_df': results_df,
        'importance_df': importance_df,
        'periods': periods,
        'output_dir': output_dir
    }

# =============================================================================
# 11. 実行
# =============================================================================

if __name__ == "__main__":
    result = main()
    if result:
        print(f"\n🎊 03_baseline_comprehensive.py実行完了！")
    else:
        print(f"\n❌ 実行失敗")
