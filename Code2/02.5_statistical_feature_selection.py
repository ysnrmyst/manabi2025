# -*- coding: utf-8 -*-
"""
02.5_statistical_feature_selection.py
Code2プロジェクト - 統計的特徴量選定

目的:
- 02で生成された60+候補特徴量から統計的有意性検定により選定
- y=0（取引なし）vs y=1（取引あり）で統計的に有意な差がある特徴量のみ採用
- Bonferroni多重比較補正によるType I エラー制御
- 効果量（Cohen's d, Cramér's V）による実用性評価
- 科学的根拠に基づく特徴量セット構築

統計手法:
- 連続値特徴量: t検定（正規分布）/ Mann-Whitney U検定（非正規分布）
- カテゴリカル特徴量: カイ二乗検定
- 多重比較補正: Bonferroni補正
- 効果量算出: Cohen's d / Cramér's V

実行環境: Google Colaboratory
前提: 02_feature_engineering_advanced.py実行済み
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

# 統計ライブラリ
from scipy import stats
from scipy.stats import chi2_contingency, shapiro, normaltest
from statsmodels.stats.contingency_tables import mcnemar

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
print("🔬 02.5_statistical_feature_selection.py - 統計的特徴量選定 📊")
print("=" * 80)

# =============================================================================
# 2. 特徴量エンジニアリング済みデータ読み込み
# =============================================================================

def load_features_data():
    """02で生成された特徴量データ読み込み"""
    
    print("\n📂 特徴量データ読み込み...")
    
    try:
        # 特徴量データパス
        features_dir = "/content/drive/MyDrive/MDXQ/features/"
        
        # 最新版読み込み
        train_path = f"{features_dir}train_features_latest.csv"
        
        if not os.path.exists(train_path):
            print("❌ train_features_latest.csv が見つかりません")
            print("💡 先に02_feature_engineering_advanced.py を実行してください")
            return None
        
        train_df = pd.read_csv(train_path)
        print(f"✅ train特徴量データ: {train_df.shape}")
        
        # 基本統計確認
        if 'y' in train_df.columns:
            y_ratio = train_df['y'].mean()
            print(f"    取引率: {y_ratio:.3f}")
            
            # y=0, y=1のサンプル数確認
            y_counts = train_df['y'].value_counts()
            print(f"    y=0: {y_counts.get(0, 0):,}件")
            print(f"    y=1: {y_counts.get(1, 0):,}件")
        
        return train_df
        
    except Exception as e:
        print(f"❌ データ読み込みエラー: {e}")
        return None

# =============================================================================
# 3. 特徴量タイプ判定・前処理
# =============================================================================

def classify_and_prepare_features(df, target_col='y'):
    """特徴量タイプ判定・前処理"""
    
    print("\n🔍 特徴量タイプ判定・前処理...")
    
    # 除外する特徴量（ID、名称、日付等）
    exclude_cols = [
        'ID', '顧客ID', '顧客氏名', '基準年月', '基準年月_date',
        target_col, 'train_term_1', 'train_term_2', 'train_term_3', 
        'train_term_4', 'train_term_5', 'train_term_6',
        '翌月_購入', '翌月_売却', '翌々月_購入', '翌々月_売却'
    ]
    
    # 候補特徴量抽出
    candidate_features = [col for col in df.columns if col not in exclude_cols]
    
    print(f"    候補特徴量: {len(candidate_features)}件")
    
    # 特徴量分類
    continuous_features = []
    categorical_features = []
    
    for feature in candidate_features:
        if feature not in df.columns:
            continue
            
        # 欠損率チェック
        missing_rate = df[feature].isnull().sum() / len(df)
        if missing_rate > 0.5:  # 50%以上欠損は除外
            print(f"    除外（高欠損率）: {feature} ({missing_rate:.1%})")
            continue
        
        # データ型・ユニーク値数による分類
        if df[feature].dtype in ['object', 'category']:
            categorical_features.append(feature)
        elif df[feature].dtype in ['int64', 'float64']:
            unique_count = df[feature].nunique()
            if unique_count <= 10 and set(df[feature].dropna().unique()).issubset({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}):
                # 0-9の整数値で10以下のユニーク値→カテゴリカル
                categorical_features.append(feature)
            else:
                # 連続値
                continuous_features.append(feature)
    
    print(f"    連続値特徴量: {len(continuous_features)}件")
    print(f"    カテゴリカル特徴量: {len(categorical_features)}件")
    
    return continuous_features, categorical_features

# =============================================================================
# 4. 統計的有意性検定関数
# =============================================================================

def test_continuous_feature(df, feature, target_col='y'):
    """連続値特徴量の統計検定"""
    
    # グループ分割
    group0 = df[df[target_col] == 0][feature].dropna()
    group1 = df[df[target_col] == 1][feature].dropna()
    
    if len(group0) < 5 or len(group1) < 5:
        return {
            'feature': feature,
            'test_type': 'insufficient_data',
            'statistic': np.nan,
            'p_value': 1.0,
            'effect_size': 0,
            'group0_mean': np.nan,
            'group1_mean': np.nan,
            'group0_std': np.nan,
            'group1_std': np.nan
        }
    
    # 正規性検定（サンプル数に応じて）
    normal0 = normal1 = False
    
    if len(group0) >= 8:
        _, p_norm0 = normaltest(group0)
        normal0 = p_norm0 > 0.05
    
    if len(group1) >= 8:
        _, p_norm1 = normaltest(group1)
        normal1 = p_norm1 > 0.05
    
    # 適切な検定選択
    if normal0 and normal1:
        # 両群正規分布→t検定
        try:
            statistic, p_value = stats.ttest_ind(group0, group1, equal_var=False)
            test_type = 't-test'
        except:
            statistic, p_value = stats.mannwhitneyu(group0, group1, alternative='two-sided')
            test_type = 'Mann-Whitney U (fallback)'
    else:
        # 非正規分布→Mann-Whitney U検定
        try:
            statistic, p_value = stats.mannwhitneyu(group0, group1, alternative='two-sided')
            test_type = 'Mann-Whitney U'
        except:
            # フォールバック
            statistic, p_value = stats.ranksums(group0, group1)
            test_type = 'Wilcoxon rank-sum'
    
    # 効果量（Cohen's d）
    pooled_std = np.sqrt(((len(group0) - 1) * group0.var() + (len(group1) - 1) * group1.var()) / 
                        (len(group0) + len(group1) - 2))
    if pooled_std > 0:
        cohens_d = abs(group0.mean() - group1.mean()) / pooled_std
    else:
        cohens_d = 0
    
    return {
        'feature': feature,
        'test_type': test_type,
        'statistic': statistic,
        'p_value': p_value,
        'effect_size': cohens_d,
        'group0_mean': group0.mean(),
        'group1_mean': group1.mean(),
        'group0_std': group0.std(),
        'group1_std': group1.std()
    }

def test_categorical_feature(df, feature, target_col='y'):
    """カテゴリカル特徴量の統計検定"""
    
    try:
        # クロス集計表作成
        contingency_table = pd.crosstab(df[feature], df[target_col])
        
        # 最小期待度数チェック
        if contingency_table.min().min() < 5:
            # 期待度数が5未満→正確検定またはスキップ
            if contingency_table.shape == (2, 2):
                # 2x2表→Fisher正確検定
                from scipy.stats import fisher_exact
                _, p_value = fisher_exact(contingency_table)
                test_type = 'Fisher exact'
                chi2_stat = np.nan
            else:
                # その他→検定不適
                return {
                    'feature': feature,
                    'test_type': 'low_frequency',
                    'statistic': np.nan,
                    'p_value': 1.0,
                    'effect_size': 0,
                    'contingency_table': contingency_table
                }
        else:
            # カイ二乗検定
            chi2_stat, p_value, dof, expected = chi2_contingency(contingency_table)
            test_type = 'Chi-square'
        
        # 効果量（Cramér's V）
        n = contingency_table.sum().sum()
        cramers_v = np.sqrt(chi2_stat / (n * (min(contingency_table.shape) - 1)))
        
        return {
            'feature': feature,
            'test_type': test_type,
            'statistic': chi2_stat if test_type == 'Chi-square' else np.nan,
            'p_value': p_value,
            'effect_size': cramers_v,
            'contingency_table': contingency_table
        }
        
    except Exception as e:
        print(f"    カテゴリカル検定エラー（{feature}）: {e}")
        return {
            'feature': feature,
            'test_type': 'error',
            'statistic': np.nan,
            'p_value': 1.0,
            'effect_size': 0,
            'contingency_table': None
        }

# =============================================================================
# 5. 統計的特徴量選定メイン処理
# =============================================================================

def statistical_feature_selection(df, target_col='y', significance_level=0.05, min_effect_size=0.1):
    """統計的特徴量選定メイン処理"""
    
    print(f"\n🔬 統計的特徴量選定実行...")
    print(f"    有意水準: {significance_level}")
    print(f"    最小効果量: {min_effect_size}")
    
    # 特徴量分類
    continuous_features, categorical_features = classify_and_prepare_features(df, target_col)
    
    # 全結果格納
    all_results = []
    
    # 連続値特徴量検定
    print(f"\n📊 連続値特徴量検定中...")
    for i, feature in enumerate(continuous_features, 1):
        if i % 10 == 0:
            print(f"    進捗: {i}/{len(continuous_features)}")
        
        result = test_continuous_feature(df, feature, target_col)
        all_results.append(result)
    
    # カテゴリカル特徴量検定
    print(f"\n📋 カテゴリカル特徴量検定中...")
    for i, feature in enumerate(categorical_features, 1):
        if i % 10 == 0:
            print(f"    進捗: {i}/{len(categorical_features)}")
        
        result = test_categorical_feature(df, feature, target_col)
        all_results.append(result)
    
    # 結果をDataFrameに変換
    results_df = pd.DataFrame(all_results)
    
    print(f"\n✅ 統計検定完了: {len(all_results)}特徴量")
    
    # Bonferroni多重比較補正
    valid_p_values = results_df['p_value'].dropna()
    results_df['p_value_corrected'] = results_df['p_value'] * len(valid_p_values)
    results_df['p_value_corrected'] = np.minimum(results_df['p_value_corrected'], 1.0)
    
    # 統計的有意性判定
    results_df['significant'] = (
        (results_df['p_value_corrected'] < significance_level) & 
        (results_df['effect_size'] >= min_effect_size)
    )
    
    # 有意な特徴量抽出
    significant_features = results_df[results_df['significant']].copy()
    significant_features = significant_features.sort_values('effect_size', ascending=False)
    
    print(f"\n🎯 選定結果:")
    print(f"    候補特徴量: {len(results_df)}件")
    print(f"    統計的有意: {len(significant_features)}件")
    print(f"    選定率: {len(significant_features)/len(results_df)*100:.1f}%")
    
    return results_df, significant_features

# =============================================================================
# 6. 結果可視化・分析
# =============================================================================

def visualize_selection_results(results_df, significant_features):
    """選定結果の可視化"""
    
    print(f"\n📊 選定結果可視化...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. p値分布
    axes[0, 0].hist(results_df['p_value'].dropna(), bins=50, alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(x=0.05, color='red', linestyle='--', label='α=0.05')
    axes[0, 0].set_xlabel('P-value')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('P-value Distribution')
    axes[0, 0].legend()
    
    # 2. 効果量分布
    axes[0, 1].hist(results_df['effect_size'].dropna(), bins=50, alpha=0.7, edgecolor='black')
    axes[0, 1].axvline(x=0.1, color='red', linestyle='--', label='Min Effect Size')
    axes[0, 1].set_xlabel('Effect Size')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Effect Size Distribution')
    axes[0, 1].legend()
    
    # 3. 検定タイプ分布
    test_type_counts = results_df['test_type'].value_counts()
    axes[1, 0].pie(test_type_counts.values, labels=test_type_counts.index, autopct='%1.1f%%')
    axes[1, 0].set_title('Test Type Distribution')
    
    # 4. 有意性散布図（p値 vs 効果量）
    significant_mask = results_df['significant']
    
    axes[1, 1].scatter(results_df.loc[~significant_mask, 'effect_size'], 
                      results_df.loc[~significant_mask, 'p_value_corrected'],
                      alpha=0.6, label='Non-significant', color='gray')
    
    axes[1, 1].scatter(results_df.loc[significant_mask, 'effect_size'], 
                      results_df.loc[significant_mask, 'p_value_corrected'],
                      alpha=0.8, label='Significant', color='red')
    
    axes[1, 1].axhline(y=0.05, color='red', linestyle='--', alpha=0.5)
    axes[1, 1].axvline(x=0.1, color='red', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Effect Size')
    axes[1, 1].set_ylabel('Corrected P-value')
    axes[1, 1].set_title('Significance Plot')
    axes[1, 1].legend()
    axes[1, 1].set_yscale('log')
    
    plt.tight_layout()
    plt.show()
    
    # 上位有意特徴量表示
    print(f"\n🏆 上位有意特徴量（効果量順）:")
    for i, (_, row) in enumerate(significant_features.head(15).iterrows(), 1):
        print(f"    {i:2d}. {row['feature']:<30} | "
              f"効果量: {row['effect_size']:.3f} | "
              f"検定: {row['test_type']:<15} | "
              f"p値: {row['p_value']:.2e}")

def analyze_feature_categories(significant_features):
    """選定特徴量のカテゴリ分析"""
    
    print(f"\n📋 選定特徴量カテゴリ分析...")
    
    # カテゴリ分類
    category_mapping = {
        'A_customer_profile': ['年齢', '投資経験', '勧誘', '内管', '上司', '親族', '住所', '投資方針'],
        'B_transaction_behavior': ['取引', '平均', '最大', '分散', '最終', '日数', 'ゴール', 'ロスカット', '売却', '損益'],
        'C_product_affinity': ['取得価額', '時価価額', '評価損益', '投資規模', '含み'],
        'D_time_series': ['保有', '商品数', '総額', '基準', '四半期', '年度'],
        'E_market_related': ['日経', '市況', 'ボラティリティ', '変動率']
    }
    
    category_counts = {cat: 0 for cat in category_mapping.keys()}
    
    for _, row in significant_features.iterrows():
        feature_name = row['feature']
        categorized = False
        
        for category, keywords in category_mapping.items():
            if any(keyword in feature_name for keyword in keywords):
                category_counts[category] += 1
                categorized = True
                break
        
        if not categorized:
            category_counts['Other'] = category_counts.get('Other', 0) + 1
    
    print(f"    カテゴリ別選定数:")
    for category, count in category_counts.items():
        if count > 0:
            print(f"        {category}: {count}件")
    
    return category_counts

# =============================================================================
# 7. 選定特徴量保存
# =============================================================================

def save_selected_features(results_df, significant_features, original_df):
    """選定特徴量・結果保存"""
    
    print(f"\n💾 選定結果保存...")
    
    try:
        # 保存先ディレクトリ
        output_dir = "/content/drive/MyDrive/MDXQ/selected_features/"
        os.makedirs(output_dir, exist_ok=True)
        
        # タイムスタンプ
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 統計検定結果保存
        results_path = f"{output_dir}statistical_test_results_{timestamp}.csv"
        results_df.to_csv(results_path, index=False)
        print(f"✅ 統計検定結果: {results_path}")
        
        # 2. 選定特徴量リスト保存
        selected_list_path = f"{output_dir}selected_features_list_{timestamp}.csv"
        significant_features.to_csv(selected_list_path, index=False)
        print(f"✅ 選定特徴量リスト: {selected_list_path}")
        
        # 3. 選定特徴量データ保存
        selected_feature_names = significant_features['feature'].tolist()
        essential_cols = ['ID', '顧客ID', 'y', '基準年月', 'train_term_1', 'train_term_2', 
                         'train_term_3', 'train_term_4', 'train_term_5', 'train_term_6']
        
        # 必須列 + 選定特徴量
        save_cols = [col for col in essential_cols if col in original_df.columns] + selected_feature_names
        selected_data = original_df[save_cols]
        
        selected_data_path = f"{output_dir}train_selected_features_{timestamp}.csv"
        selected_data.to_csv(selected_data_path, index=False)
        print(f"✅ 選定特徴量データ: {selected_data_path}")
        
        # 4. 最新版として別名保存
        results_df.to_csv(f"{output_dir}statistical_test_results_latest.csv", index=False)
        significant_features.to_csv(f"{output_dir}selected_features_list_latest.csv", index=False)
        selected_data.to_csv(f"{output_dir}train_selected_features_latest.csv", index=False)
        
        print(f"✅ 選定結果保存完了")
        
        return {
            'output_dir': output_dir,
            'selected_features': selected_feature_names,
            'selected_data': selected_data
        }
        
    except Exception as e:
        print(f"❌ 保存エラー: {e}")
        return None

# =============================================================================
# 8. メイン実行関数
# =============================================================================

def main():
    """メイン統計的特徴量選定実行"""
    
    print(f"\n{'='*80}")
    print(f"🔬 統計的特徴量選定開始")
    print(f"{'='*80}")
    
    # ステップ1: 特徴量データ読み込み
    train_df = load_features_data()
    if train_df is None:
        print("❌ 特徴量データ読み込み失敗。02を先に実行してください。")
        return None
    
    # ステップ2: 統計的特徴量選定
    results_df, significant_features = statistical_feature_selection(train_df)
    
    # ステップ3: 結果可視化
    visualize_selection_results(results_df, significant_features)
    
    # ステップ4: カテゴリ分析
    category_counts = analyze_feature_categories(significant_features)
    
    # ステップ5: 結果保存
    save_result = save_selected_features(results_df, significant_features, train_df)
    
    # 完了サマリー
    print(f"\n{'='*80}")
    print(f"🎉 統計的特徴量選定完了")
    print(f"{'='*80}")
    
    print(f"📊 選定結果サマリー:")
    print(f"    候補特徴量: {len(results_df)}件")
    print(f"    統計的有意: {len(significant_features)}件")
    print(f"    選定率: {len(significant_features)/len(results_df)*100:.1f}%")
    
    print(f"\n🔬 統計的根拠:")
    print(f"    ✅ Bonferroni多重比較補正済み")
    print(f"    ✅ 効果量による実用性評価")
    print(f"    ✅ t検定・Mann-Whitney U・カイ二乗検定")
    print(f"    ✅ 偶然ではない真の差を検出")
    
    if save_result:
        print(f"\n💾 保存先: {save_result['output_dir']}")
        print(f"    選定特徴量数: {len(save_result['selected_features'])}件")
    
    print(f"\n🎯 次のステップ:")
    print(f"    03_baseline_comprehensive.py で統計的根拠ベースライン構築")
    print(f"    選定された特徴量で高精度モデル開発")
    
    # メモリクリーンアップ
    gc.collect()
    
    return {
        'results_df': results_df,
        'significant_features': significant_features,
        'category_counts': category_counts,
        'save_result': save_result
    }

# =============================================================================
# 9. 実行
# =============================================================================

if __name__ == "__main__":
    result = main()
    if result:
        print(f"\n🎊 02.5_statistical_feature_selection.py実行完了！")
    else:
        print(f"\n❌ 実行失敗")
