# -*- coding: utf-8 -*-
"""
特徴量エンジニアリング結果の確認スクリプト
02_feature_engineering_optimized.pyの実行結果を評価

実行環境: Google Colaboratory
作成日: 2024年
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 日本語表示設定
try:
    import japanize_matplotlib
except ImportError:
    pass

plt.rcParams['font.family'] = ['IPAexGothic', 'IPAPGothic', 'Noto Sans CJK JP', 'DejaVu Sans', 'sans-serif']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False

# 警告の非表示
import warnings
warnings.filterwarnings('ignore')

print("=== 特徴量エンジニアリング結果の確認 ===")

# =============================================================================
# 1. 保存ファイルの確認
# =============================================================================

base_dir = '/content/drive/MyDrive/MDXQ/'

print("\n1. 保存ファイルの確認:")
files_to_check = [
    'features_train.csv',
    'features_test.csv', 
    'features_train_scaled.csv',
    'features_test_scaled.csv',
    'target.csv'
]

for file in files_to_check:
    try:
        df = pd.read_csv(base_dir + file)
        print(f"✅ {file}: {df.shape[0]}行 × {df.shape[1]}列")
    except FileNotFoundError:
        print(f"❌ {file}: ファイルが見つかりません")

# =============================================================================
# 2. データの基本情報確認
# =============================================================================

print("\n2. データの基本情報:")

try:
    # 学習データの確認
    train_features = pd.read_csv(base_dir + 'features_train.csv')
    test_features = pd.read_csv(base_dir + 'features_test.csv')
    target = pd.read_csv(base_dir + 'target.csv')
    
    print(f"学習データ: {train_features.shape[0]}行 × {train_features.shape[1]}列")
    print(f"テストデータ: {test_features.shape[0]}行 × {test_features.shape[1]}列")
    print(f"目的変数: {target.shape[0]}行")
    
    # 特徴量数の評価
    feature_count = train_features.shape[1]
    if 20 <= feature_count <= 50:
        print(f"✅ 特徴量数: {feature_count}個（適切）")
    elif feature_count < 20:
        print(f"⚠️ 特徴量数: {feature_count}個（少なめ）")
    else:
        print(f"⚠️ 特徴量数: {feature_count}個（多め）")
        
except Exception as e:
    print(f"❌ データ読み込みエラー: {e}")

# =============================================================================
# 3. 特徴量の詳細分析
# =============================================================================

print("\n3. 特徴量の詳細分析:")

try:
    # 特徴量の種類別分析
    numeric_features = train_features.select_dtypes(include=[np.number]).columns
    categorical_features = train_features.select_dtypes(include=['object']).columns
    
    print(f"数値特徴量: {len(numeric_features)}個")
    print(f"カテゴリ特徴量: {len(categorical_features)}個")
    
    # 重要な特徴量の確認
    important_features = [
        '取得価額', '時価価額', '評価損益', '損益率',
        '投資規模_合成', '投資効率_比率',
        '市場環境_スコア', '市場環境_上昇期',
        '投資規模_市場調整'
    ]
    
    print("\n重要な特徴量の存在確認:")
    for feature in important_features:
        if feature in train_features.columns:
            print(f"✅ {feature}")
        else:
            print(f"❌ {feature} (見つかりません)")
            
except Exception as e:
    print(f"❌ 特徴量分析エラー: {e}")

# =============================================================================
# 4. データ品質の確認
# =============================================================================

print("\n4. データ品質の確認:")

try:
    # 欠損値の確認
    missing_train = train_features.isnull().sum().sum()
    missing_test = test_features.isnull().sum().sum()
    
    print(f"学習データの欠損値: {missing_train}個")
    print(f"テストデータの欠損値: {missing_test}個")
    
    if missing_train == 0 and missing_test == 0:
        print("✅ 欠損値なし（良好）")
    else:
        print("⚠️ 欠損値あり（要確認）")
    
    # 無限値の確認
    inf_train = np.isinf(train_features.select_dtypes(include=[np.number])).sum().sum()
    inf_test = np.isinf(test_features.select_dtypes(include=[np.number])).sum().sum()
    
    print(f"学習データの無限値: {inf_train}個")
    print(f"テストデータの無限値: {inf_test}個")
    
    if inf_train == 0 and inf_test == 0:
        print("✅ 無限値なし（良好）")
    else:
        print("⚠️ 無限値あり（要確認）")
        
except Exception as e:
    print(f"❌ データ品質確認エラー: {e}")

# =============================================================================
# 5. 目的変数の分布確認
# =============================================================================

print("\n5. 目的変数の分布:")

try:
    target_counts = target['y'].value_counts()
    print(f"クラス0: {target_counts[0]}件 ({target_counts[0]/len(target)*100:.1f}%)")
    print(f"クラス1: {target_counts[1]}件 ({target_counts[1]/len(target)*100:.1f}%)")
    
    # クラス不均衡の評価
    imbalance_ratio = target_counts[0] / target_counts[1]
    if 3 <= imbalance_ratio <= 5:
        print("✅ クラス不均衡: 適度（予想通り）")
    elif imbalance_ratio > 5:
        print("⚠️ クラス不均衡: 強い（対策必要）")
    else:
        print("⚠️ クラス不均衡: 弱い（予想外）")
        
except Exception as e:
    print(f"❌ 目的変数確認エラー: {e}")

# =============================================================================
# 6. 相関分析（主要特徴量）
# =============================================================================

print("\n6. 主要特徴量の相関分析:")

try:
    # 主要特徴量の選択
    main_features = ['取得価額', '時価価額', '評価損益', '損益率', '投資規模_合成']
    available_features = [f for f in main_features if f in train_features.columns]
    
    if len(available_features) >= 3:
        correlation_matrix = train_features[available_features].corr()
        
        print("相関行列（主要特徴量）:")
        print(correlation_matrix.round(3))
        
        # 多重共線性の確認
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_value = abs(correlation_matrix.iloc[i, j])
                if corr_value > 0.8:
                    high_corr_pairs.append((correlation_matrix.columns[i], 
                                          correlation_matrix.columns[j], corr_value))
        
        if high_corr_pairs:
            print(f"\n⚠️ 強い相関（0.8以上）: {len(high_corr_pairs)}組")
            for pair in high_corr_pairs:
                print(f"   {pair[0]} ↔ {pair[1]}: {pair[2]:.3f}")
        else:
            print("\n✅ 強い相関なし（良好）")
    else:
        print("❌ 主要特徴量が不足しています")
        
except Exception as e:
    print(f"❌ 相関分析エラー: {e}")

# =============================================================================
# 7. 総合評価
# =============================================================================

print("\n7. 総合評価:")

# 評価項目
evaluation_items = [
    "ファイル保存完了",
    "特徴量数が適切",
    "重要な特徴量が存在",
    "欠損値なし",
    "無限値なし",
    "クラス不均衡が適度",
    "強い相関なし"
]

print("評価項目:")
for item in evaluation_items:
    print(f"□ {item}")

print("\n次のステップ:")
print("1. 03_baseline_model.py を実行")
print("2. ベースラインモデルの構築")
print("3. モデル性能の評価")

print("\n=== 結果確認完了 ===")
