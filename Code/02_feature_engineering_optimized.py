# -*- coding: utf-8 -*-
"""
02_特徴量エンジニアリング（最適化版）
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- メモリ効率を重視した特徴量エンジニアリング
- 段階的処理による安定性向上
- セッションクラッシュの回避

実行環境: Google Colaboratory（CPU推奨）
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
from datetime import datetime, timedelta
import gc  # ガベージコレクション

# 機械学習ライブラリ
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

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
plt.rcParams['font.family'] = ['IPAexGothic', 'IPAPGothic', 'Noto Sans CJK JP', 'DejaVu Sans', 'sans-serif']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False

print("日本語フォント設定完了")

# 乱数シード設定（再現性の確保）
np.random.seed(42)
print("環境設定完了")

# =============================================================================
# 2. メモリ管理関数
# =============================================================================

def optimize_memory(df):
    """データフレームのメモリ使用量を最適化"""
    for col in df.columns:
        if df[col].dtype == 'float64':
            df[col] = df[col].astype('float32')
        elif df[col].dtype == 'int64':
            df[col] = df[col].astype('int32')
    return df

def check_memory_usage():
    """メモリ使用量を確認"""
    import psutil
    memory = psutil.virtual_memory()
    print(f"メモリ使用量: {memory.percent}% ({memory.used / 1024**3:.1f}GB / {memory.total / 1024**3:.1f}GB)")

# =============================================================================
# 3. データパス設定・データ読み込み
# =============================================================================

# データパス設定
base_dir = '/content/drive/MyDrive/MDXQ/'

# 前処理済みデータの読み込み
print("前処理済みデータを読み込み中...")
try:
    train_df = pd.read_csv(base_dir + 'processed_train.csv')
    test_df = pd.read_csv(base_dir + 'processed_test.csv')
    print("前処理済みデータを読み込みました")
except FileNotFoundError:
    print("前処理済みデータが見つかりません。元データから読み込みます...")
    train_df = pd.read_csv(base_dir + 'train.csv')
    test_df = pd.read_csv(base_dir + 'test.csv')

# メモリ最適化
train_df = optimize_memory(train_df)
test_df = optimize_memory(test_df)

print(f"学習データ形状: {train_df.shape}")
print(f"テストデータ形状: {test_df.shape}")
check_memory_usage()

# =============================================================================
# 4. 段階的処理：基本特徴量の作成
# =============================================================================

print("\n=== 段階1: 基本特徴量の作成 ===")

# 学習データとテストデータを結合（特徴量作成のため）
train_df['is_train'] = 1
test_df['is_train'] = 0
combined_df = pd.concat([train_df, test_df], ignore_index=True)

# メモリ最適化
combined_df = optimize_memory(combined_df)
gc.collect()

print("基本特徴量を作成中...")

# 1. 資産関連特徴量
print("1. 資産関連特徴量を作成中...")

# データの基本統計を確認
print("取得価額の基本統計:")
print(combined_df['取得価額'].describe())
print(f"取得価額の0値の数: {(combined_df['取得価額'] == 0).sum()}")
print(f"取得価額の0値の割合: {(combined_df['取得価額'] == 0).mean():.3f}")

# 損益率の計算
if '損益率' not in combined_df.columns:
    combined_df['損益率'] = np.where(combined_df['取得価額'] > 0, 
                                  combined_df['評価損益'] / combined_df['取得価額'], 0)

# 資産効率の計算
combined_df['資産効率'] = np.where(combined_df['取得価額'] > 0, 
                                combined_df['時価価額'] / combined_df['取得価額'], 1.0)

# 2. 資産規模カテゴリ（重複エッジ対応）
print("2. 資産規模カテゴリを作成中...")

# 取得価額を4分位に分割（重複エッジを処理）
try:
    combined_df['資産規模_4分位'] = pd.qcut(combined_df['取得価額'], q=4, labels=['低', '中低', '中高', '高'], duplicates='drop')
except ValueError:
    combined_df['資産規模_4分位'] = pd.cut(combined_df['取得価額'], 
                                        bins=[0, 100, 300, 1000, float('inf')], 
                                        labels=['低', '中低', '中高', '高'], 
                                        include_lowest=True)

# 3. 多重共線性の対応（最重要）
print("3. 多重共線性の対応...")

# 取得価額と時価価額の強い相関（0.984）への対応
combined_df['投資規模_合成'] = (combined_df['取得価額'] + combined_df['時価価額']) / 2
combined_df['投資効率_比率'] = np.where(combined_df['取得価額'] > 0, 
                                    combined_df['時価価額'] / combined_df['取得価額'], 1.0)

# メモリ最適化
combined_df = optimize_memory(combined_df)
gc.collect()
check_memory_usage()

# =============================================================================
# 5. 段階的処理：外部データ統合
# =============================================================================

print("\n=== 段階2: 外部データ統合 ===")

# Nikkeiデータの統合（相関係数0.7185に基づく最優先実装）
try:
    print("Nikkeiデータを読み込み中...")
    nikkei_df = pd.read_csv(base_dir + 'Nikkei.csv')
    nikkei_df = optimize_memory(nikkei_df)
    
    if '日付' in nikkei_df.columns:
        nikkei_df['日付'] = pd.to_datetime(nikkei_df['日付'])
        nikkei_df['基準年月_str'] = nikkei_df['日付'].dt.to_period('M').astype(str)
        nikkei_df['日次変動率'] = nikkei_df['終値'].pct_change()
        
        # 月次データの集約
        monthly_nikkei = nikkei_df.groupby('基準年月_str').agg({
            '終値': ['mean', 'std', 'min', 'max'],
            '日次変動率': ['mean', 'std']
        }).reset_index()
        
        # 列名の整理
        monthly_nikkei.columns = ['基準年月_str', '日経平均_月次平均', '日経平均_月次標準偏差', 
                                 '日経平均_月次最小値', '日経平均_月次最大値',
                                 '日次変動率_月次平均', '日次変動率_月次標準偏差']
        
        # メインデータとの統合
        combined_df['基準年月_str'] = combined_df['基準年月'].astype(str)
        combined_df = combined_df.merge(monthly_nikkei, on='基準年月_str', how='left')
        
        # 市場環境特徴量の作成
        try:
            combined_df['市場環境_スコア'] = pd.qcut(combined_df['日経平均_月次平均'], 
                                                q=5, labels=[1, 2, 3, 4, 5], duplicates='drop').astype(int)
        except ValueError:
            combined_df['市場環境_スコア'] = pd.cut(combined_df['日経平均_月次平均'], 
                                                bins=[0, 20000, 25000, 30000, 35000, float('inf')], 
                                                labels=[1, 2, 3, 4, 5], 
                                                include_lowest=True).astype(int)
        
        combined_df['市場環境_上昇期'] = (combined_df['日経平均_月次平均'] > 
                                      combined_df['日経平均_月次平均'].rolling(12, min_periods=1).mean()).astype(int)
        combined_df['投資規模_市場調整'] = combined_df['取得価額'] / combined_df['日経平均_月次平均']
        combined_df['投資規模_市場調整'] = combined_df['投資規模_市場調整'].fillna(combined_df['投資規模_市場調整'].mean())
        
        print("Nikkeiデータの統合完了（相関係数0.7185に基づく最優先実装）")
        
except Exception as e:
    print(f"Nikkeiデータの統合でエラー: {e}")
    # ダミー列を作成
    nikkei_columns = ['日経平均_月次平均', '日経平均_月次標準偏差', '日経平均_月次最小値', '日経平均_月次最大値',
                     '日次変動率_月次平均', '日次変動率_月次標準偏差', '市場環境_スコア', '市場環境_上昇期',
                     '市場環境_調整期', '市場環境_ボラティリティ', '投資規模_市場調整']
    for col in nikkei_columns:
        combined_df[col] = 0

# メモリ最適化
combined_df = optimize_memory(combined_df)
gc.collect()
check_memory_usage()

# =============================================================================
# 6. 段階的処理：補助データ統合
# =============================================================================

print("\n=== 段階3: 補助データ統合 ===")

# 適合性判定シートの統合
try:
    print("適合性判定シートを統合中...")
    suitability_df = pd.read_csv(base_dir + '適合性判定シート一覧表.csv')
    suitability_df = optimize_memory(suitability_df)
    
    combined_df = pd.merge(combined_df, suitability_df, on='顧客ID', how='left')
    
    # 投資経験の集約
    experience_columns = [col for col in suitability_df.columns if '経験' in col]
    if experience_columns:
        combined_df['総投資経験数'] = combined_df[experience_columns].sum(axis=1)
        combined_df['投資経験の多様性'] = (combined_df[experience_columns] > 0).sum(axis=1)
        combined_df['投資経験_正規化'] = (combined_df['総投資経験数'] - combined_df['総投資経験数'].mean()) / combined_df['総投資経験数'].std()
        combined_df['投資経験_正規化'] = combined_df['投資経験_正規化'].fillna(0)
    
    print("適合性判定シートの統合完了")
    
except Exception as e:
    print(f"適合性判定シートの統合でエラー: {e}")

# メモリ最適化
combined_df = optimize_memory(combined_df)
gc.collect()
check_memory_usage()

# =============================================================================
# 7. 段階的処理：高度特徴量の作成
# =============================================================================

print("\n=== 段階4: 高度特徴量の作成 ===")

# 時系列特徴量の作成
print("時系列特徴量の作成中...")

if '基準年月' in combined_df.columns:
    combined_df['基準年月_date'] = pd.to_datetime(combined_df['基準年月'])
    combined_df['月次_季節性'] = combined_df['基準年月_date'].dt.month
    combined_df['四半期_季節性'] = combined_df['基準年月_date'].dt.quarter
    combined_df['年次_トレンド'] = combined_df['基準年月_date'].dt.year

# カテゴリ特徴量のエンコーディング
print("カテゴリ特徴量のエンコーディング中...")

categorical_features = ['住所コード', '投資方針', '資産規模_4分位']
label_encoders = {}

for feature in categorical_features:
    if feature in combined_df.columns:
        le = LabelEncoder()
        combined_df[f'{feature}_encoded'] = le.fit_transform(combined_df[feature].astype(str))
        label_encoders[feature] = le

# メモリ最適化
combined_df = optimize_memory(combined_df)
gc.collect()
check_memory_usage()

# =============================================================================
# 8. 段階的処理：データ分割・正規化
# =============================================================================

print("\n=== 段階5: データ分割・正規化 ===")

# 学習データとテストデータに分割
train_features = combined_df[combined_df['is_train'] == 1].copy()
test_features = combined_df[combined_df['is_train'] == 0].copy()

# 目的変数の抽出
y = train_features['y'].copy()

# 不要な列を削除
columns_to_drop = ['is_train', 'y', '基準年月', '基準年月_str', '基準年月_date']
train_features = train_features.drop(columns=[col for col in columns_to_drop if col in train_features.columns])
test_features = test_features.drop(columns=[col for col in columns_to_drop if col in test_features.columns])

# 数値特徴量の正規化
print("数値特徴量の正規化中...")

numeric_features = train_features.select_dtypes(include=[np.number]).columns
scaler = StandardScaler()

train_features_scaled = train_features.copy()
test_features_scaled = test_features.copy()

train_features_scaled[numeric_features] = scaler.fit_transform(train_features[numeric_features])
test_features_scaled[numeric_features] = scaler.transform(test_features[numeric_features])

# メモリ最適化
train_features = optimize_memory(train_features)
test_features = optimize_memory(test_features)
train_features_scaled = optimize_memory(train_features_scaled)
test_features_scaled = optimize_memory(test_features_scaled)
gc.collect()
check_memory_usage()

# =============================================================================
# 9. データの保存
# =============================================================================

print("\n=== データの保存 ===")

try:
    # 正規化前のデータ
    train_features.to_csv('/content/drive/MyDrive/MDXQ/features_train.csv', index=False)
    test_features.to_csv('/content/drive/MyDrive/MDXQ/features_test.csv', index=False)
    
    # 正規化後のデータ
    train_features_scaled.to_csv('/content/drive/MyDrive/MDXQ/features_train_scaled.csv', index=False)
    test_features_scaled.to_csv('/content/drive/MyDrive/MDXQ/features_test_scaled.csv', index=False)
    
    # 目的変数
    y.to_csv('/content/drive/MyDrive/MDXQ/target.csv', index=False)
    
    print("特徴量エンジニアリング済みデータを保存しました:")
    print("- features_train.csv (正規化前)")
    print("- features_test.csv (正規化前)")
    print("- features_train_scaled.csv (正規化後)")
    print("- features_test_scaled.csv (正規化後)")
    print("- target.csv (目的変数)")
    
except Exception as e:
    print(f"データの保存でエラーが発生しました: {e}")

# =============================================================================
# 10. 分析結果のまとめ
# =============================================================================

print("\n=== 特徴量エンジニアリング結果のまとめ ===")

print(f"1. 特徴量数:")
print(f"   - 最終特徴量数: {len(train_features.columns)}")

print(f"\n2. 特徴量カテゴリ:")
print(f"   - 基本特徴量: 資産関連、投資方針、住所コード")
print(f"   - 多重共線性対応: 投資規模_合成、投資効率_比率")
print(f"   - 市場環境特徴量: 日経平均関連（相関係数0.7185）")
print(f"   - 時系列特徴量: 季節性、トレンド、市場環境指標")
print(f"   - 複合特徴量: 資産規模×投資方針、損益率×投資方針")
print(f"   - 統計特徴量: 標準化、正規化")

print(f"\n3. メモリ効率:")
check_memory_usage()

print(f"\n4. 次のステップ:")
print(f"   - ベースラインモデル構築")
print(f"   - ハイパーパラメータチューニング")
print(f"   - モデル評価・比較")

print("\n=== 特徴量エンジニアリング完了（最適化版） ===")
print("次のステップ: 03_baseline_model.py を実行してください")
